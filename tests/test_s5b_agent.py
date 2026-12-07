"""Tests for scripts/s5b_agent.py with a scripted fake model (no GPU, no patient data)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5b_agent as B  # noqa: E402


def meas(cid, auto_ok=True):
    rows = []
    for mask, d, ts in (("expert", 24.0, "T2"), ("auto", 24.0 if auto_ok else 0.0, "T2" if auto_ok else "T0"),
                        ("click", 24.0, "T2")):
        rows.append(dict(split="train_oof", cache_id=cid, mask=mask, dice=1.0, volume_ml=3.2 if d else 0.0,
                         diameter_mm=d, t_stage=ts, n_lesions=1 if d else 0, multifocal=False, side=1))
    return pd.DataFrame(rows)


class Scripted:
    """Calls segment; asks for a click when QC risk > 0.5; measures; answers with the measured numbers."""
    def __call__(self, msgs, images=None):
        last = msgs[-1]["text"]
        tools = [m["text"] for m in msgs if m["text"].startswith("TOOL RESULT")]
        if not tools:
            return "CALL segment_tumour()"
        r = json.loads(tools[-1].split(": ", 1)[1])
        if "qc_risk" in r:
            return "CALL request_clinician_click()" if r["qc_risk"] > 0.5 else "CALL measure('auto')"
        if r.get("mask_id") == "click" and "volume_ml" not in r:
            return "CALL measure(click)"
        stage = "T1" if r["longest_diameter_mm"] <= 20 else ("T2" if r["longest_diameter_mm"] <= 50 else "T3")
        if r["volume_ml"] == 0:
            stage = "T0"
        return "FINAL " + json.dumps(dict(volume_ml=r["volume_ml"], longest_diameter_mm=r["longest_diameter_mm"],
                                          t_stage=stage, multifocal=r["n_lesions"] > 1, side=r["side"]))


def test_parse_turn():
    assert B.parse_turn("CALL measure('auto')") == ("call", ("measure", "'auto'"))
    k, v = B.parse_turn('FINAL {"volume_ml": 1.0, "multifocal": False}')
    assert k == "final" and v["multifocal"] is False
    assert B.parse_turn("The tumour looks large.")[0] == "none"


def test_episode_low_risk_no_click():
    tb = B.Toolbox(meas("a"), qc_risk=0.1, qc_pct=10, allow_click=True)
    ep = B.run_episode(Scripted(), "sys", tb)
    assert ep["final"]["t_stage"] == "T2" and not tb.clicked and ep["steps"] == 3


def test_episode_high_risk_click_repairs():
    tb = B.Toolbox(meas("b", auto_ok=False), qc_risk=0.9, qc_pct=95, allow_click=True)
    ep = B.run_episode(Scripted(), "sys", tb)
    assert tb.clicked and ep["final"]["t_stage"] == "T2"


def test_click_refused_when_not_allowed_and_unknown_mask():
    tb = B.Toolbox(meas("c"), 0.9, 95, allow_click=False)
    assert "error" in tb.call("request_clinician_click", "")
    assert "error" in tb.call("measure", "click")
    tbe = B.Toolbox(meas("c"), 0.9, 95, allow_click=False, expert_only=True)
    assert tbe.call("measure", "expert")["longest_diameter_mm"] == 24.0
    assert "error" in tbe.call("segment_tumour", "")


def test_grade_and_agent_vs_rule(tmp_path):
    m = pd.concat([meas(f"p{i}", auto_ok=(i >= 3)) for i in range(10)])
    runs = []
    for i in range(10):
        risk = 0.9 if i < 3 else 0.1
        tb = B.Toolbox(m[m.cache_id == f"p{i}"], risk, 100 * risk, allow_click=True)
        ep = B.run_episode(Scripted(), "sys", tb)
        runs.append(dict(split="train_oof", cache_id=f"p{i}", condition="tools", steps=ep["steps"], clicked=tb.clicked,
                         calipered=tb.calipered, final=json.dumps(ep["final"]), tools=json.dumps(tb.log), transcript="[]"))
    g = B.grade_runs(pd.DataFrame(runs), m)
    s = B.summarise_grades(g)
    assert s.t_stage_acc.iloc[0] == 1.0 and s.faithful.iloc[0] == 1.0 and s.clicks.iloc[0] == 3
    assert s.reasoning_errors.iloc[0] == 0
    qc = pd.DataFrame(dict(cache_id=[f"p{i}" for i in range(10)], risk_baseline=[0.9] * 3 + [0.1] * 7, is_empty=0))
    f = tmp_path / "qc.csv"; qc.to_csv(f, index=False)
    m5a = m[m["mask"] != "click"]
    mres = m[m["mask"] == "click"].assign(mask="v1_rescue")
    vr = B.agent_vs_rule(g, m5a, mres, {"train_oof": f})
    assert vr["train_oof"]["agent_clicks"] == 3 and vr["train_oof"]["all_click_t_acc"] == 1.0


class ScriptedCaliper(Scripted):
    """Like Scripted, but asks for a caliper when the measured diameter is within 5 mm of 50 mm."""
    def __call__(self, msgs, images=None):
        tools = [m["text"] for m in msgs if m["text"].startswith("TOOL RESULT")]
        if tools:
            r = json.loads(tools[-1].split(": ", 1)[1])
            if "longest_diameter_mm" in r and abs(r["longest_diameter_mm"] - 50) < 5:
                return "CALL request_caliper_measurement()"
            if "caliper_longest_diameter_mm" in r:
                meas = json.loads(tools[-2].split(": ", 1)[1])
                d = r["caliper_longest_diameter_mm"]
                return "FINAL " + json.dumps(dict(volume_ml=meas["volume_ml"], longest_diameter_mm=d,
                                                  t_stage="T3" if d > 50 else "T2", multifocal=False, side=meas["side"]))
        return super().__call__(msgs, images)


def test_caliper_tool_fixes_borderline_size_and_stays_faithful():
    m = meas("q")
    m.loc[m["mask"] == "expert", ["diameter_mm", "t_stage"]] = [53.0, "T3"]
    m.loc[m["mask"] == "auto", ["diameter_mm", "t_stage"]] = [47.0, "T2"]
    tb = B.Toolbox(m, 0.1, 10, allow_click=True, allow_caliper=True)
    ep = B.run_episode(ScriptedCaliper(), "sys", tb)
    assert tb.calipered and ep["final"]["t_stage"] == "T3"
    run = dict(split="train_oof", cache_id="q", condition="tools", steps=ep["steps"], clicked=False, calipered=True,
               final=json.dumps(ep["final"]), tools=json.dumps(tb.log), transcript="[]")
    g = B.grade_runs(pd.DataFrame([run]), m)
    assert g.t_ok.iloc[0] and g.faithful.iloc[0]
    assert "error" in B.Toolbox(m, 0.1, 10, allow_click=True).call("request_caliper_measurement", "")


def test_hallucinated_number_is_unfaithful():
    m = meas("d")
    tb = B.Toolbox(m, 0.1, 10, allow_click=True)
    tb.call("segment_tumour", ""); tb.call("measure", "auto")
    run = dict(split="train_oof", cache_id="d", condition="tools", steps=3, clicked=False,
               final=json.dumps(dict(volume_ml=5.0, longest_diameter_mm=24.0, t_stage="T2", multifocal=False,
                                     side="image right")), tools=json.dumps(tb.log), transcript="[]")
    g = B.grade_runs(pd.DataFrame([run]), m)
    assert not g.faithful.iloc[0] and g.t_ok.iloc[0]


def test_keyword_argument_and_last_call_and_unanswered_grading():
    m = meas("k")
    tb = B.Toolbox(m, 0.1, 10, allow_click=True)
    tb.call("segment_tumour", "")
    assert tb.call("measure", 'mask_id="auto"')["longest_diameter_mm"] == 24.0
    assert B.parse_turn("I think CALL segment_tumour() first.\nCALL measure(auto)") == ("call", ("measure", "auto"))
    run = dict(split="train_oof", cache_id="k", condition="tools", steps=8, clicked=False, calipered=False,
               final=json.dumps(None), tools="[]", transcript="[]")
    s = B.summarise_grades(B.grade_runs(pd.DataFrame([run]), m))
    assert s.answered.iloc[0] == 0.0 and s.t_stage_acc.iloc[0] == 0.0
