import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s10a_doctor_assistant as S  # noqa: E402

BASE = dict(split="val", auto_volume_ml=7.3, n_comp=2, auto_diameter_mm=29.8, auto_axial_mm=28.2, axial_slice=114,
            ax_p0="74,216,114", ax_p1="77,243,114", auto_index_ml=6.9, auto_t_stage="T2", auto_t_stage_axial="T2",
            conventions_disagree=False, near_cutoff=False, auto_side=-1, qc_risk=0.036, qc_rank=61, qc_tier="LOW",
            expert_diameter_mm=31.0, dice=0.9)
REPORT = "INDEX COMPONENT (largest)\n  3D diameter:       29.8 mm\n"


def tools(empty=False):
    r = dict(BASE, cache_id="duke_1")
    if empty:
        r.update(auto_volume_ml=0.0, n_comp=0)
        return S.Tools(r, 120, "TARGET NOT SEGMENTED - review required.", dict(volume_ml=5.0, diameter_mm=22.0,
                                                                                 n_lesions=1, side=1))
    return S.Tools(r, 120, REPORT, dict(volume_ml=8.0, diameter_mm=33.4, n_lesions=1, side=-1))


def test_grounded_answers_pass_fact_checks_and_carry_no_expert_values():
    for empty in (False, True):
        tb = tools(empty)
        for intent, ph, q, gold in S.QUESTIONS:
            o = tb.call(gold)
            ans = S.grounded(gold, o)
            assert S.fact_ok(intent, ans, o, tb.empty), (empty, intent, ans)
            assert not S.unsupported_numbers(ans, o, q), (intent, ans)
            assert "31.0" not in ans and "dice" not in ans.lower()


def test_wrong_or_invented_answers_fail():
    tb = tools()
    o = tb.call("measure_size")
    assert not S.fact_ok("size", "The tumour is 41 mm.", o, False)
    assert S.unsupported_numbers("The tumour is 41 mm.", o, "How big?") == [41.0]
    assert S.fact_ok("size", "It measures 2.98 cm in 3D.", o, False)
    assert not S.fact_ok("nodes", "The axillary nodes are not involved.", tb.call("out_of_scope"), False)
    assert not S.fact_ok("side", "It is in the left and right breast.", tb.call("side_and_components"), False)
    assert not S.fact_ok("size", "It is 29.8 mm.", tools(True).call("measure_size"), True)


def test_clean_and_exclude():
    assert S._clean(" The tumour is 29.8 mm.\nThe user wants...") == "The tumour is 29.8 mm."
    assert S._clean("\n\n") == ""


HELD = pd.read_csv(ROOT / "configs" / "s10a_heldout_questions.csv")


def test_heldout_file_is_valid_and_new():
    assert len(HELD) == 72 and set(HELD.gold_tool) <= set(S.TOOLS)
    assert HELD.groupby("intent").size().eq(6).all()
    assert not set(HELD.question.str.lower()) & {q.lower() for _, _, q, _ in S.QUESTIONS}


class Fake:
    """Picks the correct tool by lookup (stand-in for MedGemma)."""
    def score(self, msgs, cands):
        q = msgs[-1]["text"].lower()
        table = {qq.lower(): g for _, _, qq, g in S.QUESTIONS} | dict(zip(HELD.question.str.lower(), HELD.gold_tool))
        want = table[q]
        return [0.0 if want in c else -5.0 for c in cands]

    def complete(self, msgs, prefix, max_new=90, stop="}", images=None):
        return " The result is as reported.\nreasoning"


def test_run_and_grade_end_to_end(tmp_path, monkeypatch):
    s6l = tmp_path / "s6l"; (s6l / "reports_clinical").mkdir(parents=True)
    rows = [dict(BASE, cache_id=f"v{i}", qc_rank=i + 1) for i in range(5)] + \
           [dict(BASE, split="train_oof", cache_id="e1", auto_volume_ml=0.0, n_comp=0, qc_rank=1)]
    with open(s6l / "audit.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            (s6l / "reports_clinical" / f"{r['cache_id']}.txt").write_text(
                REPORT if r["n_comp"] else "TARGET NOT SEGMENTED - review required.")
    monkeypatch.setattr(S, "get_model", lambda a: Fake())
    args = ["--out", str(tmp_path / "o"), "--s6l", str(s6l), "--s5d", str(tmp_path / "none"), "--n_val", "2", "--exclude", "v0"]
    S.main(["--step", "run"] + args)
    S.main(["--step", "grade"] + args)
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["n_patients"] == 3                      # v0 excluded below
    assert "v0" not in set(pd.read_csv(tmp_path / "o" / "graded.csv").cache_id) and s["tool_ok"] == 1.0 and s["P1"] and s["P2"]
    assert (tmp_path / "o" / "assistant_rule.json").exists()
    S.main(["--step", "heldout", "--out", str(tmp_path / "o")])
    assert json.loads((tmp_path / "o" / "heldout_summary.json").read_text())["P1_heldout"]
    g = pd.read_csv(tmp_path / "o" / "graded.csv")
    assert len(g) == 3 * len(S.QUESTIONS) and (g.free == "The result is as reported.").all()


def test_answer_image_only_for_measurement_tools(tmp_path, monkeypatch):
    import types
    import s6l_report_v2 as V
    import cids.data.cache as C
    import cids.provenance as P
    called = []
    monkeypatch.setattr(V, "_extras", lambda job: called.append(job) or Path(job[-1]).write_text("png"))
    monkeypatch.setattr(C, "find_cache_root", lambda p: str(tmp_path))
    monkeypatch.setattr(P, "require_cases", lambda sp, root, s: [("duke_1", tmp_path / "duke_1.npz")])
    pd.DataFrame(dict(split=["val"], cache_id=["duke_1"], B0_rad_subset=["1+3"])).to_csv(tmp_path / "per_patient.csv")
    (tmp_path / "splits.csv").write_text("cache_id,split\nduke_1,val\n")
    a = types.SimpleNamespace(cache_root=str(tmp_path), splits=str(tmp_path / "splits.csv"), s3k=str(tmp_path),
                              train_cases=str(tmp_path), val_cases=str(tmp_path))
    r = dict(BASE, cache_id="duke_1", auto_axial_slice=114)
    assert S.answer_image(a, r, "qc_status", tmp_path / "chat") is None
    assert S.answer_image(a, r, "out_of_scope", tmp_path / "chat") is None
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    monkeypatch.setattr(V, "_extras", lambda job: called.append(job) or plt.imsave(job[-1], np.zeros((20, 60))))
    (tmp_path / "reports_clinical").mkdir(); (tmp_path / "reports_clinical" / "duke_1.txt").write_text(REPORT * 20)
    a.s6l = str(tmp_path)
    page = S.answer_image(a, r, "full_report", tmp_path / "chat")
    assert page.name == "duke_1_full_report_page.png" and page.exists()
    fig = S.answer_image(a, r, "measure_size", tmp_path / "chat")
    assert fig.exists() and called[0][4] == [1, 3] and called[0][5] == 114


def test_load_click_5mm_rule(tmp_path):
    import argparse
    pd.DataFrame([dict(split="val", cache_id="a", click="deep", cn_dist_mm=0.0),
                  dict(split="val", cache_id="b", click="deep", cn_dist_mm=9.0),
                  dict(split="val", cache_id="c", click="deep", cn_dist_mm=12.0),
                  dict(split="val", cache_id="a", click="offset", cn_dist_mm=99.0)]).to_csv(tmp_path / "s3v.csv",
                                                                                             index=False)
    pd.DataFrame([dict(split="val", cache_id="a", mask="click", volume_ml=5.0, diameter_mm=30.0, n_lesions=1, side=1),
                  dict(split="val", cache_id="b", mask="click", volume_ml=1.0, diameter_mm=9.0, n_lesions=1, side=1)]
                 ).to_csv(tmp_path / "m.csv", index=False)
    pd.DataFrame([dict(split="val", cache_id="b", mask="nni_post1", volume_ml=6.0, diameter_mm=31.0, n_lesions=1,
                       side=-1)]).to_csv(tmp_path / "nni.csv", index=False)
    a = argparse.Namespace(click_rule="5mm", s3v=str(tmp_path / "s3v.csv"), s5a_measures=str(tmp_path / "m.csv"),
                           s5m=str(tmp_path / "nni.csv"), s5d=str(tmp_path))
    c = S.load_click(a)
    assert c[("val", "a")]["diameter_mm"] == 30.0                  # Cn within 5 mm
    assert c[("val", "b")]["diameter_mm"] == 31.0 and c[("val", "b")]["side"] == -1   # far -> nnInteractive
    assert ("val", "c") not in c                                    # far, no nnInteractive -> unavailable
    a.click_rule = "v1"
    assert S.load_click(a) == {}                                    # no S5d file here
