import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s13e_missing_nni as E  # noqa: E402


def _pp(tmp_path):
    df = pd.DataFrame(dict(route=["blob", "unknown", "nnInteractive", "unknown"], mechanism="other", before=0.5),
                      index=pd.Index(["a", "b", "c", "d"], name="cache_id"))
    p = tmp_path / "pp.csv"; df.to_csv(p)
    return p


def test_unknown_ids(tmp_path):
    assert E.unknown_ids(_pp(tmp_path)) == ["b", "d"]


def test_step_nni_runs_only_unknown(tmp_path, monkeypatch):
    seen = {}
    M = types.ModuleType("s5m_click_baselines")
    M.patients = lambda ns: [("train_oof", c, f"/p/{c}", (1, 1, 1)) for c in "abcd"] + [("val", "b", "/v/b", (0, 0, 0))]
    M.step_nni = lambda ns, out: seen.update(pats=M.patients(ns), pop=ns.population)
    monkeypatch.setitem(sys.modules, "s5m_click_baselines", M)
    a = E.argparse.Namespace(s13=_pp(tmp_path), s3v_out="", cache_root="", splits="", s5a="", nni_model="")
    E.step_nni(a, tmp_path)
    assert [p[1] for p in seen["pats"]] == ["b", "d"] and seen["pop"] == "all"


def test_step_nni_stops_if_patient_missing(tmp_path, monkeypatch):
    M = types.ModuleType("s5m_click_baselines")
    M.patients = lambda ns: [("train_oof", "b", "/p/b", (1, 1, 1))]
    M.step_nni = lambda ns, out: M.patients(ns)
    monkeypatch.setitem(sys.modules, "s5m_click_baselines", M)
    a = E.argparse.Namespace(s13=_pp(tmp_path), s3v_out="", cache_root="", splits="", s5a="", nni_model="")
    with pytest.raises(SystemExit):
        E.step_nni(a, tmp_path)


def test_analyse_refuses_without_results(tmp_path):
    pd.DataFrame(dict(split=["train_oof"], cache_id=["a"], mask=["nni_post1"], dice=[0.5])).to_csv(tmp_path / "old.csv", index=False)
    pd.DataFrame(dict(split=["train_oof"], cache_id=["b"], mask=["nni_post1"], dice=[0.7])).to_csv(tmp_path / "click_measures_nni.csv", index=False)
    a = E.argparse.Namespace(s13=_pp(tmp_path), s5m=tmp_path / "old.csv", queues="")
    with pytest.raises(SystemExit):          # 'd' has no new result
        E.step_analyse(a, tmp_path)
