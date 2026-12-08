"""Tests for scripts/s5h_sensitivity.py (synthetic measures, as tests/test_s5e_routing.py)."""
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s5h_sensitivity as H  # noqa: E402
from test_s5e_routing import _data  # noqa: E402


def _phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def test_perfect_caliper_is_always_right():
    st, sz = H.caliper_ok([10, 30, 70], ["T1", "T2", "T3"], 0.0)
    assert st.tolist() == [1, 1, 1] and sz.tolist() == [1, 1, 1]


def test_noisy_caliper_matches_normal_theory():
    st, sz = H.caliper_ok([48.0] * 4, ["T2"] * 4, 3.0, n_rep=4000)
    p = _phi(2 / 3) - _phi(-28 / 3)                       # P(20 < 48 + e <= 50)
    assert abs(st.mean() - p) < 0.02
    assert abs(sz.mean() - (2 * _phi(5 / 3) - 1)) < 0.02  # P(|e| <= 5)
    st_far, _ = H.caliper_ok([35.0], ["T2"], 3.0)        # far from both cuts: almost always right
    assert st_far[0] > 0.99


def test_stage_boundaries_follow_ajcc():
    d = [5, 20.0, 20.01, 50.0, 50.01, 120]
    assert H.stage_of(d).tolist() == [H.A.t_stage(x) for x in d] == ["T1", "T1", "T2", "T2", "T3", "T3"]


def _setup(tmp_path):
    m5a, mres, qc = _data()
    (tmp_path / "s5a").mkdir(); (tmp_path / "s5d").mkdir()
    m5a.to_csv(tmp_path / "s5a" / "measures.csv", index=False)
    mres.to_csv(tmp_path / "s5d" / "rescue_measures.csv", index=False)
    qc.to_csv(tmp_path / "qc.csv", index=False)
    return m5a, mres, qc


def test_budget_is_respected(tmp_path):
    m5a, mres, qc = _setup(tmp_path)
    t = H.base_table(m5a, mres)
    order = H.A.qc_order(tmp_path / "qc.csv", t.index)
    for r in (3, 12):
        ok, sec, n = H.at_seconds(t, order, "all_caliper", np.ones(len(t)), 5.0 * r, 300.0)
        assert sec.sum() <= 300.0 and n == int(300 // (5 * r))


def test_end_to_end(tmp_path):
    _setup(tmp_path)
    H.main(["--out", str(tmp_path / "o"), "--s5a", str(tmp_path / "s5a"), "--s5d", str(tmp_path / "s5d"),
            "--qc_train", str(tmp_path / "qc.csv"), "--qc_val", str(tmp_path / "qc.csv")])
    o = tmp_path / "o"
    assert (o / "sensitivity_rule.json").exists()
    c = json.loads((o / "sensitivity_claims.json").read_text())["train_oof"]
    # synthetic: borderline-size patients (true 55 mm, auto 47 mm) are only fixed by a caliper
    assert c["claims"]["S2_sd3"]["holds"] and c["claims"]["S2_sd5"]["holds"]
    assert c["claims"]["S3_ratio6"]["holds"]
    nz = pd.read_csv(o / "noise.csv")
    a = nz[nz.split == "train_oof"].set_index("reader_sd_mm").all_caliper_10
    assert a[0.0] >= a[3.0] >= a[5.0]                     # more reader noise -> lower caliper accuracy
    cost = pd.read_csv(o / "cost_ratio.csv")
    cf = cost[(cost.split == "train_oof") & (cost.reader_sd_mm == 0)].sort_values("ratio").caliper_first
    assert (np.diff(cf.to_numpy()) <= 1e-12).all()        # dearer caliper -> fewer patients -> never better
