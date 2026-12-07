"""Tests for the CPU analysis of scripts/s5d_rescue_answers.py (synthetic tables; the GPU step is not run here)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5d_rescue_answers as D  # noqa: E402


def _data(n=600, seed=0):
    """auto wrong-size errors (T3 called T2) for the riskiest 25%; F_max fixes most of them, Cn none."""
    rng = np.random.default_rng(seed)
    m5a, mres, qc = [], [], []
    for i in range(n):
        cid = f"p{i:04d}"
        bad = i < n // 4
        m5a += [dict(split="train_oof", cache_id=cid, mask="expert", dice=1.0, volume_ml=30.0, diameter_mm=60.0,
                     t_stage="T3", n_lesions=1, multifocal=False, side=1),
                dict(split="train_oof", cache_id=cid, mask="auto", dice=0.5 if bad else 0.85, volume_ml=10.0 if bad else 28.0,
                     diameter_mm=40.0 if bad else 58.0, t_stage="T2" if bad else "T3", n_lesions=1, multifocal=False, side=1)]
        fixed = bad and rng.random() < 0.8
        for mask, ts, dice in (("cn", "T2" if bad else "T3", 0.5 if bad else 0.85),
                               ("fmax", "T3" if (fixed or not bad) else "T2", 0.8 if fixed else 0.5),
                               ("v1_rescue", "T3" if (fixed or not bad) else "T2", 0.8 if fixed else 0.5)):
            mres.append(dict(split="train_oof", cache_id=cid, mask=mask, tool2="S", dice=dice, volume_ml=28.0,
                             diameter_mm=58.0 if ts == "T3" else 40.0, t_stage=ts, n_lesions=1, multifocal=False, side=1))
        qc.append(dict(cache_id=cid, risk_baseline=1 - i / n, is_empty=0))
    return pd.DataFrame(m5a), pd.DataFrame(mres), pd.DataFrame(qc)


def test_rescue_curves_and_claims(tmp_path):
    m5a, mres, qc = _data()
    f = tmp_path / "qc.csv"; qc.to_csv(f, index=False)
    curves, claims, t = D.analyse(m5a, mres, f, "train_oof", dict(n=500, seed=0))
    c = pd.DataFrame(curves).set_index(["action", "budget"]).t_stage_acc
    assert c[("caliper", 0.10)] >= c[("click_v1", 0.10)] > c[("click_cn", 0.10)] == c[("caliper", 0.0)]
    assert claims["C5"]["holds"] and 0.5 < claims["C6"]["share"] <= 1.0
    assert claims["C7"]["always_fmax_ok"]
    assert c[("caliper", 1.0)] == 1.0


def test_missing_args_message(tmp_path):
    try:
        D.main(["--step", "masks", "--out", str(tmp_path)])
    except SystemExit as e:
        assert "missing arguments" in str(e)
