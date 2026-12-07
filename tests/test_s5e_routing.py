"""Tests for scripts/s5e_routing.py (synthetic measures)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5e_routing as R  # noqa: E402


def test_router():
    r = R.route([48, 30, 0.0, 21, 90], [False, False, True, False, False])
    assert list(r) == ["caliper", "click", "click", "caliper", "click"]


def _data(n=1000, seed=0):
    """Risky 20%: half wrong-target (empty auto, click fixes), half borderline size (click cannot fix)."""
    rng = np.random.default_rng(seed)
    m5a, mres, qc = [], [], []
    for i in range(n):
        cid = f"p{i:04d}"
        kind = ("target" if i % 2 == 0 else "size") if i < n // 5 else "ok"     # mixed within the risky 20%
        d_true = 55.0 if kind == "size" else rng.uniform(25, 40)
        te = A_t(d_true)
        if kind == "target":
            auto = dict(volume_ml=0.0, diameter_mm=0.0, t_stage="T0"); click = te
        elif kind == "size":
            auto = dict(volume_ml=10.0, diameter_mm=47.0, t_stage="T2"); click = "T2"
        else:
            auto = dict(volume_ml=10.0, diameter_mm=d_true, t_stage=te); click = te
        m5a += [dict(split="train_oof", cache_id=cid, mask="expert", dice=1, volume_ml=10, diameter_mm=d_true, t_stage=te,
                     n_lesions=1, multifocal=False, side=1),
                dict(split="train_oof", cache_id=cid, mask="auto", dice=0.8, n_lesions=1, multifocal=False, side=1, **auto)]
        mres.append(dict(split="train_oof", cache_id=cid, mask="v1_rescue", dice=0.8, volume_ml=10, diameter_mm=d_true,
                         t_stage=click, n_lesions=1, multifocal=False, side=1))
        qc.append(dict(cache_id=cid, risk_baseline=1 - i / n, is_empty=0))
    return pd.DataFrame(m5a), pd.DataFrame(mres), pd.DataFrame(qc)


def A_t(d):
    return "T1" if d <= 20 else ("T2" if d <= 50 else "T3")


def test_routing_beats_all_click_and_is_cheaper_than_all_caliper(tmp_path):
    m5a, mres, qc = _data()
    (tmp_path / "s5a").mkdir(); (tmp_path / "s5d").mkdir()
    m5a.to_csv(tmp_path / "s5a" / "measures.csv", index=False)
    mres.to_csv(tmp_path / "s5d" / "rescue_measures.csv", index=False)
    qc.to_csv(tmp_path / "qc.csv", index=False)
    R.main(["--out", str(tmp_path / "o"), "--s5a", str(tmp_path / "s5a"), "--s5d", str(tmp_path / "s5d"),
            "--qc_train", str(tmp_path / "qc.csv"), "--qc_val", str(tmp_path / "qc.csv")])
    import json
    c = json.loads((tmp_path / "o" / "routing_claims.json").read_text())["train_oof"]
    assert c["C8"]["holds"]
    cur = pd.read_csv(tmp_path / "o" / "routing_curves.csv")
    at = cur[(cur.split == "train_oof") & (cur.budget == 0.20)].set_index("policy")
    assert at.loc["routed", "t_stage_acc"] == 1.0 and at.loc["routed", "clinician_min"] < at.loc["all_caliper", "clinician_min"]


def test_equal_time_curves(tmp_path):
    m5a, mres, qc = _data(400)
    qc.to_csv(tmp_path / "qc.csv", index=False)
    t = R.table(m5a, mres)
    rows, pts = R.equal_time(t, tmp_path / "qc.csv", "train_oof")
    df = pd.DataFrame(rows)
    assert set(df.best) <= {"all_click", "all_caliper", "routed"}
    assert (df[["all_click", "all_caliper", "routed"]].diff().fillna(0) >= -1e-12).all().all()   # more time never hurts
    c = R.minutes_curve(t, R.A.qc_order(tmp_path / "qc.csv", t.index), "all_caliper")
    assert R.acc_at_minutes(c, 0) == c[0][1] and R.acc_at_minutes(c, 1e9) == 1.0
