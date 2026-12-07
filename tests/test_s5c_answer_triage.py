"""Tests for scripts/s5c_answer_triage.py (synthetic measures)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5c_answer_triage as T  # noqa: E402


def test_fragility_ranks_near_cutoffs_and_empty_first():
    f = T.fragility([49, 30, 51, 21, 80, 0.0], [False] * 5 + [True])
    assert np.isinf(f[5]) and f[0] > f[1] and f[2] > f[4] and f[3] > f[1]


def _data(n=300, seed=0):
    """Automatic errors only for diameters within +-6 mm of 50 mm; QC risk is unrelated to them."""
    rng = np.random.default_rng(seed)
    rows, qc = [], []
    for i in range(n):
        cid = f"p{i:04d}"
        d = rng.uniform(25, 75)
        te = "T2" if d <= 50 else "T3"
        borderline = abs(d - 50) < 6
        ta = ("T3" if te == "T2" else "T2") if borderline and rng.random() < 0.8 else te
        for mask, ts, dd in (("expert", te, d), ("auto", ta, d), ("click", ta, d)):
            rows.append(dict(split="train_oof", cache_id=cid, mask=mask, dice=0.8, volume_ml=3.0, diameter_mm=dd,
                             t_stage=ts, n_lesions=1, multifocal=False, side=1))
        qc.append(dict(cache_id=cid, risk_baseline=rng.random(), is_empty=0))
    return pd.DataFrame(rows), pd.DataFrame(qc)


def test_fragile_triage_beats_qc_when_errors_are_borderline(tmp_path):
    m, qc = _data(1000)
    f = tmp_path / "qc.csv"; qc.to_csv(f, index=False)
    t = T.tables(m, f)
    curves, fixes, claims, kinds = T.analyse(t, "train_oof", dict(n=500, seed=0), draws=50)
    c = pd.DataFrame(curves)
    at10 = c[c.budget == 0.10].set_index("policy").t_stage_acc
    assert at10["fragile"] > at10["qc"] and claims["C3"]["holds"]
    assert c[(c.budget == 1.0)].t_stage_acc.min() == 1.0                 # everyone checked -> all correct
    assert kinds.get("T2<->T3", 0) > 0


def test_main_writes_outputs(tmp_path):
    m, qc = _data(120)
    (tmp_path / "s5a").mkdir(); m.to_csv(tmp_path / "s5a" / "measures.csv", index=False)
    qc.to_csv(tmp_path / "qc.csv", index=False)
    T.main(["--out", str(tmp_path / "o"), "--s5a", str(tmp_path / "s5a"), "--qc_train", str(tmp_path / "qc.csv"),
            "--qc_val", str(tmp_path / "qc.csv")])
    for f in ("claims_rule.json", "curves.csv", "fixed_at_10pct.csv", "claims.json", "triage_train_oof.csv"):
        assert (tmp_path / "o" / f).exists()
