"""Tests for scripts/s6e_voi_conformal.py (synthetic tables)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s6e_voi_conformal as V  # noqa: E402
from test_s5e_routing import _data  # noqa: E402


def test_fill_and_voi_actions():
    act = V.fill(np.array([2, 0, 1]), np.array(["caliper", "click", "click"], dtype=object), 35.0)
    assert list(act) == ["caliper", "none", "click"]                 # patient 2 click 5 s, patient 0 caliper 30 s, then full
    best, ratio = V.voi_actions(np.array([0.1, -0.1, 0.0]), np.array([0.9, -0.2, 0.0]))
    assert list(best) == ["caliper", "none", "none"] and abs(ratio[0] - 0.03) < 1e-12


def _setup(tmp):
    frames = []
    for split, seed, n in (("train_oof", 0, 600), ("val", 1, 200)):
        m5a, mres, qc = _data(n, seed)
        pre = "t" if split == "train_oof" else "v"
        for df in (m5a, mres, qc):
            df["cache_id"] = pre + df.cache_id
        m5a["split"] = split; mres["split"] = split
        rng = np.random.default_rng(seed)
        for c in V.QC_FEATS[:-1]:
            qc[c] = rng.normal(size=len(qc)) + qc.risk_baseline
        e = m5a[m5a["mask"] == "expert"]; au = m5a[m5a["mask"] == "auto"].set_index("cache_id")
        dia = pd.DataFrame(dict(cache_id=e.cache_id, split=split, d3d=e.diameter_mm,
                                d_axial=e.diameter_mm - 3, axial_slice=10, d_coronal=e.diameter_mm - 5,
                                d_sagittal=e.diameter_mm - 6))
        rf = pd.DataFrame(dict(cache_id=au.index, split=split, auto_axial_mm=au.diameter_mm.to_numpy() * 0.9))
        frames.append((split, m5a, mres, qc, dia, rf))
    for d in ("s5a", "s5d", "s6b", "s6d", "s3n", "s3k"):
        (tmp / d).mkdir()
    pd.concat([f[1] for f in frames]).to_csv(tmp / "s5a" / "measures.csv", index=False)
    pd.concat([f[2] for f in frames]).to_csv(tmp / "s5d" / "rescue_measures.csv", index=False)
    pd.concat([f[4] for f in frames]).to_csv(tmp / "s6b" / "diameters.csv", index=False)
    pd.concat([f[5] for f in frames]).to_csv(tmp / "s6d" / "report_fields.csv", index=False)
    frames[0][3].to_csv(tmp / "s3n" / "train.csv", index=False); frames[1][3].to_csv(tmp / "s3n" / "val.csv", index=False)
    tr_ids = frames[0][3].cache_id
    pd.DataFrame(dict(cache_id=tr_ids, outer_fold=np.arange(len(tr_ids)) % 5)).to_csv(tmp / "s3k" / "folds.csv", index=False)
    return ["--out", str(tmp / "out"), "--s5a", str(tmp / "s5a"), "--s5d", str(tmp / "s5d"), "--s6b", str(tmp / "s6b"),
            "--s6d", str(tmp / "s6d"), "--qc_train", str(tmp / "s3n" / "train.csv"), "--qc_val", str(tmp / "s3n" / "val.csv"),
            "--folds", str(tmp / "s3k" / "folds.csv")]


def test_end_to_end(tmp_path):
    V.main(_setup(tmp_path))
    o = tmp_path / "out"
    assert (o / "voi_rule.json").exists()
    c = json.loads((o / "voi_claims.json").read_text())
    assert {"V1_voi_stage_vs_qc_click", "V2_voi_u", "V4_conformal_router_vs_old_router"} <= set(c["train_oof"])
    cov = pd.read_csv(o / "conformal_coverage.csv")
    x = cov[(cov.split == "val") & (cov.plane == "3d")].iloc[0]
    assert 0.6 <= x.coverage <= 1.0 and x.mean_width_mm > 0
    P = pd.read_csv(o / "policies_at_budget.csv")
    tr = P[P.split == "train_oof"].set_index("policy")
    assert tr.loc["none", "t_stage"] <= tr.loc["voi_stage", "t_stage"] + 1e-9    # VoI never gives help it expects to hurt
    assert tr.loc["qc_click", "n_click"] == 60 and tr.loc["qc_caliper", "n_caliper"] == 10   # S = 60 clicks x 5 s
