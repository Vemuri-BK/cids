import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12d_baselines_qc as D  # noqa: E402

RAD = ["rad_a", "rad_b"]


def _write(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"p{i:03d}" for i in range(100)]
    tab, s5l, ref, folds, rv, rk, oc = [], [], [], [], [], [], []
    for i, c in enumerate(ids):
        G = 100
        hard = i < 10                                   # false blob larger + more confident
        for k, (inter, size, prob) in enumerate([(80, 100, 0.6 if hard else 0.9), (0, 150 if hard else 30, 0.8 if hard else 0.3)]):
            row = dict(cache_id=c, k=k, rank=k if not hard else 1 - k, n_cand=2, inter_vox=inter, size_vox=size,
                       gt_vox=G, log_seg_ml=np.log(size / 1000), rel_size=size / 150, is_largest=int(size >= 100),
                       seg_prob_mean=prob, seg_prob_max=prob + 0.05, rad_a=1.0 if inter else 0.0 + rng.normal(0, .1),
                       rad_b=rng.normal())
            tab.append(row)
        jd = 0.0 if hard else 0.8
        s5l.append(dict(split="train_oof", cache_id=c, keep_all_dice=0.6, largest_dice=0.0 if hard else 0.8,
                        rel20_dice=0.6, B0_dice=jd, B0_rad_dice=jd, perfect_dice=0.8))
        ref.append(dict(split="train_oof", cache_id=c, B0_rad_dice=jd))
        folds.append(dict(cache_id=c, outer_fold=i % 5))
        rv.append(dict(cache_id=c, kept_prob_mean=0.5 if hard else 0.9, kept_prob_max=0.6, margin_kept_min=0.1,
                       margin_drop_max=-0.2, n_cand=2, log_kept_ml=-2.0, is_empty=0))
        rk.append(dict(cache_id=c, current=1 - i / 200, D=1 - i / 200, dual_max=1 - i / 200))
        oc.append(dict(split="train_oof", cache_id=c, click="deep", B_dice=jd, Cn_dice=0.8, cn_dist_mm=0.0))
    (tmp_path / "s3k").mkdir()
    pd.DataFrame(tab).to_csv(tmp_path / "s3k" / "train_oof_table.csv", index=False)
    pd.DataFrame(folds).to_csv(tmp_path / "s3k" / "folds.csv", index=False)
    pd.DataFrame(ref).to_csv(tmp_path / "s3k" / "per_patient.csv", index=False)
    for n, r in (("s5l", s5l), ("rv", rv), ("rk", rk), ("oc", oc)):
        pd.DataFrame(r).to_csv(tmp_path / f"{n}.csv", index=False)
    pd.DataFrame(columns=["split", "cache_id", "mask", "dice"]).to_csv(tmp_path / "nni.csv", index=False)
    return argparse.Namespace(s3k=str(tmp_path / "s3k"), s5l=str(tmp_path / "s5l.csv"), s3n=str(tmp_path / "rv.csv"),
                              risks=str(tmp_path / "rk.csv"), s3v=str(tmp_path / "oc.csv"), s5m=str(tmp_path / "nni.csv"))


def test_run(tmp_path):
    a = _write(tmp_path)
    out = tmp_path / "o"; out.mkdir()
    D.run(a, out, RAD)
    s2 = pd.read_csv(out / "a2_selection.csv").set_index("arm")
    assert s2.loc["highest_prob", "fail01"] == 10 and s2.loc["B0_rad", "fail01"] == 10
    assert s2.loc["lr_all", "fail01"] < 10                     # radiomics clue separates the tumour
    t4 = pd.read_csv(out / "a4_qc.csv")
    cur = t4[(t4.qc == "current") & (t4.budget == 0.10)].iloc[0]
    assert cur.caught_fail01 == 10 and cur.after_fail01 == 0
    lo = t4[(t4.qc == "low kept_prob_mean") & (t4.budget == 0.10)].iloc[0]
    assert lo.caught_fail01 == 10
    assert (out / "a4_comparisons.csv").exists()
