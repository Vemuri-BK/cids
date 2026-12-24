import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12c_sensitivity as S  # noqa: E402


def _write(tmp_path):
    ids = [f"p{i:02d}" for i in range(40)]
    tab, js, ref, oc, rk, q, nni = [], [], [], [], [], [], []
    for i, c in enumerate(ids):
        G = 100
        # k0 tumour (inter 80 of 100), k1 false blob (50 voxels); scores vary
        s0, s1 = (0.35, 0.6) if i < 6 else (0.8, 0.1)
        kept0, kept1 = (False, True) if i < 6 else (True, False)
        tab += [dict(cache_id=c, k=0, inter_vox=80, size_vox=100, gt_vox=G),
                dict(cache_id=c, k=1, inter_vox=0, size_vox=50, gt_vox=G)]
        js += [dict(split="train_oof", cache_id=c, k=0, score=s0, kept=kept0),
               dict(split="train_oof", cache_id=c, k=1, score=s1, kept=kept1)]
        dice = (2 * 80 / 200) if i >= 6 else 0.0
        ref.append(dict(split="train_oof", cache_id=c, B0_rad_dice=dice))
        oc.append(dict(split="train_oof", cache_id=c, click="deep", B_dice=dice, Cn_dice=0.8,
                       cn_dist_mm=0.0 if i != 1 else 7.0))
        risk = 1.0 - i / 100
        rk.append(dict(cache_id=c, current=risk, D=risk, dual_max=risk))
        q.append(dict(cache_id=c, current=int(i < 4), D=int(i < 4), dual_max=int(i < 4)))
    nni.append(dict(split="train_oof", cache_id="p01", mask="nni_post1", dice=0.7))
    (tmp_path / "s3k").mkdir(); (tmp_path / "s3n").mkdir()
    pd.DataFrame(tab).to_csv(tmp_path / "s3k" / "train_oof_table.csv", index=False)
    pd.DataFrame(ref).to_csv(tmp_path / "s3k" / "per_patient.csv", index=False)
    pd.DataFrame(js).to_csv(tmp_path / "s3n" / "jury_scores.csv", index=False)
    pd.DataFrame(oc).to_csv(tmp_path / "s3v.csv", index=False)
    pd.DataFrame(rk).to_csv(tmp_path / "rk.csv", index=False)
    pd.DataFrame(q).to_csv(tmp_path / "q.csv", index=False)
    pd.DataFrame(nni).to_csv(tmp_path / "nni.csv", index=False)
    return ["--s3k", str(tmp_path / "s3k"), "--s3n", str(tmp_path / "s3n"), "--s3v", str(tmp_path / "s3v.csv"),
            "--s5m", str(tmp_path / "nni.csv"), "--risks", str(tmp_path / "rk.csv"), "--queues", str(tmp_path / "q.csv"),
            "--out", str(tmp_path / "o")]


def test_end_to_end(tmp_path):
    S.main(_write(tmp_path))
    th = pd.read_csv(tmp_path / "o" / "threshold.csv").set_index("threshold")
    assert th.loc["per-fold (inner CV)", "fail01"] == 6
    assert th.loc["0.30", "fail01"] == 0                           # both kept -> tumour included
    assert th.loc["0.70", "fail01"] == 6                           # fallback keeps the highest (false) blob
    bu = pd.read_csv(tmp_path / "o" / "budget.csv")
    b10 = bu[(bu.arm == "current") & (bu.budget == 0.10)].iloc[0]
    assert b10.fail01 == 2 and b10.n_nni == 1 and b10.nni_missing == 0      # 4 clicked, p01 via nnI
    ra = pd.read_csv(tmp_path / "o" / "radius.csv")
    r0 = ra[(ra.arm == "current") & (ra.radius_mm == "0.0")].iloc[0]
    assert r0.n_cn == 3 and r0.n_nni == 1


def test_review_ties():
    sel = S.review(np.array([1.0, 1.0, 0.5, np.inf]), np.array(["b", "a", "c", "d"]), 0.5)
    assert list(sel) == [False, True, False, True]
