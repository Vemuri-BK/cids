"""Synthetic end-to-end test for S6a (radiomics jury as a plug-in on another segmenter). CPU."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s6a_jury_plugin as X  # noqa: E402
from test_s5l_feature_groups import _config, _table  # noqa: E402

nib = pytest.importorskip("nibabel")
SH = (64, 56, 40)                                     # not a cube, so the axis order is detectable


def ball(c, r):
    g = np.indices(SH)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def test_orient_reversed_and_mismatch():
    m = ball((20, 20, 20), 6)
    p = np.where(m, 0.9, 0.1).astype(np.float32)
    q, how, dis = X.orient(np.transpose(p, (2, 1, 0)), m)
    assert how == "reversed" and dis == 0.0 and q.shape == SH
    q, how, dis = X.orient(p, m)
    assert how == "as_is"
    with pytest.raises(SystemExit):
        X.orient(np.where(ball((40, 40, 20), 6), 0.9, 0.1), m)          # wrong map -> refused


def _setup(tmp):
    C, cfg = _config(tmp)
    rng = np.random.default_rng(0)
    (tmp / "data" / "train").mkdir(parents=True)
    s3k = tmp / "s3k"; s3k.mkdir()
    pd.concat([_table(30, i, h) for i, h in enumerate(["duke", "ispy1", "ispy2", "nact"])]).to_csv(
        s3k / "train_oof_table.csv", index=False)
    pdir = tmp / "pred"; pdir.mkdir()
    sp, m5a = [], []
    for i in range(8):
        cid = f"duke_v{i:02d}"
        gt = ball((25, 28, 20), 6 + i % 3)
        img = np.stack([rng.random(SH) * 0.2, rng.random(SH) * 0.2]).astype(np.float32)
        img[1][gt] += 0.7; img[:, 2:62] += 0.1
        np.savez(tmp / "data" / "train" / f"{cid}.npz", image=img, label=gt[None].astype(np.uint8))
        prob = np.where(gt, 0.9, 0.02)
        if i % 2:
            prob[ball((50, 45, 20), 4)] = 0.8                         # a false blob on odd patients
        sm = np.stack([1 - prob, prob]).astype(np.float16)
        np.savez_compressed(pdir / f"{cid}.npz", probabilities=np.transpose(sm, (0, 3, 2, 1)))   # SimpleITK order
        nib.save(nib.Nifti1Image((prob > 0.5).astype(np.uint8), np.eye(4)), str(pdir / f"{cid}.nii.gz"))
        sp.append(dict(cache_id=cid, official="train", split="val"))
        m5a.append(dict(split="val", cache_id=cid, mask="auto", dice=0.8, volume_ml=1.0, diameter_mm=12.0,
                        t_stage="T1", n_lesions=1, side=1))
    sp.append(dict(cache_id="duke_test", official="test", split="test"))           # must never be read
    pd.DataFrame(sp).to_csv(tmp / "splits.csv", index=False)
    (tmp / "s5a").mkdir(); (tmp / "s5a" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    pd.DataFrame(m5a).to_csv(tmp / "s5a" / "measures.csv", index=False)
    pd.DataFrame([dict(split="val", cache_id=r["cache_id"], B0_dice=0.7, B0_rad_dice=0.75) for r in sp[:-1]]).to_csv(
        s3k / "per_patient.csv", index=False)
    return ["--cache_root", str(tmp / "data"), "--splits", str(tmp / "splits.csv"), "--s3k", str(s3k),
            "--s5a", str(tmp / "s5a"), "--config", str(cfg), "--out", str(tmp / "out"), "--workers", "2"], pdir


def test_end_to_end(tmp_path):
    args, pdir = _setup(tmp_path)
    out = tmp_path / "out"
    X.main(["--step", "candidates", "--name", "nnunet1000", "--pred_dir", str(pdir)] + args)
    assert (out / "plugin_rule.json").exists() and (out / "nnunet1000_table.csv").exists()
    raw = pd.read_csv(out / "nnunet1000_raw.csv")
    assert len(raw) == 8 and set(raw.orientation) == {"reversed"} and raw.disagreement.max() == 0
    t = pd.read_csv(out / "nnunet1000_table.csv")
    assert t.groupby("cache_id").size().max() == 2 and "duke_test" not in set(t.cache_id)
    X.main(["--step", "candidates", "--name", "nnunet1000", "--pred_dir", str(pdir)] + args)   # skips, no error

    X.main(["--step", "jury", "--no_parity"] + args)
    pp = pd.read_csv(out / "per_patient_subsets.csv")
    assert len(pp) == 8
    for n in ["raw"] + X.ARMS:
        assert pp[f"{n}_dice"].between(0, 1).all()
    odd = pp[pp.cache_id.str[-1].astype(int) % 2 == 1]
    assert (odd.perfect_dice > odd.keep_all_dice).all()                # the false blob costs Dice; oracle drops it
    cl = json.loads((out / "claims_dice.json").read_text())
    assert "M1_nnunet1000_dice" in cl

    X.main(["--step", "answers"] + args)
    R = pd.read_csv(out / "answers_summary.csv")
    assert {"raw", "B0_rad", "perfect", "segresnet_pipeline"} <= set(R.arm)
    r = R.set_index("arm")
    assert r.loc["perfect", "lesions"] == 1.0 and r.loc["raw", "lesions"] == 0.5
    assert 0 <= r.loc["raw", "all_fields"] <= 1
    assert "M3_nnunet1000_lesions" in json.loads((out / "claims_answers.json").read_text())


def test_parity_refuses_a_different_jury(tmp_path):
    args, _ = _setup(tmp_path)
    s3k = tmp_path / "s3k"
    _table(8, 77, "duke").to_csv(s3k / "val_table.csv", index=False)
    ids = sorted(pd.read_csv(s3k / "val_table.csv").cache_id.unique())
    pd.DataFrame([dict(split="val", cache_id=c, B0_dice=0.123, B0_rad_dice=0.456) for c in ids]).to_csv(
        s3k / "per_patient.csv", index=False)
    a = X.main.__globals__["argparse"].Namespace(s3k=str(s3k), config=args[args.index("--config") + 1])
    C, FB, fitted = X.fit_val_jury(a)
    with pytest.raises(SystemExit):
        X.check_parity(a, C, FB, fitted)
