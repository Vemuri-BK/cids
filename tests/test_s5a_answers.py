"""Tests for scripts/s5a_answers.py (synthetic volumes and tables; no patient data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5a_answers as A  # noqa: E402


def ball(shape, c, r):
    g = np.indices(shape).transpose(1, 2, 3, 0)
    return ((g - np.asarray(c)) ** 2).sum(-1) <= r * r


def test_diameter_and_volume_of_a_ball():
    m = ball((80, 80, 80), (40, 40, 40), 15)                   # diameter ~31 mm
    d = A.feret_diameter(m)
    assert 30 <= d <= 33
    assert abs(m.sum() / 1000 - 4 / 3 * np.pi * 15 ** 3 / 1000) < 0.3


def test_t_stage_rule():
    assert A.t_stage(12) == "T1" and A.t_stage(20) == "T1" and A.t_stage(20.5) == "T2"
    assert A.t_stage(50) == "T2" and A.t_stage(51) == "T3" and A.t_stage(0, empty=True) == "T0"


def test_answers_lesions_side_and_empty():
    shape = (100, 60, 60)
    body = np.ones(shape, bool)
    m = ball(shape, (20, 30, 30), 8) | ball(shape, (35, 30, 30), 4)     # two lesions, left of midline (axis 0)
    r = A.answers(m, body, lr_axis=0)
    assert r["n_lesions"] == 2 and r["multifocal"] and r["side"] == -1 and r["t_stage"] == "T1"
    r2 = A.answers(ball(shape, (80, 30, 30), 8), body, 0)
    assert r2["side"] == 1
    r0 = A.answers(np.zeros(shape, bool), body, 0)
    assert r0["t_stage"] == "T0" and r0["n_lesions"] == 0
    tiny = np.zeros(shape, bool); tiny[50, 30, 30:35] = True               # 5 voxels < 0.1 ml: not a lesion
    assert A.answers(m | tiny, body, 0)["n_lesions"] == 2


def test_click_and_nearest_blob():
    shape = (60, 60, 60)
    gt = ball(shape, (30, 30, 30), 6)
    p = A.deepest_point(gt)
    assert np.abs(np.array(p) - 30).max() <= 1
    lab = np.zeros(shape, np.int32)
    lab[ball(shape, (30, 30, 30), 5)] = 7                                  # candidate under the click
    lab[ball(shape, (10, 10, 10), 3)] = 3
    assert (A.nearest_blob(lab, p) == (lab == 7)).all()
    lab2 = np.where(lab == 7, 0, lab)                                      # no candidate under the click
    assert (A.nearest_blob(lab2, p) == (lab2 == 3)).all()


def _measures(n=200, seed=0):
    """Synthetic measures: automatic answers wrong for the first 30 patients, which the QC ranks riskiest;
    the click repair fixes them."""
    rng = np.random.default_rng(seed)
    rows, qc = [], []
    for i in range(n):
        cid = f"p{i:04d}"
        t = rng.choice(["T1", "T2", "T3"])
        bad = i < 30
        for mask, tt, d in (("expert", t, 1.0), ("auto", ("T0" if bad else t), (0.0 if bad else 0.8)),
                            ("click", t, 0.8)):
            rows.append(dict(split="train_oof", cache_id=cid, mask=mask, dice=d, volume_ml=2.0, diameter_mm=25.0,
                             t_stage=tt, n_lesions=1, multifocal=False, side=1))
        qc.append(dict(cache_id=cid, risk_baseline=(1.0 - i / n), is_empty=0))
    return pd.DataFrame(rows), pd.DataFrame(qc)


def test_budget_curve_and_claims(tmp_path):
    m, qc = _measures()
    f = tmp_path / "qc.csv"; qc.to_csv(f, index=False)
    curves, claims, aud = A.analyse(m, f, "train_oof", dict(n=500, seed=0))
    c = pd.DataFrame(curves)
    q = c[c.policy == "qc"].set_index("budget").t_stage_acc
    r = c[c.policy == "random"].set_index("budget").t_stage_acc
    assert abs(q[0.0] - 170 / 200) < 1e-9 and q[0.2] == 1.0 and q[1.0] == 1.0
    assert r[0.10] < q[0.10]                                               # QC ranking beats random
    assert claims["C1"]["holds"] and claims["C2"]["holds"]
    assert aud.loc["T1"].sum() + aud.loc["T2"].sum() + aud.loc["T3"].sum() == 200


def test_measure_step_end_to_end(tmp_path):
    """Tiny fake cache + candidate maps + S3k table -> measure step runs and auto Dice reproduces S3k."""
    import json
    rng = np.random.default_rng(1)
    shape = (40, 40, 40)
    (tmp_path / "cache" / "train").mkdir(parents=True); (tmp_path / "cache" / "val").mkdir()
    (tmp_path / "cases_tr").mkdir(); (tmp_path / "cases_va").mkdir()
    sp, pp = [], []
    for split, cs, off, n in (("train_oof", "train", "train", 6), ("val", "val", "test", 2)):
        for i in range(n):
            cid = f"duke_{split[:2]}{i}"
            gt = ball(shape, (12 + i, 20, 20), 4)
            img = np.stack([rng.random(shape) * 0.1 + 0.5, rng.random(shape) * 0.1 + 0.5]).astype(np.float32)
            np.savez(tmp_path / "cache" / ("train" if off == "train" else "val") / f"{cid}.npz",
                     image=img, label=gt[None].astype(np.uint8))
            lab = np.zeros(shape, np.int32); lab[ball(shape, (12 + i, 20, 20), 3)] = 2
            lab[ball(shape, (32, 20, 20), 3)] = 5
            np.savez(tmp_path / ("cases_tr" if split == "train_oof" else "cases_va") / f"{cid}.npz", lab=lab)
            sp.append(dict(cache_id=cid, split=cs, official=off))
            inter = (gt & (lab == 2)).sum()
            d = 2 * inter / (gt.sum() + (lab == 2).sum())
            pp.append(dict(split=split, cache_id=cid, B0_rad_subset="2", B0_rad_dice=d))
    pd.DataFrame(sp).to_csv(tmp_path / "splits.csv", index=False)
    (tmp_path / "s3k").mkdir(); pd.DataFrame(pp).to_csv(tmp_path / "s3k" / "per_patient.csv", index=False)
    out = tmp_path / "out"
    A.main(["--step", "measure", "--out", str(out), "--cache_root", str(tmp_path / "cache"),
            "--splits", str(tmp_path / "splits.csv"), "--s3k", str(tmp_path / "s3k"),
            "--train_cases", str(tmp_path / "cases_tr"), "--val_cases", str(tmp_path / "cases_va"), "--workers", "2"])
    m = pd.read_csv(out / "measures.csv")
    assert len(m) == 8 * 3 and set(m["mask"]) == {"expert", "auto", "click"}
    a = m[m["mask"] == "auto"].set_index("cache_id").dice
    ref = pd.DataFrame(pp).set_index("cache_id").B0_rad_dice
    assert (a - ref.reindex(a.index)).abs().max() < 1e-9
    assert json.loads((out / "geometry.json").read_text())["lr_axis"] in (0, 1, 2)
