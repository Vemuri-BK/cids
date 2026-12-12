"""Synthetic end-to-end test for S5p (Level 2 leave-one-hospital-out pipeline). CPU."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s5p_loho_pipeline as P  # noqa: E402
from test_s5l_feature_groups import _config, _table  # noqa: E402

SH = (64, 64, 40)


def ball(c, r):
    g = np.indices(SH)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def test_components_match_s3a_rule():
    m = ball((20, 20, 20), 6) | ball((45, 45, 20), 3) | ball((50, 10, 10), 1)
    lab, c = P.components(m)
    assert [s for _, s in c] == sorted([s for _, s in c], reverse=True) and len(c) == 2      # tiny one dropped
    lab, c = P.components(ball((50, 10, 10), 1))
    assert len(c) == 1                                                                          # largest kept even if tiny


def _setup(tmp):
    C, cfg = _config(tmp)
    rng = np.random.default_rng(0)
    cache = tmp / "data"; (cache / "train").mkdir(parents=True); (cache / "val").mkdir()
    s3k = tmp / "s3k"; s3k.mkdir()
    tr = pd.concat([_table(30, i, h.lower()) for i, h in enumerate(P.HOSPITALS)])
    tr.to_csv(s3k / "train_oof_table.csv", index=False)
    _table(4, 9, "nact").assign(cache_id=lambda x: x.cache_id.str.replace("nact_", "nact_v")).to_csv(
        s3k / "val_table.csv", index=False)
    pp = [dict(split="train_oof", cache_id=c, B0_dice=0.5, B0_rad_dice=0.6) for c in sorted(tr.cache_id.unique())]
    pd.DataFrame(pp).to_csv(s3k / "per_patient.csv", index=False)
    sp, s5k = [], []
    lohodev = tmp / "lohodev"
    for h in ("DUKE", "ISPY1"):
        d = lohodev / f"seg_{h}"; (d / "heldout_pred").mkdir(parents=True)
        (d / "heldout_summary.json").write_text("{}")
        met = []
        for i in range(8):
            cid = f"{h.lower()}_{i:03d}"
            gt = ball((25, 30, 20), 6 + i % 3)
            img = np.stack([rng.random(SH) * 0.2, rng.random(SH) * 0.2]).astype(np.float32)
            img[1][gt] += 0.7; img[:, 2:62] += 0.1
            np.savez(cache / "train" / f"{cid}.npz", image=img, label=gt[None].astype(np.uint8))
            prob = np.where(gt, 0.9, 0.0); prob[ball((50, 50, 20), 4)] = 0.7 if i % 2 else 0.0
            np.savez_compressed(d / "heldout_pred" / f"{cid}.npz", mask=(prob > .5).astype(np.uint8),
                                prob=np.round(prob * 255).astype(np.uint8))
            met.append(dict(cache_id=cid, dice=0.8))
            s5k.append(dict(split="train_oof", cache_id=cid, arm="B0_rad", dice=0.9, volume_ml=1.0, diameter_mm=10.0,
                            t_stage="T1", n_lesions=1, side=1))
        pd.DataFrame(met).to_csv(d / "heldout_metrics.csv", index=False)
    for h in P.HOSPITALS:
        for i in range(30):
            sp.append(dict(cache_id=f"{h.lower()}_{i:03d}", official="train", split="train"))
    sp.append(dict(cache_id="duke_test1", official="test", split="test"))
    spl = pd.DataFrame(sp)
    hosp = spl.cache_id.str.split("_").str[0].str.upper()
    for h in P.HOSPITALS:
        spl[f"lohodev_{h}"] = ["excluded" if s == "test" else ("heldout" if (c == h and int(i.split("_")[1]) < 8) else
                               ("train" if c != h else "unused")) for s, c, i in zip(spl.split, hosp, spl.cache_id)]
    spl.to_csv(tmp / "splits.csv", index=False)
    (tmp / "s5a").mkdir(); (tmp / "s5a" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    (tmp / "s5k").mkdir(); pd.DataFrame(s5k).to_csv(tmp / "s5k" / "measures.csv", index=False)
    return ["--lohodev", str(lohodev), "--cache_root", str(cache), "--splits", str(tmp / "splits.csv"),
            "--s3k", str(s3k), "--s5a", str(tmp / "s5a"), "--s5k", str(tmp / "s5k"), "--config", str(cfg),
            "--out", str(tmp / "out"), "--workers", "2"]


def test_end_to_end(tmp_path):
    args = _setup(tmp_path)
    out = tmp_path / "out"
    P.main(["--step", "candidates"] + args)
    t = pd.read_csv(out / "DUKE_table.csv")
    assert set(t.cache_id) == {f"duke_{i:03d}" for i in range(8)}
    assert t[t.cache_id == "duke_001"].k.ge(0).sum() == 2 and t[t.cache_id == "duke_000"].k.ge(0).sum() == 1
    for c in ("rad_sphericity", "rad_dist_to_dom_mm", "rel_seg_prob", "rel_ring_cnr", "seg_prob_mean"):
        assert c in t and t[c].notna().all()
    P.main(["--step", "jury"] + args)
    df = pd.read_csv(out / "per_patient_subsets.csv")
    assert len(df) == 16 and (df.perfect_dice > 0.99).all() and (df.segresnet_raw_dice == 0.8).all()
    c = json.loads((out / "claims.json").read_text())
    assert c["hospitals"] == ["DUKE", "ISPY1"] and not c["complete"] and "L2a_jury_vs_size_rule" in c
    assert json.loads((out / "loho_pipeline_rule.json").read_text())["L2a"].startswith("pooled")
    P.main(["--step", "answers"] + args)
    m = pd.read_csv(out / "measures.csv")
    assert set(m.arm) == {"expert"} | set(P.ARMS)
    s = pd.read_csv(out / "answers_summary.csv").set_index(["hospital", "arm"])
    assert s.loc[("ALL", "perfect"), "lesions"] == 1.0 and s.loc[("ALL", "keep_all"), "lesions"] == 0.5
    P.main(["--step", "answers"] + args)                                    # nothing new: no duplicates
    assert len(pd.read_csv(out / "measures.csv")) == len(m)


def test_test_patients_refused(tmp_path):
    args = _setup(tmp_path)
    sp = pd.read_csv(tmp_path / "splits.csv")
    sp.loc[sp.cache_id == "duke_test1", "lohodev_DUKE"] = "heldout"
    sp.to_csv(tmp_path / "splits.csv", index=False)
    with pytest.raises(SystemExit):
        P.main(["--step", "candidates"] + args)


def test_parity(tmp_path):
    """Build a 'S3k val table' with the same code, then parity must pass; a changed value must fail."""
    args = _setup(tmp_path)
    cache = tmp_path / "data"
    vc = tmp_path / "vcases"; vc.mkdir()
    rows, rad = [], []
    for i in range(3):
        cid = f"duke_v{i}"
        gt = ball((25, 30, 20), 7)
        img = np.stack([np.zeros(SH), np.where(gt, 0.9, 0.1)]).astype(np.float32)
        np.savez(cache / "train" / f"{cid}.npz", image=img, label=gt[None].astype(np.uint8))   # val = official train
        prob = np.round(np.where(gt | ball((50, 50, 20), 4), 0.8, 0) * 255).astype(np.uint8)
        np.savez(vc / f"{cid}.npz", seg=prob)
        np.savez(tmp_path / f"{cid}_p.npz", prob=prob)
        r, q = P._case((cid, str(cache / "train" / f"{cid}.npz"), str(tmp_path / f"{cid}_p.npz"), str(tmp_path / f"{cid}_c.npz")))
        rows += r; rad += q
    t = P.assemble(rows, rad)
    (tmp_path / "s3k" / "val_table.csv").unlink()
    t.to_csv(tmp_path / "s3k" / "val_table.csv", index=False)
    a = args + ["--val_cases", str(vc), "--n_parity", "3"]
    P.main(["--step", "parity"] + a)
    t.loc[0, "seg_prob_mean"] += 0.01
    t.to_csv(tmp_path / "s3k" / "val_table.csv", index=False)
    with pytest.raises(SystemExit):
        P.main(["--step", "parity"] + a)
