import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s19a_set_jury as Z  # noqa: E402
import s21a_pooled_jury as P  # noqa: E402

COLS = ["seg_prob_mean", "bright", "rank"]


def _cands(ids, rng):
    rows = []
    for cid in ids:
        K = int(rng.integers(1, 5)); tum = int(rng.integers(K))
        for k in range(K):
            t = k == tum
            rows.append(dict(cache_id=cid, k=k, rank=k, size_vox=1000, inter_vox=800 if t else 0, gt_vox=1000,
                             seg_prob_mean=rng.uniform(.5, .9), bright=(1.0 if t else 0.0) + rng.normal(0, .3)))
    return pd.DataFrame(rows)


def _world(tmp, rng, n=40):
    ids = [f"p{i:03d}" for i in range(n)]
    d = {k: tmp / k for k in ("s3k", "nnu", "res", "swin", "s19a", "s19b")}
    for v in d.values():
        v.mkdir()
    _cands(ids, rng).to_csv(d["s3k"] / "train_oof_table.csv", index=False)
    pd.DataFrame(dict(cache_id=ids, outer_fold=[i % 5 for i in range(n)])).to_csv(d["s3k"] / "folds.csv", index=False)
    pd.DataFrame(dict(split="train_oof", cache_id=ids, B0_rad_dice=0.5)).to_csv(d["s3k"] / "per_patient.csv", index=False)
    for k in ("nnu", "res", "swin"):
        _cands(ids, rng).to_csv(d[k] / "nnunet_oof_train_table.csv", index=False)
        pd.DataFrame(dict(split="train_oof", cache_id=ids, raw_dice=0.3, transfer_dice=0.5, refit_dice=0.5,
                          ST_dice=0.5)).to_csv(d[k] / "per_patient.csv", index=False)
    pd.DataFrame(dict(backbone="segresnet", split="train_oof", cache_id=ids * 2, arm=["raw"] * n + ["jury"] * n,
                      dice=0.3)).to_csv(tmp / "s8a.csv", index=False)
    pd.DataFrame(dict(split="train_oof", cache_id=ids, ST=0.5)).to_csv(d["s19a"] / "per_patient.csv", index=False)
    pd.DataFrame(dict(split="train_oof", segmenter=["nnunet"] * n + ["resenc"] * n, cache_id=ids * 2, ST=0.5)).to_csv(
        d["s19b"] / "per_patient.csv", index=False)
    return d


def test_pooled_end_to_end(tmp_path, monkeypatch):
    L = types.ModuleType("s5l_feature_groups"); L.arms_features = lambda C: (COLS[:1], COLS, {})
    monkeypatch.setitem(sys.modules, "s5l_feature_groups", L)

    class Arm:
        def scores(self, model, p):
            return p["feats"]["bright"].to_numpy(float)
    K = types.ModuleType("s3k_radiomics_matched"); K.fit_arm = lambda name, cols, tr, C, seed: (Arm(), None, 0.5, {})
    monkeypatch.setitem(sys.modules, "s3k_radiomics_matched", K)
    monkeypatch.setitem(Z.HP, "epochs", 2); monkeypatch.setitem(Z.HP, "seeds", 1)
    rng = np.random.default_rng(0)
    d = _world(tmp_path, rng)
    cfg = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text()); cfg["forbidden_features"] = ["inter_vox"]
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    P.main(["--s3k", str(d["s3k"]), "--nnunet", str(d["nnu"]), "--resenc", str(d["res"]), "--swin", str(d["swin"]),
            "--s8a", str(tmp_path / "s8a.csv"), "--s19a", str(d["s19a"]), "--s19b", str(d["s19b"]),
            "--folds", str(d["s3k"] / "folds.csv"), "--config", str(tmp_path / "c.json"), "--workers", "0",
            "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "verdict.json").read_text())
    assert set(v["ST"]) >= set(P.SEGS) and set(v["HGB"]) >= set(P.SEGS)
    pp = pd.read_csv(tmp_path / "o" / "per_patient.csv")
    assert set(pp.arm) == {"J_loso", "J_all", "J_refit", "parity"} and pp.dice.between(0, 1).all()
    # resumable: a second run does no new job
    n = len(list((tmp_path / "o" / "parts").glob("*.csv")))
    assert n == len(P.jobs_for(["ST", "HGB"]))


def test_holm_and_jobs():
    assert list(np.round(P.holm([0.01, 0.04, 0.03, 0.001]), 3)) == [0.03, 0.06, 0.06, 0.004]
    j = P.jobs_for(["ST"])
    assert len(j) == 5 * (4 + 1 + 4) and all(s not in pool for r, a, pool, t, f in j if a == "J_loso" for s in t)
