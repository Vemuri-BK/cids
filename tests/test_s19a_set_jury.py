import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s19a_set_jury as Z  # noqa: E402

COLS = ["seg_prob_mean", "bright", "rank"]


def _tables(tmp, n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for split, m in (("train_oof", n), ("val", 15)):
        for i in range(m):
            cid = f"{split[:2]}{i:03d}"
            K = int(rng.integers(1, 5))
            tum = int(rng.integers(K))
            for k in range(K):
                t = k == tum
                rows.append(dict(split=split, cache_id=cid, k=k, rank=k, size_vox=1000, inter_vox=800 if t else 0,
                                 gt_vox=1000, seg_prob_mean=rng.uniform(.5, .9), bright=(1.0 if t else 0.0) + rng.normal(0, .3)))
    df = pd.DataFrame(rows)
    d = tmp / "s3k"; d.mkdir()
    for split, f in (("train_oof", "train_oof_table.csv"), ("val", "val_table.csv")):
        df[df.split == split].drop(columns="split").to_csv(d / f, index=False)
    ids = sorted(df[df.split == "train_oof"].cache_id.unique())
    pd.DataFrame(dict(cache_id=ids, outer_fold=[i % 5 for i in range(len(ids))])).to_csv(d / "folds.csv", index=False)
    pp = df.groupby(["split", "cache_id"]).size().reset_index()[["split", "cache_id"]].assign(B0_rad_dice=0.5)
    pp.to_csv(d / "per_patient.csv", index=False)
    return d


def test_set_jury_end_to_end(tmp_path, monkeypatch):
    L = types.ModuleType("s5l_feature_groups")
    L.arms_features = lambda C: (COLS[:1], COLS, {})
    monkeypatch.setitem(sys.modules, "s5l_feature_groups", L)
    monkeypatch.setitem(Z.HP, "epochs", 3)
    monkeypatch.setitem(Z.HP, "seeds", 1)
    d = _tables(tmp_path)
    cfg = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    cfg["forbidden_features"] = ["inter_vox", "gt_vox"]
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    Z.main(["--s3k", str(d), "--config", str(tmp_path / "c.json"), "--out", str(tmp_path / "o"), "--threads", "1",
            "--audit", str(tmp_path / "none.csv")])
    pp = pd.read_csv(tmp_path / "o" / "per_patient.csv")
    assert set(pp.split) == {"train_oof", "val"} and pp.ST.between(0, 1).all() and pp.MLP.between(0, 1).all()
    v = json.loads((tmp_path / "o" / "verdict.json").read_text())
    assert "PASS" in v and (tmp_path / "o" / "decision_rule.json").exists()


def test_verdict_rule():
    ref = np.array([0.0] * 10 + [0.8] * 90)
    st = np.array([0.0] * 5 + [0.8] * 95)
    assert Z.verdict(ref, st)["PASS"]
    assert not Z.verdict(ref, np.array([0.0] * 6 + [0.8] * 94))["PASS"]
