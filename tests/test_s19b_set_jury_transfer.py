import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s19a_set_jury as Z  # noqa: E402
import s19b_set_jury_transfer as T  # noqa: E402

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


def test_transfer_end_to_end(tmp_path, monkeypatch):
    L = types.ModuleType("s5l_feature_groups")
    L.arms_features = lambda C: (COLS[:1], COLS, {})
    monkeypatch.setitem(sys.modules, "s5l_feature_groups", L)
    monkeypatch.setitem(Z.HP, "epochs", 2)
    monkeypatch.setitem(Z.HP, "seeds", 1)
    rng = np.random.default_rng(0)
    tr = [f"t{i:03d}" for i in range(50)]; va = [f"v{i:03d}" for i in range(12)]
    s3k = tmp_path / "s3k"; s3k.mkdir(); s6a = tmp_path / "s6a"; s6a.mkdir()
    _cands(tr, rng).to_csv(s3k / "train_oof_table.csv", index=False)
    _cands(va, rng).to_csv(s3k / "val_table.csv", index=False)
    pd.DataFrame(dict(cache_id=tr, outer_fold=[i % 5 for i in range(50)])).to_csv(s3k / "folds.csv", index=False)
    s19 = tmp_path / "s19a"; s19.mkdir()
    pd.DataFrame(dict(split=["train_oof"] * 50 + ["val"] * 12, cache_id=tr + va, ST=0.5)).to_csv(s19 / "per_patient.csv", index=False)
    for name, vname in (("nnu", "nnunet1000"), ("res", "resenc1000")):
        d = tmp_path / name; d.mkdir()
        _cands(tr, rng).to_csv(d / "nnunet_oof_train_table.csv", index=False)
        _cands(va, rng).to_csv(s6a / f"{vname}_table.csv", index=False)
        pd.DataFrame(dict(cache_id=va, raw_dice=0.6)).to_csv(s6a / f"{vname}_raw.csv", index=False)
        pd.DataFrame(dict(split=["train_oof"] * 50 + ["val"] * 12, cache_id=tr + va, raw_dice=0.3,
                          transfer_dice=0.6)).to_csv(d / "per_patient.csv", index=False)
    cfg = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text()); cfg["forbidden_features"] = ["inter_vox"]
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    T.main(["--s3k", str(s3k), "--s19a", str(s19), "--nnunet", str(tmp_path / "nnu"), "--resenc", str(tmp_path / "res"),
            "--s6a", str(s6a), "--config", str(tmp_path / "c.json"), "--threads", "1", "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "verdict.json").read_text())
    assert set(v) >= {"nnunet", "resenc", "parity_s19a"}
    pp = pd.read_csv(tmp_path / "o" / "per_patient.csv")
    assert set(pp.segmenter) == {"segresnet", "nnunet", "resenc"} and len(pp) == 3 * 62


def test_holm():
    assert list(np.round(T.holm(np.array([0.01, 0.02])), 3)) == [0.02, 0.02]
