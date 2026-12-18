import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s6k_nnunet_oof_jury as M  # noqa: E402


def _rows(rng, FB, ids, flip):
    out = []
    for cid in ids:
        K = int(rng.integers(2, 5)); tum = int(rng.integers(0, K))
        for j in range(K):
            r = {c: float(rng.normal()) for c in FB}
            r[FB[1]] = (2.0 if j == tum else -2.0) * (-1 if flip else 1) + rng.normal() * 0.3
            r.update(cache_id=cid, k=j + 1, rank=j, size_vox=1000.0 + 300 * j, inter_vox=800.0 if j == tum else 0.0,
                     gt_vox=1000.0)
            out.append(r)
    return out


def test_jury_step_synthetic(tmp_path):
    import s5l_feature_groups as L
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    C["hgb_grid"] = C["hgb_grid"][:1]; C["outer_folds"] = 3
    (tmp_path / "cfg.json").write_text(json.dumps(C))
    _, FB, _ = L.arms_features(C)
    rng = np.random.default_rng(0)
    tr = [f"duke_{i:03d}" for i in range(45)] + [f"ispy2_{i:03d}" for i in range(45)]
    va = [f"nact_{i:03d}" for i in range(20)]
    s3k = tmp_path / "s3k"; s6a = tmp_path / "s6a"; out = tmp_path / "out"
    for d in (s3k, s6a, out):
        d.mkdir()
    pd.DataFrame(_rows(rng, FB, tr, False)).to_csv(s3k / "train_oof_table.csv", index=False)
    pd.DataFrame(_rows(rng, FB, tr, True)).to_csv(out / "nnunet_oof_train_table.csv", index=False)  # other segmenter
    pd.DataFrame(dict(cache_id=tr, raw_dice=0.5)).to_csv(out / "nnunet_oof_train_raw.csv", index=False)
    pd.DataFrame(dict(cache_id=tr, outer_fold=np.arange(len(tr)) % 3)).to_csv(tmp_path / "folds.csv", index=False)
    pd.DataFrame(_rows(rng, FB, va, True)).to_csv(s6a / "nnunet1000_table.csv", index=False)
    pd.DataFrame(dict(cache_id=va, raw_dice=0.5)).to_csv(s6a / "nnunet1000_raw.csv", index=False)
    M.main(["--step", "jury", "--s3k", str(s3k), "--s6a", str(s6a), "--folds", str(tmp_path / "folds.csv"),
            "--config", str(tmp_path / "cfg.json"), "--out", str(out), "--no_parity"])
    c = json.loads((out / "claims.json").read_text())
    assert (out / "nnunet_oof_rule.json").exists()
    assert c["R3"]["diff"] > 0.2 and c["R3"]["holds"]          # flipped clue: only the refitted jury learns it
    per = pd.read_csv(out / "per_patient.csv")
    assert set(per[per.split == "train_oof"].cache_id) == set(tr) and len(per) == len(tr) + len(va)
