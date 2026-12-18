import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s7a_newhospital_jury as N  # noqa: E402


def test_click_tgt():
    p = dict(K=3, tgt=dict(I=np.array([0., 50., 10.]), V=np.array([100., 80., 40.]), G=70.))
    t = N.click_tgt(p)
    assert list(t["I"]) == [0, 80, 0] and t["G"] == 80
    p2 = dict(K=2, tgt=dict(I=np.zeros(2), V=np.array([5., 6.]), G=30.))
    assert N.click_tgt(p2)["I"].sum() == 0


def test_holm():
    assert list(N.holm(np.array([0.01, 0.04, 0.03, 0.2]))) == [True, False, False, False]
    assert list(N.holm(np.array([0.001, 0.012, 0.02, 0.2]))) == [True, True, True, False]


def _tables(tmp, shift):
    """Synthetic candidates: feature f0 marks the tumour; at the target hospitals the sign of f1 flips."""
    import s5l_feature_groups as L
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    C["hgb_grid"] = C["hgb_grid"][:1]
    _, FB, _ = L.arms_features(C)
    rng = np.random.default_rng(0)
    def rows(prefix, n, flip):
        out = []
        for i in range(n):
            cid = f"{prefix}_{i:03d}"; K = int(rng.integers(2, 5)); tum = int(rng.integers(0, K))
            for j in range(K):
                r = {c: float(rng.normal()) for c in FB}
                is_t = j == tum
                r[FB[1]] = (2.0 if is_t else -2.0) * (-1 if flip else 1) + rng.normal() * 0.3
                r.update(cache_id=cid, k=j + 1, rank=j, size_vox=1000.0, inter_vox=800.0 if is_t else 0.0, gt_vox=1000.0)
                out.append(r)
        return out
    s3k = tmp / "s3k"; s5p = tmp / "s5p"; s3k.mkdir(); s5p.mkdir()
    pd.DataFrame(rows("ispy1", 40, False)).to_csv(s3k / "train_oof_table.csv", index=False)   # whole patients per file
    pd.DataFrame(rows("ispy2", 40, False)).to_csv(s3k / "val_table.csv", index=False)
    pp = []
    for h in ("DUKE", "NACT"):
        t = pd.DataFrame(rows(h.lower(), 44, shift)); t.to_csv(s5p / f"{h}_table.csv", index=False)
        pp += [dict(cache_id=c, loho_B0_rad_dice=0.0, largest_dice=0.5, perfect_dice=0.8, inhospital_B0_rad_dice=0.8,
                    segresnet_raw_dice=0.5) for c in t.cache_id.unique()]
    pd.DataFrame(pp).to_csv(s5p / "per_patient_subsets.csv", index=False)
    (tmp / "cfg.json").write_text(json.dumps(C))
    return s3k, s5p


def test_end_to_end_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(N, "NS", [0, 5, 20]); monkeypatch.setattr(N, "DRAWS", 1)
    monkeypatch.setattr(N, "TESTS", [("retune", 20), ("refit", 20)])
    s3k, s5p = _tables(tmp_path, shift=True)
    out = tmp_path / "out"
    N.main(["--s3k", str(s3k), "--s5p", str(s5p), "--config", str(tmp_path / "cfg.json"), "--out", str(out),
            "--hospitals", "DUKE,NACT", "--workers", "1", "--no_parity"])
    c = json.loads((out / "claims.json").read_text())
    assert (out / "newhospital_rule.json").exists()
    refit = [t for t in c["A"]["tests"] if t["test"] == "refit N=20"][0]
    assert refit["diff"] > 0.1 and c["A"]["holds"]            # a flipped feature is learnt back from target clicks
    per = pd.read_csv(out / "per_patient.csv")
    ev = set(pd.read_csv(out / "split.csv").query("part == 'evaluation'").cache_id)
    assert set(per.cache_id) <= ev                                # only evaluation patients are scored
