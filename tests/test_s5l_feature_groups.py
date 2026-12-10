"""Synthetic tests for S5l (feature-group ablation). CPU, seconds."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s3i_subset_jury as S  # noqa: E402
import s3j_selection_tradeoff as J  # noqa: E402
import s3k_radiomics_matched as K  # noqa: E402
import s5l_feature_groups as L  # noqa: E402
from cids.radiomics import RAD_ALL  # noqa: E402


def _config(tmp):
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    C.update(outer_folds=2, inner_folds=2, hgb_grid=[dict(max_depth=2, learning_rate=0.1, max_iter=20)])
    p = tmp / "cfg.json"; p.write_text(json.dumps(C))
    return C, p


def _table(n, seed, prefix):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cid = f"{prefix}_{i:03d}"
        K_ = int(rng.integers(0, 5))
        G = 2000.0
        if K_ == 0:
            rows.append(dict(cache_id=cid, k=-1, rank=0, size_vox=0, inter_vox=0, gt_vox=G))
            continue
        sizes = np.sort(rng.integers(100, 3000, K_))[::-1]
        true = int(rng.integers(0, K_))
        for r in range(K_):
            on = r == true
            d = dict(cache_id=cid, k=r + 1, rank=r, size_vox=int(sizes[r]),
                     inter_vox=int(sizes[r] * 0.8) if on else 0, gt_vox=G,
                     n_cand=K_, log_seg_ml=np.log(sizes[r] / 1000), rel_size=sizes[r] / sizes[0],
                     is_largest=int(r == 0), seg_prob_mean=rng.uniform(.5, 1), seg_prob_max=rng.uniform(.5, 1))
            for c in RAD_ALL:
                d[c] = rng.normal(1.0 if on else 0.0)
            rows.append(d)
    df = pd.DataFrame(rows).fillna(0.0)
    return K.add_rel2(df)


def _make_s3k(tmp, C, corrupt=False):
    d = tmp / "s3k"; d.mkdir()
    _table(60, 0, "ispy2").to_csv(d / "train_oof_table.csv", index=False)
    _table(20, 1, "duke").to_csv(d / "val_table.csv", index=False)
    FA = list(C["finder_features"]); FB = FA + RAD_ALL + K.REL2
    pats = {s: J.load_patients(d / f"{s}_table.csv", FB, C["forbidden_features"]) for s in ("train_oof", "val")}
    folds = S.assign_folds([p["cid"] for p in pats["train_oof"]], C["outer_folds"], C["seed"])
    pd.DataFrame(sorted(folds.items()), columns=["cache_id", "outer_fold"]).to_csv(d / "folds.csv", index=False)
    # reference = the S3k recipe, written independently here
    dec = {s: {} for s in pats}
    for n, cols in (("B0", FA), ("B0_rad", FB)):
        for f in range(C["outer_folds"]):
            tr = [p for p in pats["train_oof"] if folds[p["cid"]] != f]
            arm, m, t, _ = K.fit_arm(n, cols, tr, C, C["seed"] + 101 * (f + 1))
            for p in pats["train_oof"]:
                if folds[p["cid"]] == f:
                    dec["train_oof"][(n, p["cid"])] = J.decide_threshold(arm, m, p, t)
        arm, m, t, _ = K.fit_arm(n, cols, pats["train_oof"], C, C["seed"])
        for p in pats["val"]:
            dec["val"][(n, p["cid"])] = J.decide_threshold(arm, m, p, t)
    pp = []
    for s, P in pats.items():
        for p in P:
            pp.append(dict(split=s, cache_id=p["cid"],
                           B0_dice=S.dice_counts(p["tgt"], dec[s][("B0", p["cid"])]),
                           B0_rad_dice=S.dice_counts(p["tgt"], dec[s][("B0_rad", p["cid"])])))
    pp = pd.DataFrame(pp)
    if corrupt:
        pp.loc[pp.index[0], "B0_rad_dice"] += 0.3
    pp.to_csv(d / "per_patient.csv", index=False)
    return d


def test_groups_cover_all_clues_once():
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    FA, FB, arms = L.arms_features(C)
    assert FB == FA + RAD_ALL + K.REL2                         # same order as S3k -> same models
    assert len(FB) == 24 and len(set(FB)) == 24
    assert sum(len(v) for v in L.GROUPS.values()) == 17
    for g, cols in L.GROUPS.items():
        assert arms[f"plus_{g}"] == FA + cols
        assert not set(cols) & set(arms[f"minus_{g}"]) and len(arms[f"minus_{g}"]) == 24 - len(cols)


def test_simple_rules():
    p = dict(K=3, size=np.array([1000., 300., 100.]), tgt=dict(I=np.array([0., 50., 0.])))
    r = L.simple_rules(p)
    assert r["keep_all"].all() and r["largest"].tolist() == [True, False, False]
    assert r["rel20"].tolist() == [True, True, False] and r["perfect"].tolist() == [False, True, False]
    assert all(v.size == 0 for v in L.simple_rules(dict(K=0, size=np.zeros(0), tgt=dict(I=np.zeros(0)))).values())


def test_end_to_end_parity_and_outputs(tmp_path):
    C, cfg = _config(tmp_path)
    s3k = _make_s3k(tmp_path, C)
    out = tmp_path / "out"
    L.main(["--s3k", str(s3k), "--config", str(cfg), "--out", str(out), "--arms", "plus_shape,minus_contrast"])
    df = pd.read_csv(out / "per_patient_subsets.csv")
    for n in ("B0", "B0_rad", "plus_shape", "minus_contrast", "keep_all", "largest", "rel20", "perfect"):
        assert f"{n}_dice" in df and f"{n}_subset" in df
    assert set(df.split) == {"train_oof", "val"} and not (df.split == "test").any()
    assert (df.perfect_dice >= df.B0_rad_dice - 1e-12).all()   # expert-touching set (single true blob here)
    assert (pd.read_csv(out / "dice_summary.csv").arm == "perfect").any()


def test_parity_failure_stops(tmp_path):
    C, cfg = _config(tmp_path)
    s3k = _make_s3k(tmp_path, C, corrupt=True)
    with pytest.raises(SystemExit):
        L.main(["--s3k", str(s3k), "--config", str(cfg), "--out", str(tmp_path / "o"), "--arms", "plus_shape"])
