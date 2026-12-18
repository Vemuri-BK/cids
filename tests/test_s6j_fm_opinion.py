"""Tests for scripts/s6j_fm_opinion.py: prompts, a fake nnInteractive session, and the analyse step."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s6j_fm_opinion as J  # noqa: E402
from test_s6e_voi_conformal import _setup  # noqa: E402


def test_prompt_points_one_per_component():
    sh = (40, 40, 40); g = np.indices(sh)
    m = (((g[0] - 10) ** 2 + (g[1] - 20) ** 2 + (g[2] - 20) ** 2) <= 25) | \
        (((g[0] - 30) ** 2 + (g[1] - 20) ** 2 + (g[2] - 20) ** 2) <= 25)
    pts = J.prompt_points(m)
    assert len(pts) == 2 and all(m[p] for p in pts)


class FakeSession:
    n_set = 0
    def set_image(self, x):
        self.shape = x.shape[1:]; self.n_set += 1
    def set_target_buffer(self, b):
        self.target_buffer = b
    def add_point_interaction(self, p, include_interaction=True):
        self.target_buffer[p] = 1
    def add_bbox_interaction(self, b, include_interaction=True):
        self.target_buffer[b[0][0]:b[0][1], b[1][0]:b[1][1], b[2][0]:b[2][1]] = 1
    def reset_interactions(self):
        pass


def test_fm_mask_with_fake_session():
    import pytest
    pytest.importorskip("torch")
    m = J.fm_mask(FakeSession(), np.zeros((8, 8, 8)), [(1, 2, 3), (4, 4, 4)])
    assert m.sum() == 2 and m[1, 2, 3]


def test_axial_box_and_box_prompt():
    import pytest
    pytest.importorskip("torch")
    c = np.zeros((30, 30, 30), bool); c[10:15, 8:20, 5:9] = True; c[11:13, 9:12, 9] = True
    b = J.axial_box(c, pad=2)
    assert b[2][1] - b[2][0] == 1 and 5 <= b[2][0] <= 8                     # 2D: one axial slice of max area
    assert b[0] == [8, 17] and b[1] == [6, 22]
    fs, v = FakeSession(), np.zeros(c.shape)
    m = J.fm_mask(fs, v, [], [b])
    assert m.sum() == 9 * 16
    m2 = J.fm_mask(fs, v, [(1, 1, 1)])                                  # image set again, fresh buffer
    assert fs.n_set == 2 and m2.sum() == 1


def test_analyse(tmp_path):
    args = _setup(tmp_path)
    m5a = pd.read_csv(tmp_path / "s5a" / "measures.csv")
    m5a.loc[(m5a["mask"] == "auto") & (m5a.diameter_mm == 47.0), "dice"] = 0.3
    m5a.to_csv(tmp_path / "s5a" / "measures.csv", index=False)
    au = m5a[m5a["mask"] == "auto"].set_index("cache_id"); ex = m5a[m5a["mask"] == "expert"].set_index("cache_id")
    rows = []
    for cid, r in au.iterrows():
        e = ex.loc[cid]
        if r.volume_ml <= 0:
            rows.append(dict(cache_id=cid, split=r.split, n_prompts=0, fm_empty=1)); continue
        bad = r.dice < 0.5                                       # FM disagrees with poor masks and is closer to the truth
        row = dict(cache_id=cid, split=r.split, n_prompts=1, fm_empty=0, agree_dice=0.3 if bad else 0.9)
        row.update(box_empty=0, agree_dice_box=0.3 if bad else 0.9)
        for arm, src in (("auto", r), ("fm", e if bad else r), ("union", e if bad else r),
                         ("box", e if bad else r), ("boxunion", e if bad else r)):
            row.update({f"{arm}_dice": (0.8 if bad else r.dice) if arm != "auto" else r.dice,
                        f"{arm}_volume_ml": src.volume_ml, f"{arm}_diameter_mm": src.diameter_mm, f"{arm}_axial_mm": 0.0,
                        f"{arm}_t_stage": src.t_stage, f"{arm}_n_lesions": src.n_lesions, f"{arm}_side": src.side})
        rows.append(row)
    (tmp_path / "out").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(tmp_path / "out" / "fm_measures.csv", index=False)
    old, J.TOP = J.TOP, 0.20                     # synthetic data: the first 10% by risk are empty masks (never repaired)
    try:
        J.main(["--step", "analyse"] + args)
    finally:
        J.TOP = old
    c = json.loads((tmp_path / "out" / "fm_claims.json").read_text())
    assert c["G1"]["auc_tabfm"] >= c["G1"]["auc_tab"] - 1e-9
    assert {"G2_train_oof", "G3_train_oof"} <= set(c)
    R = pd.read_csv(tmp_path / "out" / "fm_repair.csv")
    rr = R[R.repair == "replace_with_fm"].set_index("split")
    assert (rr.n_repaired > 0).all() and (rr.all_fields > rr.auto_all_fields).all()
    assert c["G2_train_oof"]["holds"]
    assert {"V2a_train_oof", "V2b_train_oof"} <= set(c) and c["V2a_train_oof"]["n_repaired"] > 0
    assert "V2c" not in c                                             # no fm_candidates.csv in this test


def test_jury_fm_synthetic(tmp_path):
    """V2c on a synthetic candidate table: the FM agreement separates tumour candidates, so B0_rad_fm should win."""
    import s3k_radiomics_matched as K
    from cids.radiomics import RAD_ALL
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    C["hgb_grid"] = C["hgb_grid"][:1]
    rng = np.random.default_rng(0)
    feats = list(C["finder_features"]) + RAD_ALL + K.REL2
    rows, cand = [], []
    for split, n in (("train_oof", 200), ("val", 60)):
        for i in range(n):
            cid = f"{split[0]}_{i:03d}"; K_ = int(rng.integers(2, 5)); tum = int(rng.integers(0, K_))
            for j in range(K_):
                r = {c: float(rng.normal()) for c in feats}
                r.update(cache_id=cid, k=j + 1, rank=j, size_vox=1000.0, inter_vox=800.0 if j == tum else 0.0,
                         gt_vox=1000.0)
                rows.append((split, r))
                cand.append(dict(cache_id=cid, k=j + 1, cand_ml=1.0, cand_fm_agree_pt=0.9 if j == tum else 0.2,
                                 cand_fm_logv_pt=0.1, cand_fm_agree_box=0.8 if j == tum else 0.3, cand_fm_logv_box=0.1))
    s3k = tmp_path / "s3k"; out = tmp_path / "out"; s3k.mkdir(); out.mkdir()
    pp = []
    for split in ("train_oof", "val"):
        t = pd.DataFrame([r for s_, r in rows if s_ == split]); t.to_csv(s3k / f"{split}_table.csv", index=False)
        pp += [dict(split=split, cache_id=c, B0_rad_dice=np.nan) for c in t.cache_id.unique()]
    pd.DataFrame(pp).to_csv(s3k / "per_patient.csv", index=False)
    ids = sorted({r["cache_id"] for s_, r in rows if s_ == "train_oof"})
    pd.DataFrame(dict(cache_id=ids, outer_fold=np.arange(len(ids)) % 5)).to_csv(s3k / "folds.csv", index=False)
    pd.DataFrame(cand).to_csv(out / "fm_candidates.csv", index=False)
    (tmp_path / "cfg.json").write_text(json.dumps(C))
    class A_: pass
    a = A_(); a.s3k = str(s3k); a.folds = str(s3k / "folds.csv"); a.jury_config = str(tmp_path / "cfg.json")
    r = J.jury_fm(a, out)
    tr = r["train_oof"]
    assert tr["paired"]["mean_diff"] > 0.2 and tr["holds"]
    assert tr["candidate_auc"]["B0_rad_fm"] > tr["candidate_auc"]["B0_rad"]
    assert (out / "v2c_per_patient.csv").exists()


def test_append_row_aligned(tmp_path):
    f = tmp_path / "m.csv"
    J.append_row(f, dict(cache_id="a", split="t", n_prompts=1, fm_seconds=0.3, fm_empty=0))
    J.append_row(f, dict(cache_id="b", split="t", fm_empty=1))
    d = pd.read_csv(f).set_index("cache_id")
    assert d.loc["b", "fm_empty"] == 1 and np.isnan(d.loc["b", "fm_seconds"])


def test_candidate_table_error_patients():
    t = pd.DataFrame(dict(cache_id=["a", "a", "b"], k=[1, 2, 1]))
    cf = pd.DataFrame(dict(cache_id=["a", "a"], k=[1, 2], **{c: [0.5, 0.2] for c in J.CAND_RAW}))
    import pytest
    with pytest.raises(SystemExit):
        J.candidate_table(t, cf)
    out = J.candidate_table(t, cf, {"b"})
    assert out.loc[out.cache_id == "b", J.CAND_RAW].eq(0).all().all()
