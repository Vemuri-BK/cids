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
    def set_image(self, x):
        self.shape = x.shape[1:]
    def set_target_buffer(self, b):
        self.target_buffer = b
    def add_point_interaction(self, p, include_interaction=True):
        self.target_buffer[p] = 1
    def reset_interactions(self):
        pass


def test_fm_mask_with_fake_session():
    import pytest
    pytest.importorskip("torch")
    m = J.fm_mask(FakeSession(), np.zeros((8, 8, 8)), [(1, 2, 3), (4, 4, 4)])
    assert m.sum() == 2 and m[1, 2, 3]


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
        for arm, src in (("auto", r), ("fm", e if bad else r), ("union", e if bad else r)):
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
