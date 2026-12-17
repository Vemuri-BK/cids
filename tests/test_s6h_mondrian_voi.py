"""Tests for scripts/s6h_mondrian_voi.py and the CPU parts of scripts/s6g_tta.py (synthetic)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s6g_tta as G  # noqa: E402
import s6h_mondrian_voi as H  # noqa: E402
from test_s6e_voi_conformal import _setup  # noqa: E402


def test_flips_and_tta_features():
    assert len(set(G.FLIPS)) == 8 and () in G.FLIPS
    sh = (40, 40, 30); g = np.indices(sh)
    ball = ((g[0] - 20) ** 2 + (g[1] - 20) ** 2 + (g[2] - 15) ** 2) <= 36
    stable = G.features([np.where(ball, 0.9, 0.0)] * 8, ball)
    assert stable["tta_d3_std"] == 0 and stable["tta_pair_dice"] == 1.0 and stable["tta_largest_off"] == 0
    shaky = [np.where(ball if i % 2 else ball & (g[0] < 20), 0.9, 0.0) for i in range(8)]
    f = G.features(shaky, ball)
    assert f["tta_d3_std"] > 0 and f["tta_pair_dice"] < 1
    assert np.isnan(G.features([np.zeros(sh)] * 8, np.zeros(sh, bool))["tta_d3_std"])


def test_fold_of_train(tmp_path):
    for k, ids in ((0, ["a", "b"]), (1, ["c"])):
        d = tmp_path / f"fold{k}" / f"seg_fold{k}" / "heldout_pred"; d.mkdir(parents=True)
        (d.parent / "best.pt").write_text("x")
        for c in ids:
            np.savez(d / f"{c}.npz", prob=np.zeros(2))
    m = G.fold_of_train(tmp_path)
    assert m["a"].parent.name == "seg_fold0" and m["c"].parent.name == "seg_fold1"


def test_no_caliper_on_empty():
    a = H.no_caliper_on_empty(np.array(["caliper", "caliper", "click"], dtype=object), np.array([True, False, True]))
    assert list(a) == ["click", "caliper", "click"]


def test_end_to_end_with_tta(tmp_path):
    args = _setup(tmp_path)
    s5a = pd.read_csv(tmp_path / "s5a" / "measures.csv")
    ids = s5a[s5a["mask"] == "expert"].cache_id.unique()
    rng = np.random.default_rng(0)
    pd.DataFrame({"cache_id": ids, **{c: rng.random(len(ids)) for c in H.TTA_COLS}}).to_csv(tmp_path / "tta.csv", index=False)
    q = pd.read_csv(tmp_path / "s3n" / "train.csv"); q.loc[0, "risk_baseline"] = np.inf    # as S3n writes for empty masks
    q.to_csv(tmp_path / "s3n" / "train.csv", index=False)
    args[args.index("--out") + 1] = str(tmp_path / "h")
    H.main(args + ["--tta", str(tmp_path / "tta.csv")])
    o = tmp_path / "h"
    M = pd.read_csv(o / "mondrian_grid.csv")
    assert set(M.features) == {"no_tta", "with_tta"} and set(M.stratum) == {"all", "LOW", "HIGH"}
    SW = pd.read_csv(o / "cost_ratio_sweep.csv")
    e = SW[(SW.policy == "qc_caliper") & (SW.ratio == 1.0)]
    assert (e.n_caliper >= 0).all() and "voi_clean_u" in set(SW.policy)
    cfg = json.loads((o / "candidate_config.json").read_text())
    assert cfg["chosen_on"] == "train_oof" and cfg["p_high"] in H.P_HIGH
