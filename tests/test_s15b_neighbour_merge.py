import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s15b_neighbour_merge as M  # noqa: E402


def _case(tmp, split, cid, blobs, gt_vox, kept, rows, pp):
    lab = np.zeros((40, 40, 20), np.int32)
    for k, (x0, x1, inter) in blobs.items():
        lab[x0:x1, 10:20, 5:10] = k
        rows.append(dict(cache_id=cid, k=k, size_vox=int((lab == k).sum()), inter_vox=inter, gt_vox=gt_vox))
    d = tmp / f"cases_{split}"; d.mkdir(exist_ok=True)
    np.savez(d / f"{cid}.npz", lab=lab)
    g = pd.DataFrame(rows[-len(blobs):]).set_index("k")
    pp.append(dict(split=split, cache_id=cid, B0_rad_subset="+".join(map(str, kept)), B0_rad_dice=M.dice(g, kept)))


def test_pairs_and_merge(tmp_path):
    lab = np.zeros((30, 10, 10), np.int32); lab[0:5] = 1; lab[8:12] = 2; lab[25:30] = 3
    np.savez(tmp_path / "c.npz", lab=lab)
    r = pd.DataFrame(M.pair_dists(("c", str(tmp_path / "c.npz"), [1, 2, 3], [500, 400, 500])))
    assert r[(r.a == 1) & (r.b == 2)].dist_mm.iloc[0] == 4.0
    assert M.merged([1], r, 5) == [1, 2] and M.merged([1], r, 3) == [1] and M.merged([], r, 5) == []


def test_end_to_end(tmp_path):
    rows_t, rows_v, pp = [], [], []
    # adjacent tumour piece dropped: kept 1 (false), tumour 2 touches it -> rescued at 2+ mm
    _case(tmp_path, "train_oof", "a", {1: (0, 10, 0), 2: (11, 20, 400)}, 450, [1], rows_t, pp)
    # correct kept tumour, far false blob -> unchanged
    _case(tmp_path, "train_oof", "b", {1: (0, 10, 450), 2: (30, 40, 0)}, 500, [1], rows_t, pp)
    for i in range(4):
        _case(tmp_path, "train_oof", f"c{i}", {1: (0, 10, 0), 2: (11, 20, 400)}, 450, [1], rows_t, pp)
    _case(tmp_path, "val", "v", {1: (0, 10, 450)}, 500, [1], rows_v, pp)
    pd.DataFrame(rows_t).to_csv(tmp_path / "t.csv", index=False)
    pd.DataFrame(rows_v).to_csv(tmp_path / "v.csv", index=False)
    pd.DataFrame(pp).to_csv(tmp_path / "pp.csv", index=False)
    pd.DataFrame([dict(cache_id="a", cause="dropped_by_jury")]).to_csv(tmp_path / "f.csv", index=False)
    out = tmp_path / "o"
    M.main(["--s3k", str(tmp_path / "pp.csv"), "--train", str(tmp_path / "t.csv"), "--train_cases", str(tmp_path / "cases_train_oof"),
            "--val", str(tmp_path / "v.csv"), "--val_cases", str(tmp_path / "cases_val"), "--s11a", str(tmp_path / "f.csv"),
            "--out", str(out)])
    s = pd.read_csv(out / "summary.csv")
    p = s[(s.split == "train_oof") & (s.d_mm == 5)].iloc[0]
    assert p.rescued == 5 and p.new_fail == 0 and p.fail01_jury == 5
    assert json.loads((out / "decision_rule_check.json").read_text())["c1"]
    d = pd.read_csv(out / "dropped_by_jury.csv")
    assert len(d) == 1 and d.dice_d1.iloc[0] < 0.1 and d.dice_d2.iloc[0] > 0.1   # 1-voxel gap = 2 mm
    assert (out / "pair_dist_train_oof.csv").exists()
