"""Synthetic tests for S5k (selection -> answers). CPU, seconds."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5k_selection_answers as K  # noqa: E402

A = K.A


def ball(c, r, sh=(80, 80, 50)):
    g = np.indices(sh)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def _setup(tmp, n=8):
    for d in ("cache/train", "cache/val", "tr_cases", "va_cases", "s5a"):
        (tmp / d).mkdir(parents=True)
    sp, sub, m5a = [], [], []
    for i in range(n):
        split, cs = ("train_oof", "train") if i < n - 2 else ("val", "val")
        cid = f"ispy2_{i}"
        gt = ball((40, 30, 25), 8 + i)
        img = np.zeros((3,) + gt.shape, np.float16); img[:, 5:75] = 1
        np.savez(tmp / "cache" / cs / f"{cid}.npz", image=img, label=gt[None].astype(np.uint8))
        lab = np.zeros(gt.shape, np.int16)
        lab[gt] = 1                                    # candidate 1 = tumour
        lab[ball((40, 66, 25), 5)] = 2                 # candidate 2 = false blob, other breast
        np.savez(tmp / ("tr_cases" if cs == "train" else "va_cases") / f"{cid}.npz", lab=lab)
        sp.append(dict(cache_id=cid, split=cs, official=cs))
        # B0 keeps both blobs (wrong lesion count), B0_rad keeps the tumour only
        sub.append(dict(split=split, cache_id=cid, K=2, B0_subset="1+2", B0_rad_subset="1",
                        keep_all_subset="1+2", largest_subset="1", perfect_subset="1", rel20_subset=""))
        m = lab == 1
        m5a.append(dict(split=split, cache_id=cid, mask="auto", dice=A.dice(m, gt), **A.answers(m, img[1] > 0, 0)))
    pd.DataFrame(sp).to_csv(tmp / "splits.csv", index=False)
    pd.DataFrame(sub).to_csv(tmp / "subsets.csv", index=False)
    pd.DataFrame(m5a).to_csv(tmp / "s5a" / "measures.csv", index=False)
    (tmp / "s5a" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    return ["--subsets", str(tmp / "subsets.csv"), "--cache_root", str(tmp / "cache"),
            "--splits", str(tmp / "splits.csv"), "--s5a", str(tmp / "s5a"),
            "--train_cases", str(tmp / "tr_cases"), "--val_cases", str(tmp / "va_cases"),
            "--out", str(tmp / "o"), "--workers", "2"]


def test_measure_and_grade(tmp_path, capsys):
    args = _setup(tmp_path)
    K.main(["--step", "measure"] + args)
    out = tmp_path / "o"
    assert json.loads((out / "selection_rule.json").read_text())["E1"].startswith("B0_rad vs B0")
    m = pd.read_csv(out / "measures.csv")
    assert set(m.arm) == {"expert", "B0", "B0_rad", "keep_all", "largest", "perfect", "rel20"}
    assert "max |dvolume| 0.000000" in capsys.readouterr().out          # parity with S5a auto
    r = m[m.arm == "B0_rad"]; e = m[m.arm == "expert"]
    assert np.allclose(r.dice, 1.0) and (r.n_lesions.values == e.n_lesions.values).all()
    assert (m[m.arm == "B0"].n_lesions == 2).all() and (m[m.arm == "rel20"].volume_ml == 0).all()
    K.main(["--step", "grade"] + args)
    t = pd.read_csv(out / "answers_train_oof.csv", index_col=0)
    assert t.loc["B0_rad", "lesions"] == 1.0 and t.loc["B0", "lesions"] == 0.0
    assert t.loc["B0_rad", "mean_4"] > t.loc["B0", "mean_4"]
    c = json.loads((out / "claims.json").read_text())["E1_B0_rad_vs_B0"]
    assert c["holds"] and c["diff"] > 0
    assert (out / "answers_val.csv").exists()


def test_ids_parsing():
    assert K._ids("1+3") == [1, 3] and K._ids(2.0) == [2] and K._ids(np.nan) == [] and K._ids("") == []


def test_test_rows_refused(tmp_path):
    args = _setup(tmp_path, n=4)
    s = pd.read_csv(tmp_path / "subsets.csv"); s.loc[0, "split"] = "test"; s.to_csv(tmp_path / "subsets.csv", index=False)
    with pytest.raises(SystemExit):
        K.main(["--step", "measure"] + args)
