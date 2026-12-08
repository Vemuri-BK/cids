"""Tests for scripts/s5j_baseline_answers.py (synthetic cache + predictions)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5j_baseline_answers as J  # noqa: E402

nib = pytest.importorskip("nibabel")


def ball(c, r, sh=(80, 80, 50)):
    g = np.indices(sh)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def _setup(tmp):
    (tmp / "cache" / "train").mkdir(parents=True); (tmp / "pred").mkdir(); (tmp / "s5a").mkdir()
    rows, sp = [], []
    for i in range(6):
        cid = f"p{i}"
        gt = ball((40, 30, 25), 8 + 2 * i)
        img = np.zeros((3,) + gt.shape, np.float16); img[:, 5:75] = 1
        np.savez(tmp / "cache" / "train" / f"{cid}.npz", image=img, label=gt[None].astype(np.uint8))
        pred = gt.copy() if i % 2 == 0 else gt | ball((40, 65, 25), 5)       # odd: an extra false blob
        nib.save(nib.Nifti1Image(pred.astype(np.uint8), np.eye(4)), str(tmp / "pred" / f"{cid}.nii.gz"))
        auto = gt.copy()
        for name, m in (("expert", gt), ("auto", auto)):
            rows.append(dict(split="val", cache_id=cid, mask=name, dice=J.A.dice(m, gt), **J.A.answers(m, img[1] > 0, 0)))
        sp.append(dict(cache_id=cid, split="val", official="train"))
    pd.DataFrame(rows).to_csv(tmp / "s5a" / "measures.csv", index=False)
    (tmp / "s5a" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    pd.DataFrame(sp).to_csv(tmp / "splits.csv", index=False)


def test_measure_and_grade(tmp_path):
    _setup(tmp_path)
    common = ["--cache_root", str(tmp_path / "cache"), "--splits", str(tmp_path / "splits.csv"),
              "--s5a", str(tmp_path / "s5a"), "--out", str(tmp_path / "o"), "--name", "nn"]
    J.main(["--step", "measure", "--pred_dir", str(tmp_path / "pred")] + common)
    m = pd.read_csv(tmp_path / "o" / "measures_nn.csv")
    assert len(m) == 6 and (m.dice > 0.5).all()
    assert (m.set_index("cache_id").n_lesions.loc[["p1", "p3", "p5"]] == 2).all()   # false blob counted
    J.main(["--step", "grade"] + common)
    t = pd.read_csv(tmp_path / "o" / "answers_nn_vs_ours.csv").set_index("question")
    assert t.loc["lesions", "nn"] == 0.5 and t.loc["lesions", "ours_auto"] == 1.0
    assert t.loc["stage", "ours_auto"] == 1.0


def test_test_split_refused(tmp_path):
    with pytest.raises(SystemExit):
        J.main(["--step", "measure", "--split", "test", "--pred_dir", str(tmp_path), "--out", str(tmp_path / "o")])
