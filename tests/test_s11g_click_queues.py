import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11g_click_queues as G  # noqa: E402


def test_category_and_choice():
    assert list(G.category([10, 20, 30, 51, np.nan])) == ["T1", "T1", "T2", "T3", "none"]
    assert list(G.rescue_choice([2.0, 5.0, 7.0, np.nan])) == ["cn", "cn", "nni", "nni"]


def test_end_to_end(tmp_path):
    rows, nni, q = [], [], []
    for i in range(50):
        cid = f"p{i:02d}"
        fail = i < 10                                         # 10 automatic failures; click fixes them
        far = i in (0, 1)                                     # 2 need nnInteractive
        rows.append(dict(split="train_oof", cache_id=cid, click="deep", cn_dist_mm=9.0 if far else 0.0,
                         E_dice=1.0, E_ml=10.0, E_diam=30.0, B_dice=0.0 if fail else 0.8, B_ml=1.0 if fail else 9.5,
                         B_diam=8.0 if fail else 29.0, Cn_dice=0.85, Cn_ml=9.8, Cn_diam=30.5))
        if far:
            nni.append(dict(split="train_oof", cache_id=cid, mask="nni_post1", dice=0.7, volume_ml=9.0,
                            diameter_mm=28.0))
        # current queue catches 3 failures; dual_max catches 8 (both: 5 patients)
        cur = int(i in (0, 1, 2) or 40 <= i < 42)
        dual = int(i in (0, 1, 2, 3, 4))
        q.append(dict(cache_id=cid, current=cur, D=dual, dual_max=dual, fuse_cur_D=dual, dual_split=dual))
    pd.DataFrame(rows).to_csv(tmp_path / "s3v.csv", index=False)
    pd.DataFrame(nni).to_csv(tmp_path / "nni.csv", index=False)
    pd.DataFrame(q).to_csv(tmp_path / "queues.csv", index=False)
    out = tmp_path / "out"
    G.main(["--s3v", str(tmp_path / "s3v.csv"), "--s5m", str(tmp_path / "nni.csv"), "--queues",
            str(tmp_path / "queues.csv"), "--out", str(out)])
    s = pd.read_csv(out / "summary.csv").set_index("arm")
    assert s.loc["no click", "fail01"] == 10 and s.loc["current", "fail01"] == 7 and s.loc["dual_max", "fail01"] == 5
    assert s.loc["oracle (108 lowest Dice)", "fail01"] == 5
    v = json.loads((out / "verdict.json").read_text())
    assert v["primary_vs_current"]["fail01_diff"] == -2 and v["verdict"] == "FAIL"     # needs <= -3


def test_missing_nni_stops(tmp_path):
    pd.DataFrame([dict(split="train_oof", cache_id="p0", click="deep", cn_dist_mm=9.0, E_ml=1, E_diam=1,
                       B_dice=0, B_ml=0, B_diam=0, Cn_dice=0, Cn_ml=0, Cn_diam=0)]).to_csv(tmp_path / "s3v.csv",
                                                                                      index=False)
    pd.DataFrame(columns=["split", "cache_id", "mask", "dice", "volume_ml", "diameter_mm"]).to_csv(
        tmp_path / "nni.csv", index=False)
    pd.DataFrame([dict(cache_id="p0", current=1, D=1, dual_max=1, fuse_cur_D=1, dual_split=1)]).to_csv(
        tmp_path / "q.csv", index=False)
    try:
        G.main(["--s3v", str(tmp_path / "s3v.csv"), "--s5m", str(tmp_path / "nni.csv"), "--queues",
                str(tmp_path / "q.csv"), "--out", str(tmp_path / "o")])
        assert False
    except SystemExit as e:
        assert "nnInteractive" in str(e)
