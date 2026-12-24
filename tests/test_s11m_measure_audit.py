import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11m_measure_audit as M  # noqa: E402


def test_category():
    assert list(M.category([10, 20, 30, 50, 51, np.nan])) == ["T1", "T1", "T2", "T2", "T3", "T0"]


def _data(tmp_path):
    s3v, s5a, nni, q = [], [], [], []
    for i in range(40):
        cid = f"p{i:02d}"
        fail = i < 6                                   # automatic misses, click fixes
        multi = 10 <= i < 14                           # expert multifocal: whole 55 mm, largest 30 mm
        far = i in (0, 1)
        e_whole = 55.0 if multi else 30.0
        a_whole = 8.0 if fail else (54.0 if multi else 29.0)
        a_large = 8.0 if fail else 29.0
        s3v.append(dict(split="train_oof", cache_id=cid, click="deep", cn_dist_mm=9.0 if far else 0.0,
                        E_ml=10.0, E_diam=e_whole, B_dice=0.0 if fail else 0.8, B_ml=1.0 if fail else 9.5,
                        B_diam=a_whole, Cn_dice=0.85, Cn_ml=9.8, Cn_diam=30.5))
        s5a.append(dict(split="train_oof", cache_id=cid, mask="auto", volume_ml=1.0 if fail else 9.5,
                        diameter_mm=a_large, n_lesions=2 if multi else 1, t_stage=M.category([a_large])[0]))
        s5a.append(dict(split="train_oof", cache_id=cid, mask="expert", volume_ml=10.0, diameter_mm=30.0,
                        n_lesions=2 if multi else 1, t_stage="T2"))
        if far:
            nni.append(dict(split="train_oof", cache_id=cid, mask="nni_post1", dice=0.7, volume_ml=9.0,
                            diameter_mm=28.0))
        sel = int(i < 4)
        q.append(dict(cache_id=cid, current=sel, D=sel, dual_max=sel, fuse_cur_D=sel, dual_split=sel))
    for name, rows in (("s3v", s3v), ("s5a", s5a), ("nni", nni), ("q", q)):
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.csv", index=False)
    return ["--s3v", str(tmp_path / "s3v.csv"), "--s5a", str(tmp_path / "s5a.csv"), "--s5m",
            str(tmp_path / "nni.csv"), "--queues", str(tmp_path / "q.csv"), "--out", str(tmp_path / "o")]


def test_end_to_end(tmp_path):
    M.main(_data(tmp_path))
    o = tmp_path / "o"
    par = json.loads((o / "parity.json").read_text())
    assert par["automatic"]["n_differ_gt_0_01ml"] == 0 and par["s5a_stage_reproduced"] == 40
    d = pd.read_csv(o / "definitions.csv").set_index("definition")
    assert d.loc["largest (S5a / E1b / reports)", "category_correct"] == 34 / 40       # 6 misses wrong
    assert d.loc["whole (S3v / S11G)", "category_correct"] == 34 / 40                  # multifocal agree in both
    assert d.loc["mixed: automatic largest, expert whole", "category_correct"] == 30 / 40
    s = pd.read_csv(o / "s11g_largest_summary.csv").set_index("arm")
    assert s.loc["none", "fail01"] == 6 and s.loc["current", "fail01"] == 2
    assert s.loc["current", "cat_ok"] == 38 / 40 and s.loc["measurement oracle", "cat_ok"] == 38 / 40
    assert s.loc["everyone clicked", "cat_ok"] == 1.0
    a = json.loads((o / "audit.json").read_text())
    assert a["patients_click_can_fix_category"] == 6
