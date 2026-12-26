import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s15e_blob_prompt as B  # noqa: E402


def test_options_and_choice():
    c = pd.DataFrame(dict(k=[0, 1, 2], inter_vox=[0, 900, 0], size_vox=[500, 1000, 200], score=[0.8, 0.3, 0.1],
                          kept=[True, False, False]))
    o = B.options(c, 1000.0)
    assert o["A"] == 0 and o["B"] == pytest.approx(0.9) and o["C"] == 0
    assert B.choose(o, 0.5) == "B"
    assert B.choose({"A": 0.2, "B": 0.1}, 0.5) == B.NONE
    rng = np.random.default_rng(0)
    picks = [B.choose(o, 0.5, 1.0, rng) for _ in range(50)]
    assert "B" not in picks and set(picks) <= {"A", "C", B.NONE}


def test_final_and_verdict():
    pp = pd.DataFrame(dict(before=[0.0, 0.8, 0.05], after=[0.9, 0.8, 0.0]), index=["a", "b", "c"])
    sel = np.array([True, False, True])
    opt = [{"A": 0.0, "B": 0.85}, {"A": 0.8}, {"A": 0.05, "B": 0.0}]
    picks = [B.choose(o, 0.5) if s else None for o, s in zip(opt, sel)]
    d, ck = B.final_dice(pp, sel, picks, opt)
    assert list(np.round(d, 2)) == [0.85, 0.8, 0.0] and list(ck) == [False, False, True]
    blob = B.summarise("b", pp, sel, d, ck)
    d2, ck2 = B.final_dice(pp, sel, [B.NONE, None, B.NONE], opt)
    click = B.summarise("c", pp, sel, d2, ck2)
    v = B.verdict(blob, click)
    assert blob["resolved_by_choice"] == 0.5 and v["B2_holds"] and not v["B1_holds"]   # mean Dice -0.017 < -0.010


def test_main_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    rows, js, pp = [], [], []
    ids = [f"p{i:03d}" for i in range(40)]
    for i, c in enumerate(ids):
        G = 1000.0
        for k in range(3):
            inter = 800 if k == i % 3 else 0
            rows.append(dict(cache_id=c, k=k, inter_vox=inter, size_vox=1000, gt_vox=G))
            js.append(dict(split="train_oof", cache_id=c, k=k, score=rng.uniform(), kept=(k == 0)))
        pp.append(dict(cache_id=c, before=2 * (800 if i % 3 == 0 else 0) / 2000, after=0.7))
    pd.DataFrame(rows).to_csv(tmp_path / "t.csv", index=False)
    pd.DataFrame(js).to_csv(tmp_path / "s.csv", index=False)
    pd.DataFrame(pp).set_index("cache_id").to_csv(tmp_path / "p.csv")
    q = pd.DataFrame({k: [1 if j < 4 else 0 for j in range(40)] for k in ("D", "current", "dual_max")}, index=ids)
    q.to_csv(tmp_path / "q.csv")
    pd.DataFrame({k: rng.uniform(size=40) for k in ("D", "current", "dual_max")}, index=ids).to_csv(tmp_path / "r.csv")
    B.main(["--table", str(tmp_path / "t.csv"), "--scores", str(tmp_path / "s.csv"), "--click", str(tmp_path / "p.csv"),
            "--queues", str(tmp_path / "q.csv"), "--risks", str(tmp_path / "r.csv"), "--repeats", "3",
            "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "verdict.json").read_text())
    assert "PASS" in v and (tmp_path / "o" / "decision_rule.json").exists()
