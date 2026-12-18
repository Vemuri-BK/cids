import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s7b_segmenter_adapt as B  # noqa: E402


def test_adapt_ids_match_s7a_draws():
    pool = [f"ispy2_{i:03d}" for i in range(30)]
    for d in range(3):
        order = np.random.default_rng(100 + d).permutation(len(pool))      # = s7a._job
        assert B.adapt_ids(pool, 20, d) == [pool[i] for i in order[:20]]
        assert B.adapt_ids(pool, 5, d) == B.adapt_ids(pool, 20, d)[:5]     # nested
    assert len(B.adapt_ids(pool[:7], 40, 0)) == 7                            # capped at the pool


class _Fake:
    def __init__(self):
        self.epoch = 0
    def set_epoch(self, e):
        self.epoch = e
    def __getitem__(self, i):
        return (i, self.epoch)


def test_draws_fresh_patches():
    d = B.Draws(_Fake(), [2, 2, 2])
    assert [d[j] for j in range(3)] == [(2, 0), (2, 1), (2, 2)]             # same patient, new epoch each step


def test_matched_split(tmp_path):
    rows = []
    for h, n in (("DUKE", 60), ("ISPY1", 30), ("ISPY2", 100), ("NACT", 20)):
        for i in range(n):
            rows.append(dict(cache_id=f"{h.lower()}_{i:03d}", collection=h, official="train",
                             split="test" if i < 5 else "train", lohodev_ISPY2="excluded" if i < 5 else (
                                 "heldout" if h == "ISPY2" else ("val" if i % 10 == 0 else "train"))))
    sp = pd.DataFrame(rows); f = tmp_path / "sp.csv"; sp.to_csv(f, index=False)
    s7a = tmp_path / "s7a"; s7a.mkdir()
    isp = [r["cache_id"] for r in rows if r["collection"] == "ISPY2" and r["split"] != "test"]
    pd.DataFrame(dict(hospital="ISPY2", cache_id=isp, part=["pool" if i % 2 else "evaluation" for i in range(len(isp))])
                 ).to_csv(s7a / "split.csv", index=False)
    class A: pass
    a = A(); a.splits = str(f); a.s7a = str(s7a); a.matched_splits = str(tmp_path / "m.csv")
    B.step_matched_split(a, tmp_path)
    m = pd.read_csv(tmp_path / "m.csv")
    ev = set(pd.read_csv(s7a / "split.csv").query("part == 'evaluation'").cache_id)
    assert (m.matched_ISPY2 == "train").sum() == (sp.lohodev_ISPY2 == "train").sum()
    assert (m.matched_ISPY2 == "val").sum() == (sp.lohodev_ISPY2 == "val").sum()
    assert set(m[m.matched_ISPY2 == "heldout"].cache_id) == ev
    assert not m[m.matched_ISPY2.isin(["train", "val"])].cache_id.isin(ev).any()
    assert (m[m.split == "test"].matched_ISPY2 == "excluded").all()
    assert (m[m.matched_ISPY2 == "train"].collection == "ISPY2").any()      # includes ISPY2 pool patients
