import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11e2_dual_qc as D  # noqa: E402


def test_pct_rank_and_split():
    r = np.array([0.1, np.inf, 0.5, 0.3])
    p = D.pct_rank(r)
    assert p[1] == 2.0 and p[2] > p[3] > p[0]
    cid = np.array(list("abcd"))
    m = D.split_queue(np.array([4, 3, 2, 1.]), np.array([4, 1, 2, 3.]), cid, 3, 1)
    assert list(m) == [True, False, True, True]          # a from r1; then r2 order a(dup), d, c


def test_boot_caught():
    d, lo, hi = D.boot_caught([1, 1, 0, 1], [1, 0, 0, 0], [1, 1, 0, 1], 200, 0)
    assert d == 2 and lo >= 0


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    rv, tab, js, folds, s8a = [], [], [], [], []
    for i in range(400):
        cid = f"p{i:03d}"
        kind = "pers" if i % 20 == 0 else ("jury" if i % 20 == 1 else ("poor" if i % 20 == 2 else "ok"))
        raw = 0.05 if kind == "pers" else 0.7
        jury = {"pers": 0.0, "jury": 0.0, "poor": 0.3, "ok": 0.85}[kind]
        base = {c: rng.normal() for c in D.BASE}
        if kind == "pers":
            base["kept_prob_max"] = -3.0                   # persistent failures look weak to the current QC signals
        rv.append(dict(cache_id=cid, a_dice=jury, failure=int(jury < 0.5), is_empty=0, risk_baseline=rng.random(),
                       **base))
        folds.append(dict(cache_id=cid, outer_fold=(i // 20) % 5))
        for arm, d in (("raw", raw), ("largest", raw), ("jury", jury)):
            s8a.append(dict(backbone="segresnet", split="train_oof", cache_id=cid, arm=arm, dice=d))
        for k, (rank, sc, kept) in enumerate([(0, 0.6 if kind == "jury" else 0.05, False), (1, 0.9, True)], 1):
            tab.append(dict(cache_id=cid, k=k, size_vox=2000 - 500 * rank, rank=rank, seg_prob_max=0.9))
            js.append(dict(split="train_oof", cache_id=cid, k=k, score=sc, kept=kept))
    k3 = tmp_path / "s3k"; k3.mkdir(); n3 = tmp_path / "s3n"; n3.mkdir()
    pd.DataFrame(rv).to_csv(n3 / "train_oof_review.csv", index=False)
    pd.DataFrame(js).to_csv(n3 / "jury_scores.csv", index=False)
    pd.DataFrame(tab).to_csv(k3 / "train_oof_table.csv", index=False)
    pd.DataFrame(folds).to_csv(k3 / "folds.csv", index=False)
    pd.DataFrame(s8a).to_csv(tmp_path / "s8a.csv", index=False)
    out = tmp_path / "out"
    D.main(["--s3k", str(k3), "--s3n", str(n3), "--s8a", str(tmp_path / "s8a.csv"), "--splits", "",
            "--out", str(out)])
    v = json.loads((out / "verdict.json").read_text())
    assert v["groups"] == dict(fail01=40, fail05=60, persistent=20, jury_created=20)
    assert v["queue_unique_ok"] and v["primary_vs_current"]["fail01_diff"] >= 20   # (fixed 65-poor-mask bar cannot hold in this small set)
    q = pd.read_csv(out / "queues.csv", index_col=0)
    assert (q.sum() == 40).all()
    c = pd.read_csv(out / "comparisons.csv")
    assert "D - B" in set(c.comparison) and "dual_max - D" in set(c.comparison)
