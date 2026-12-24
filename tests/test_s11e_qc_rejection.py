import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11e_qc_rejection as Q  # noqa: E402


def test_rejection_signals():
    c = pd.DataFrame(dict(k=[1, 2, 3], size_vox=[3000, 2000, 1000], rank=[0, 1, 2], seg_prob_max=[0.9, 0.8, 0.6],
                          score=[0.2, 0.9, 0.1], kept=[False, True, False]))
    s = Q.rejection_signals(c)
    assert s["best_rej_score"] == 0.2 and s["best_rej_prob_max"] == 0.9 and s["dropped_largest"] == 1
    assert abs(s["discarded_frac"] - 4 / 6) < 1e-12 and abs(s["kept_frac"] - 2 / 6) < 1e-12
    assert abs(s["score_gap"] - 0.7) < 1e-12


def test_review_and_caught():
    r = np.array([0.1, np.inf, 0.9, 0.5])
    sel = Q.review(r, np.array(list("abcd")), 0.5)
    assert list(sel) == [False, True, True, False]
    assert Q.caught([1, 1, 0, 1], r, np.array(list("abcd")), 0.5) == 1


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    rv, tab, js, pp, folds = [], [], [], [], []
    for i in range(300):
        cid = f"p{i:03d}"
        bad = i % 6 == 0                       # 50 'confident jury mistakes': strong rejected largest blob
        dice = 0.0 if bad else 0.8
        rv.append(dict(cache_id=cid, a_dice=dice, failure=int(dice < 0.5), is_empty=0,
                       **{c: rng.normal() for c in Q.BASE}, risk_baseline=rng.random()))
        pp.append(dict(split="train_oof", cache_id=cid, B0_rad_dice=dice))
        folds.append(dict(cache_id=cid, outer_fold=i % 5))
        for k, (rank, sc, kept) in enumerate([(0, 0.45 if bad else 0.05, False), (1, 0.9, True)], 1):
            tab.append(dict(cache_id=cid, k=k, size_vox=2000 - 500 * rank, rank=rank, seg_prob_max=0.9))
            js.append(dict(split="train_oof", cache_id=cid, k=k, score=sc, kept=kept))
    k3 = tmp_path / "s3k"; k3.mkdir(); n3 = tmp_path / "s3n"; n3.mkdir()
    pd.DataFrame(rv).to_csv(n3 / "train_oof_review.csv", index=False)
    pd.DataFrame(js).to_csv(n3 / "jury_scores.csv", index=False)
    pd.DataFrame(tab).to_csv(k3 / "train_oof_table.csv", index=False)
    pd.DataFrame(pp).to_csv(k3 / "per_patient.csv", index=False)
    pd.DataFrame(folds).to_csv(k3 / "folds.csv", index=False)
    out = tmp_path / "out"
    Q.main(["--s3k", str(k3), "--s3n", str(n3), "--s11a", str(tmp_path / "none"),
            "--s11d", str(tmp_path / "none.csv"), "--out", str(out)])
    v = json.loads((out / "verdict.json").read_text())
    assert v["failures"]["fail01"] == 50 and v["gain_caught_fail01"] >= 20 and v["verdict"] == "PASS"
    cap = pd.read_csv(out / "capture.csv")
    assert set(cap.arm) == {"current", "base_refit", "new", "new_t01", "new_hgb"}
