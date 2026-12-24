import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11c_recovery as R  # noqa: E402


def test_best_rejected():
    sc = pd.DataFrame(dict(k=[1, 2, 3, -1], score=[0.9, 0.3, 0.5, 0.0]))
    assert R.best_rejected(sc, {1}) == (3, 0.5)
    k, s = R.best_rejected(sc[sc.k == 1], {1})
    assert k is None and np.isnan(s)


def _pp():
    # p0: jury dropped the tumour (base Dice 0); recovering the rejected blob (score 0.3) rescues it
    # p1: fine; recovering its rejected false blob (score 0.2) lowers Dice a little
    # p2: fine; rejected blob score 0.05 (never recovered)
    return pd.DataFrame(dict(
        best_rej_score=[0.3, 0.2, 0.05],
        base_dice=[0.0, 0.9, 0.8], base_jaccard=[0.0, 0.82, 0.67], base_hd95=[np.nan, 3.0, 4.0],
        base_nsd=[0.0, 0.9, 0.8], base_empty=[0, 0, 0],
        rec_dice=[0.7, 0.85, 0.7], rec_jaccard=[0.54, 0.74, 0.54], rec_hd95=[5.0, 20.0, 30.0],
        rec_nsd=[0.7, 0.85, 0.7], rec_empty=[0, 0, 0],
        added_ml=[3.0, 1.5, 2.0], added_on_tumour=[1, 0, 0]), index=["p0", "p1", "p2"])


def test_apply_thresholds():
    pp = _pp()
    d = R.apply(pp, None)
    assert list(d.dice) == [0.0, 0.9, 0.8] and d.recovered.sum() == 0
    d = R.apply(pp, 0.25)
    assert list(d.dice) == [0.7, 0.9, 0.8] and d.recovered_true.sum() == 1 and d.added_false_ml.sum() == 0
    d = R.apply(pp, 0.15)
    assert list(d.dice) == [0.7, 0.85, 0.8] and abs(d.added_false_ml.sum() - 1.5) < 1e-12
    s = R.summary(d)
    assert s["fail01"] == 0 and s["recovered"] == 2 and s["recovered_true"] == 1


def test_choose_tau_objective():
    pp = _pp()
    # every tau rescues p0; 0.25 / 0.30 also spare p1 (higher mean) -> tie -> the more conservative 0.30
    assert R.choose_tau(pp) == 0.30
    bad = pp.copy(); bad.loc["p0", "rec_dice"] = 0.05     # recovery never rescues -> no tau improves failures
    assert R.choose_tau(bad) is None


def test_boot():
    m, lo, hi = R.boot([1, 1, 1], [0, 0, 0], 200, 0)
    assert m == 1 and lo == 1 and hi == 1
