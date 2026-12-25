import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s18a_qc_transfer as Q  # noqa: E402
from s11e_qc_rejection import BASE, NEW  # noqa: E402


def _cand(cid, n, kept, rng):
    return pd.DataFrame(dict(cache_id=cid, k=range(n), rank=range(n), size_vox=rng.integers(100, 5000, n),
                             seg_prob_mean=rng.uniform(.5, .9, n), seg_prob_max=rng.uniform(.6, 1, n),
                             score=rng.uniform(0, 1, n), threshold=0.4, kept=kept))


def test_base_signals_match_s3n_definitions():
    c = pd.DataFrame(dict(size_vox=[1000, 3000], seg_prob_mean=[0.8, 0.6], seg_prob_max=[0.9, 0.7],
                          score=[0.7, 0.2], threshold=0.4, kept=[True, False]))
    s, e = Q.base_signals(c)
    assert e == 0 and s["n_kept"] == 1 and s["n_cand"] == 2
    assert np.isclose(s["kept_prob_mean"], 0.8) and np.isclose(s["margin_kept_min"], 0.3)
    assert np.isclose(s["margin_drop_max"], -0.2) and np.isclose(s["log_kept_ml"], np.log(1.0))
    s, e = Q.base_signals(c.assign(kept=False))
    assert e == 1


def _world(n=200, seed=0):
    rng = np.random.default_rng(seed)
    cands, pp, folds = [], [], {}
    for i in range(n):
        cid = f"p{i:03d}"
        m = int(rng.integers(0, 4))
        if m:
            kept = np.zeros(m, bool); kept[rng.integers(m)] = True
            cands.append(_cand(cid, m, kept, rng))
        bad = rng.uniform() < 0.15
        pp.append(dict(cache_id=cid, raw_dice=rng.uniform(0, 1), dice=rng.uniform(0, .09) if bad else rng.uniform(.5, .95)))
        folds[cid] = i % 5
    return pd.concat(cands, ignore_index=True), pd.DataFrame(pp), folds


def test_signals_and_arms_and_verdict():
    cand, pp, folds = _world()
    df = Q.signals_table(cand, pp, folds)
    assert len(df) == 200 and set(BASE + NEW) <= set(df.columns)
    assert (df.is_empty == (df.n_kept == 0).astype(int)).all()
    r = Q.cross_risk(df, df, BASE + NEW, "fail01")
    assert np.isinf(r[df.is_empty == 1]).all() and np.isfinite(r[df.is_empty == 0]).all()
    cap = []
    for name in ("current_T", "D_T", "D_R"):
        for b in Q.BUDGETS:
            cap.append(dict(arm=name, budget=b, **Q.capture(df, r, b)))
    v = Q.verdict(pd.DataFrame(cap), (0.0, 3.0))
    assert v["Q1_holds"] and not v["Q2_holds"]          # identical risks: Q1 trivially holds, CI lower 0 fails Q2
    lo, hi = Q.boot(df, r, r, "fail01", 0.10, 50, 0)
    assert lo == hi == 0


def test_cross_fit_never_uses_same_fold():
    cand, pp, folds = _world(100, 1)
    df = Q.signals_table(cand, pp, folds)
    src = df.copy()
    src.loc[src.outer_fold == 0, "fail01"] = 1 - src.loc[src.outer_fold == 0, "fail01"]   # poison fold 0 in source
    a = Q.cross_risk(src, df, BASE, "fail01")
    b = Q.cross_risk(df, df, BASE, "fail01")
    f0 = (df.outer_fold == 0).to_numpy()
    assert np.allclose(a[f0], b[f0])                    # fold 0 scores ignore fold 0 of the source
