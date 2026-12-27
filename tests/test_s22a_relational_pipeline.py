import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s19a_set_jury as Z  # noqa: E402
import s22a_relational_pipeline as R  # noqa: E402


def _pats(n=40, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        K = int(rng.integers(1, 5))
        f = pd.DataFrame(rng.normal(size=(K, 4)), columns=list("abcd"))
        out.append(dict(cid=f"p{i}", K=K, feats=f, tgt=dict(I=(rng.uniform(size=K) > .6).astype(float), V=np.ones(K), G=1.0)))
    return out


def test_fit_net_equals_s19a_fit_predict(monkeypatch):
    import torch
    torch.set_num_threads(1)
    monkeypatch.setitem(Z.HP, "epochs", 3)
    tr, te = _pats(40, 0), _pats(10, 1)
    ref = Z.fit_predict(tr, te, list("abcd"), True, 7)
    mine = R.predict([R.fit_net(tr, list("abcd"), 7)], te, list("abcd"))
    assert set(ref) == set(mine) and all(np.array_equal(ref[c], mine[c]) for c in ref)


def test_predict_ensemble_mean(monkeypatch):
    monkeypatch.setitem(Z.HP, "epochs", 2); monkeypatch.setitem(Z.HP, "seeds", 2)
    tr, te = _pats(30, 2), _pats(8, 3)
    ref = Z.ensemble(tr, te, list("abcd"), True, 5)
    mine = R.predict([R.fit_net(tr, list("abcd"), 5 + 17 * s) for s in range(2)], te, list("abcd"))
    assert all(np.allclose(ref[c], mine[c], atol=0, rtol=0) for c in ref)
