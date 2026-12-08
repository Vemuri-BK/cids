"""Tests for scripts/s5f_questions.py (synthetic measures)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5f_questions as F  # noqa: E402


def _data(n=600, seed=0):
    """Three patient kinds: 'target' (auto empty; click fixes everything), 'size' (right tumour, diameter 47 vs 55 mm:
    only a caliper fixes stage/size; volume too small; click doesn't help), 'ok'."""
    rng = np.random.default_rng(seed)
    m5a, mres, qc = [], [], []
    for i in range(n):
        cid = f"p{i:04d}"
        kind = ("target" if i % 2 == 0 else "size") if i < n // 5 else "ok"
        if kind == "target":
            e = (30.0, 10.0, "T2", 1.0); a = (0.0, 0.0, "T0", 0.0); c = (30.0, 10.0, "T2", 0.85)
        elif kind == "size":
            e = (55.0, 20.0, "T3", 1.0); a = (47.0, 12.0, "T2", 0.7); c = (47.0, 12.0, "T2", 0.7)
        else:
            d = rng.uniform(22, 40); e = (d, 8.0, "T2", 1.0); a = (d + 1, 8.2, "T2", 0.85); c = a
        for mask, (d, v, t, dice) in (("expert", e), ("auto", a)):
            m5a.append(dict(split="train_oof", cache_id=cid, mask=mask, dice=dice, volume_ml=v, diameter_mm=d, t_stage=t,
                            n_lesions=1 if v else 0, multifocal=False, side=1))
        mres.append(dict(split="train_oof", cache_id=cid, mask="v1_rescue", dice=c[3], volume_ml=c[1], diameter_mm=c[0],
                         t_stage=c[2], n_lesions=1, multifocal=False, side=1))
        qc.append(dict(cache_id=cid, risk_baseline=(0.9 if kind != "ok" else 0.1) + rng.normal(0, 0.01), is_empty=0))
    return pd.DataFrame(m5a), pd.DataFrame(mres), pd.DataFrame(qc)


def test_labels_are_question_aware(tmp_path):
    m5a, mres, qc = _data()
    qc.to_csv(tmp_path / "qc.csv", index=False)
    o = F.add_qc(F.outcomes(m5a, mres), tmp_path / "qc.csv")
    first = o[o.cache_id == "p0000"].set_index("question").label        # 'target' patient
    second = o[o.cache_id == "p0001"].set_index("question").label       # 'size' patient
    assert first["mask"] == "click" and first["stage"] == "click" and first["volume"] == "click"
    assert second["stage"] == "caliper" and second["size"] == "caliper"
    assert second["volume"] == "none" and second["mask"] == "none"      # nothing fixes these: don't waste time
    assert (o[o.cache_id == "p0500"].label == "none").all()


def test_grading_and_router(tmp_path):
    m5a, mres, qc = _data()
    qc.to_csv(tmp_path / "qc.csv", index=False)
    o = F.add_qc(F.outcomes(m5a, mres), tmp_path / "qc.csv")
    o.insert(0, "split", "train_oof")
    folds = {c: i % 5 for i, c in enumerate(sorted(o.cache_id.unique()))}
    (pol_b,) = F.router_B(o, folds)
    # a perfect agent: P(help) and type from the true label
    dec = o[["cache_id", "question"]].copy()
    dec["split"] = "train_oof"
    dec["p_click"] = (o.label == "click").astype(float) * 0.9
    dec["p_caliper"] = (o.label == "caliper").astype(float) * 0.9
    dec["p_final"] = 1 - dec.p_click - dec.p_caliper
    pols = dict(qc_rule=F.qc_rule(o), router_B=pol_b, lora=F.agent_policy(o, dec))
    tab, claims = F.grade(o, pols, dict(n=300, seed=0))
    mean = tab[tab.question == "MEAN"].iloc[0]
    assert mean["lora"] >= mean["qc_rule"] and mean["router_B"] > mean["auto"]
    assert "C10" in claims
