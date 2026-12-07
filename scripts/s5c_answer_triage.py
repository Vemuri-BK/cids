"""S5c: answer-aware triage -- send to the radiologist the cases whose ANSWER is fragile, not only the cases whose
MASK looks wrong. CPU only; reads S5a measures.csv and the S3n QC risk. Development data only. Test refused.

Why (S5a finding): most automatic T-stage errors are T2<->T3 swaps on the right tumour with the wrong extent
(diameter near the 50 mm cut-off). A click (nearest blob) cannot change extent, so the human action for these cases
is a caliper check: the radiologist measures the longest diameter (~30 s). Simulation assumption, stated in the
paper: a reviewed case gets the expert-mask answer (T-stage of the expert diameter).

Triage scores (from automatic outputs only -- never from the expert mask)
    qc          S3n QC risk of the automatic mask (empty masks first)                       [Version 1]
    fragile     closeness of the automatic diameter to a T cut-off: -min_c |log(d / c)|, c in {20, 50} mm
                (empty masks first); log scale because diameter errors grow with size
    combined    mean of the two percentile ranks
    random      control (2,000 draws)

Frozen claims (claims_rule.json written before any analysis; train OOF 1,080 decides, val reported)
    C3  at b = 10%: fragile > qc in T-stage accuracy (paired patient bootstrap 95% CI lower bound > 0)
    C4  at b = 10%: combined >= max(qc, fragile) - 0.005 in T-stage accuracy (reported as point estimate + CI)
Reported: T-stage accuracy for every policy at b in {0, 5, 10, 20, 30, 50, 100%}; which errors each policy fixes
(T2<->T3, T0, other).

Usage
    python -u scripts/s5c_answer_triage.py --out ~/CIDS/outputs/s5c_answer_triage
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5a_answers as A  # noqa: E402

CUTS = A.T_CUTS
RULE = dict(C3="at b=10%: fragile-answer triage > QC triage in T-stage accuracy (paired bootstrap CI lower bound > 0)",
            C4="at b=10%: combined >= max(qc, fragile) - 0.005 (reported)",
            action="caliper check: reviewed case gets the expert-mask T-stage (simulation assumption)",
            fragile="-min over cut-offs {20, 50} mm of |log(d_auto / cut)|; empty automatic masks first",
            data="train OOF decides; val reported", bootstrap=dict(n=5000, seed=0), random_draws=2000)


def fragility(diam_auto, empty):
    """Higher = answer closer to a T-stage cut-off (more fragile). Empty masks = +inf (always wrong)."""
    d = np.asarray(diam_auto, float)
    f = -np.min(np.abs(np.log(np.maximum(d, 1e-3)[:, None] / np.asarray(CUTS)[None, :])), axis=1)
    return np.where(np.asarray(empty, bool), np.inf, f)


def tables(m, qc_csv):
    """Per patient: auto T-stage correct?, expert stage, auto stage, qc risk, fragility."""
    e = m[m["mask"] == "expert"].set_index("cache_id")
    a = m[m["mask"] == "auto"].set_index("cache_id").reindex(e.index)
    r = pd.read_csv(Path(qc_csv).expanduser()).set_index("cache_id").reindex(e.index)
    qc = r.risk_baseline.astype(float).to_numpy().copy()
    empty = (a.volume_ml.to_numpy() <= 0) | (r.is_empty.fillna(0).to_numpy() == 1)
    qc[empty] = np.inf
    t = pd.DataFrame(dict(t_expert=e.t_stage, t_auto=a.t_stage, auto_ok=(a.t_stage == e.t_stage),
                          qc=qc, fragile=fragility(a.diameter_mm, empty), empty=empty), index=e.index)
    def pr(x):                                  # percentile rank, +inf -> top
        s = pd.Series(x, index=t.index).replace(np.inf, np.nan)
        p = s.rank(pct=True).fillna(2.0)
        return p.to_numpy()
    t["combined"] = (pr(t.qc) + pr(t.fragile)) / 2
    return t


def reviewed(t, score, n):
    order = pd.Series(t[score].to_numpy(), index=t.index).sort_values(ascending=False, kind="mergesort").index
    rev = pd.Series(False, index=t.index); rev[order[:n]] = True
    return rev


def acc_vector(t, rev):
    """Per-patient correctness after review (reviewed -> correct by the caliper assumption)."""
    return (t.auto_ok | rev).astype(float).to_numpy()


def error_kind(t):
    k = np.where(t.auto_ok, "correct",
                 np.where(t.t_auto == "T0", "T0 (no tumour found)",
                          np.where(t.t_expert.isin(["T2", "T3"]) & t.t_auto.isin(["T2", "T3"]), "T2<->T3", "other")))
    return pd.Series(k, index=t.index)


def analyse(t, split, B, draws):
    rng = np.random.default_rng(B["seed"])
    n_all = len(t)
    curves, fixes = [], []
    kind = error_kind(t)
    for b in A.BUDGETS:
        n = int(np.ceil(b * n_all))
        for pol in ("qc", "fragile", "combined"):
            rev = reviewed(t, pol, n)
            curves.append(dict(split=split, policy=pol, budget=b, n_reviewed=n, t_stage_acc=acc_vector(t, rev).mean()))
            if b == 0.10:
                fx = kind[rev & ~t.auto_ok].value_counts().to_dict()
                fixes.append(dict(split=split, policy=pol, fixed_total=int((rev & ~t.auto_ok).sum()), **fx))
        accs = [acc_vector(t, pd.Series(np.isin(t.index, rng.choice(t.index, n, replace=False)), index=t.index)).mean()
                for _ in range(draws if 0 < b < 1 else 1)]
        curves.append(dict(split=split, policy="random", budget=b, n_reviewed=n, t_stage_acc=float(np.mean(accs))))
    n10 = int(np.ceil(0.10 * n_all))
    v = {p: acc_vector(t, reviewed(t, p, n10)) for p in ("qc", "fragile", "combined")}
    idx = rng.integers(0, n_all, (B["n"], n_all))
    def ci(d):
        bs = d[idx].mean(1)
        return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    d3 = v["fragile"] - v["qc"]
    best = np.maximum(v["qc"].mean(), v["fragile"].mean())
    claims = dict(C3=dict(diff=float(d3.mean()), ci95=ci(d3)),
                  C4=dict(combined=float(v["combined"].mean()), best_single=float(best),
                          diff_vs_qc_ci95=ci(v["combined"] - v["qc"]), diff_vs_fragile_ci95=ci(v["combined"] - v["fragile"])))
    claims["C3"]["holds"] = claims["C3"]["ci95"][0] > 0
    claims["C4"]["holds"] = claims["C4"]["combined"] >= best - 0.005
    return curves, fixes, claims, kind.value_counts().to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "claims_rule.json").exists():
        (out / "claims_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before analysis
    m = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    allc, allf, allcl = [], [], {}
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        ms = m[m.split == split]
        if not len(ms):
            continue
        t = tables(ms, qc)
        c, f, cl, kinds = analyse(t, split, RULE["bootstrap"], RULE["random_draws"])
        allc += c; allf += f; allcl[split] = dict(claims=cl, error_kinds_automatic=kinds)
        t.to_csv(out / f"triage_{split}.csv")
    cur = pd.DataFrame(allc)
    cur.to_csv(out / "curves.csv", index=False)
    pd.DataFrame(allf).to_csv(out / "fixed_at_10pct.csv", index=False)
    (out / "claims.json").write_text(json.dumps(allcl, indent=1, default=bool))
    pd.set_option("display.width", 200)
    piv = cur.pivot_table(index=["split", "budget"], columns="policy", values="t_stage_acc").round(3)
    print("T-stage accuracy by review budget and triage policy (reviewed = caliper-checked):\n" + piv.to_string())
    print("\nerrors fixed at 10% by each policy:\n" + pd.DataFrame(allf).fillna(0).to_string(index=False))
    print("\nclaims:", json.dumps(allcl, indent=1, default=bool))


if __name__ == "__main__":
    main()
