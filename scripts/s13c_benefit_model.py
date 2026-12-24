"""S13C + S13D (EXPLORATORY): choose who gets the one click by the predicted BENEFIT of the click, not by failure risk.

1,080 SegResNet out-of-fold patients; official test never read. Same 13 pre-click signals and the same S3k outer folds
as the rejection-aware QC (Model D of S11E.2: 7 current-QC signals + 6 rejected-blob signals, logistic regression on
Dice < 0.1). Targets come from S13A (gain = Dice after one click with the 5 mm rule - Dice before); the 6 patients
with an unknown click outcome are left out of training and count as no gain in the evaluation (as S13B).
Arms (every model cross-fitted on the S3k outer folds; empty automatic masks always first, as every QC):
    D             rejection-aware QC, risk of Dice < 0.1 (S11E.2 risks.csv; reference)
    benefit_lr    S13C.1 PRIMARY: same LR and signals as D, target = click helps (gain > 0.05)
    gain_hgb      S13C.2: gradient-boosting regression of the gain (depth 2, 200 trees, lr 0.05, min leaf 20)
    rescue_lr     S13C.3: same LR, target = click rescues a complete failure (before < 0.1, after >= 0.1)
    mech_benefit  S13D failure-specific expected benefit U = sum_k P(k | x) * G_k, k in {persistent, jury-created,
                  other}: P from a multinomial LR on the 13 signals, G_k = mean click gain of group k in the training
                  folds (pooled group means: 24 and 36 failures are too few for per-group models)
    mech_benefit_x  S13D variant: as mech_benefit but G_other(x) = benefit_lr-style P(gain > 0.05 | other, x) x mean
                  gain of beneficial 'other' patients (the 1,020 'other' patients hold 54 beneficial clicks)
    dual_max, current (references); oracle max gain (S13B; upper bound)
Evaluation at 5 / 10 / 15 / 20% (main 10% = 108): final mean Dice, Dice < 0.1, Dice < 0.5, harmful clicks, beneficial
patients in the queue, share of the oracle's total gain captured. Paired patient bootstrap (5000, seed 0) vs D at
10%, Holm over the 5 new arms per endpoint.
Pre-registered (decision_rule.json before any fit):
    C1 (primary) benefit_lr vs D at 10%: mean Dice >= D + 0.005 with CI lower > 0, OR Dice < 0.1 <= D - 3 with CI
       upper < 0
    C2 (S13D) mech_benefit vs D: the same rule
Outputs (<out>): decision_rule.json, scores.csv, budgets.csv, comparisons.csv, verdict.json
Usage (server, cids env, after s13ab)
    python -u scripts/s13c_benefit_model.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

BUDGETS = [0.05, 0.10, 0.15, 0.20]
B, SEED, EPS = 5000, 0, 0.05
NEW_ARMS = ["benefit_lr", "gain_hgb", "rescue_lr", "mech_benefit", "mech_benefit_x"]
RULE = dict(C1="benefit_lr vs D at 10%: Dice >= D + 0.005 with CI lower > 0, OR Dice<0.1 <= D - 3 with CI upper < 0",
            C2="mech_benefit vs D: same rule", features="13 signals of D (7 BASE + 6 NEW)", folds="S3k outer folds",
            unknown="6 unknown click outcomes: not used for training, no gain in evaluation",
            label="EXPLORATORY", note="pre-registered 24 Dec 2026 before any S13C fit")


def _lr(C=1.0, multi=False):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def cross_fit(df, cols, fit_predict):
    """Out-of-fold scores on the non-empty patients; empty masks get +inf (always reviewed first)."""
    s = pd.Series(np.nan, index=df.index)
    ne = (df.is_empty == 0)
    for f in sorted(df.outer_fold.unique()):
        te, tr = ne & (df.outer_fold == f), ne & (df.outer_fold != f) & df.gain.notna()
        if te.any():
            s[te] = fit_predict(df[tr], df[te], cols)
    s[~ne] = np.inf
    return s.to_numpy(float)


def fp_binary(target):
    def f(tr, te, cols):
        y = tr[target].to_numpy(int)
        if len(np.unique(y)) < 2:
            return np.zeros(len(te))
        return _lr().fit(tr[cols].to_numpy(float), y).predict_proba(te[cols].to_numpy(float))[:, 1]
    return f


def fp_hgb(tr, te, cols):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_depth=2, max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                      random_state=0)
    return m.fit(tr[cols].to_numpy(float), tr.gain.to_numpy(float)).predict(te[cols].to_numpy(float))


GROUPS = ["persistent", "jury-created", "other"]


def fp_mech(with_x):
    def f(tr, te, cols):
        y = tr.mechanism.map({g: i for i, g in enumerate(GROUPS)}).to_numpy(int)
        m = _lr().fit(tr[cols].to_numpy(float), y)
        P = np.zeros((len(te), 3))
        P[:, m.classes_] = m.predict_proba(te[cols].to_numpy(float))
        G = np.array([tr.gain[tr.mechanism == g].mean() if (tr.mechanism == g).any() else 0.0 for g in GROUPS])
        u = P[:, 0] * G[0] + P[:, 1] * G[1]
        if not with_x:
            return u + P[:, 2] * G[2]
        o = tr[tr.mechanism == "other"]
        yb = (o.gain > EPS).to_numpy(int)
        if len(np.unique(yb)) < 2:
            return u + P[:, 2] * G[2]
        pb = _lr().fit(o[cols].to_numpy(float), yb).predict_proba(te[cols].to_numpy(float))[:, 1]
        return u + P[:, 2] * pb * float(o.gain[o.gain > EPS].mean())
    return f


def review(score, cid, frac):
    n = int(round(frac * len(score)))
    order = np.lexsort((np.asarray(cid), -np.asarray(score, float)))
    sel = np.zeros(len(score), bool); sel[order[:n]] = True
    return sel


def outcome(df, sel):
    g = df.gain.fillna(0.0).to_numpy()
    d = df.before.to_numpy() + np.where(sel, g, 0.0)
    return d


def boot(x, y, stat):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(SEED).integers(0, len(d), (B, len(d)))
    bs = d[idx].sum(1) if stat == "sum" else d[idx].mean(1)
    pt = d.sum() if stat == "sum" else d.mean()
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(min(max(p, 1 / B), 1.0))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def scores_for(df, cols):
    df = df.copy()
    df["helps"] = (df.gain > EPS).astype(int)
    df["rescue"] = ((df.before < 0.1) & (df.after >= 0.1)).astype(int)
    return {"benefit_lr": cross_fit(df, cols, fp_binary("helps")),
            "gain_hgb": cross_fit(df, cols, fp_hgb),
            "rescue_lr": cross_fit(df, cols, fp_binary("rescue")),
            "mech_benefit": cross_fit(df, cols, fp_mech(False)),
            "mech_benefit_x": cross_fit(df, cols, fp_mech(True))}


def evaluate(df, sc, out):
    cid = df.index.to_numpy()
    g = df.gain.fillna(0.0).to_numpy()
    oracle_sum = {b: float(np.sort(g)[::-1][:int(round(b * len(g)))].clip(min=0).sum()) for b in BUDGETS}
    rows, d10 = [], {}
    arms = ["current", "D", "dual_max"] + NEW_ARMS + ["oracle max gain"]
    for arm in arms:
        s = g if arm == "oracle max gain" else sc[arm]
        for b in BUDGETS:
            sel = review(s, cid, b)
            d = outcome(df, sel)
            if b == 0.10:
                d10[arm] = d
            rows.append(dict(arm=arm, budget=b, mean_dice=float(d.mean()), fail01=int((d < 0.1).sum()),
                             fail05=int((d < 0.5).sum()), harmful=int((sel & (df.outcome == "harmful")).sum()),
                             beneficial_in_queue=int((sel & (df.outcome == "beneficial")).sum()),
                             gain_captured=float(g[sel].sum() / max(oracle_sum[b], 1e-9))))
    bt = pd.DataFrame(rows)
    comp = []
    for arm in NEW_ARMS + ["dual_max"]:
        m = boot(d10[arm], d10["D"], "mean")
        f = boot((d10[arm] < 0.1).astype(int), (d10["D"] < 0.1).astype(int), "sum")
        comp.append(dict(comparison=f"{arm} - D (10%)", dice_diff=m[0], dice_lo=m[1], dice_hi=m[2], dice_p=m[3],
                         fail01_diff=f[0], fail01_lo=f[1], fail01_hi=f[2], fail01_p=f[3]))
    comp = pd.DataFrame(comp)
    new = comp.comparison.str.split(" ").str[0].isin(NEW_ARMS)
    for e in ("dice", "fail01"):
        comp[f"{e}_p_holm"] = np.nan
        comp.loc[new, f"{e}_p_holm"] = holm(comp.loc[new, f"{e}_p"])
    bt.to_csv(out / "budgets.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)

    def rule(arm):
        c = comp[comp.comparison == f"{arm} - D (10%)"].iloc[0]
        return bool((c.dice_diff >= 0.005 and c.dice_lo > 0) or (c.fail01_diff <= -3 and c.fail01_hi < 0)), c.to_dict()
    c1, r1 = rule("benefit_lr"); c2, r2 = rule("mech_benefit")
    ver = dict(label=RULE["label"], C1_benefit_lr=c1, C2_mech_benefit=c2, benefit_lr_vs_D=r1, mech_benefit_vs_D=r2,
               verdict_C1="PASS" if c1 else "FAIL", verdict_C2="PASS" if c2 else "FAIL")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))
    return bt, comp, ver


def main(argv=None):
    import s11e2_dual_qc as E2
    from s11e_qc_rejection import BASE, NEW
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(O / "s3n_qc"))
    ap.add_argument("--s8a", default=str(O / "s8a_mask_metrics" / "per_patient.csv"))
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--risks", default=str(O / "s11e2_dual_qc" / "risks.csv"))
    ap.add_argument("--s13a", default=str(O / "s13ab_click_benefit" / "per_patient.csv"))
    ap.add_argument("--out", default=str(O / "s13c_benefit_model"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    feats = E2.build(a)
    run(feats, pd.read_csv(a.s13a, index_col=0), pd.read_csv(a.risks, index_col=0), BASE + NEW, out)


def run(feats, s13a, rk, cols, out):
    df = feats[cols + ["outer_fold", "is_empty"]].copy()
    for c in ("before", "after", "gain", "outcome", "mechanism", "route"):
        df[c] = s13a[c].reindex(df.index)
    if df.before.isna().any():
        raise SystemExit("S13A does not cover every patient")
    sc = scores_for(df, cols)
    for c in ("current", "D", "dual_max"):
        sc[c] = rk[c].reindex(df.index).to_numpy(float)
    pd.DataFrame(sc, index=df.index).to_csv(out / "scores.csv")
    bt, comp, ver = evaluate(df, sc, out)
    g0 = df.gain.fillna(0.0).to_numpy(); cid = df.index.to_numpy()
    resc = ((df.before < 0.1) & (df.after >= 0.1)).to_numpy().astype(float)
    a_, b_ = review(g0, cid, 0.10), review(resc * 10 + g0, cid, 0.10)
    ver["oracle_check"] = dict(max_gain_vs_max_rescue_overlap=int((a_ & b_).sum()), queue=int(a_.sum()),
                               rescues_in_max_gain=int((a_ & (resc == 1)).sum()), rescues_total=int(resc.sum()))
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(f"S13C/D benefit models (exploratory) | {len(df)} patients | {len(cols)} signals | "
          f"unknown outcomes {int(df.gain.isna().sum())}\n")
    print("final results by review budget (unknown click outcome = no gain):")
    print(bt[bt.budget == 0.10].round(4).to_string(index=False))
    print("\nall budgets, Dice < 0.1 left:")
    print(bt.pivot(index="arm", columns="budget", values="fail01").to_string())
    print("\nvs rejection-aware QC (D) at 10%, paired bootstrap 95% CI, Holm over the 5 new arms:")
    print(comp.round(4).to_string(index=False))
    print("\nverdict:", json.dumps({k: v for k, v in ver.items() if not k.endswith("_vs_D")}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
