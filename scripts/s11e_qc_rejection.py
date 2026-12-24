"""S11E: QC that also looks at what the jury threw away (catch the jury's confident mistakes).

S11A: the current QC (7 signals, logistic regression, target Dice < 0.5) puts 35 of the 60 complete failures
(Dice < 0.1) in the 10% review queue, but only 14 of the 36 failures the jury itself created. S11B: in those cases the
jury dropped a strong candidate (best rejected score 0.31 vs 0.07; 'dropped the largest blob' 50% vs 12%).
New QC signals (no reference information; from the candidate table + out-of-fold jury scores):
    best_rej_score        jury score of the best rejected blob (0 if none)
    best_rej_prob_max     SegResNet max probability of that blob (0 if none)
    dropped_largest       the jury dropped the largest candidate
    discarded_frac        share of candidate volume the jury dropped
    kept_frac             share of candidate volume the jury kept (raw-vs-jury agreement)
    score_gap             top kept score - best rejected score
Arms (same patients, same S3k outer folds, out-of-fold risk; empty masks first; queue = round(10% x 1,080) = 108)
    current         stored S3n risk_baseline (parity reference)
    base_refit      7 signals, refit here (checks this code reproduces the current QC)
    PRIMARY new     7 + 6 signals, logistic regression (standardised, C 1.0), target Dice < 0.5 (as the current QC)
    secondary       new_t01 (target Dice < 0.1); new_hgb (gradient boosting); new_s11d (+ the S11D benefit score -
                    descriptive only: that score comes from models fitted across folds, so it is not strictly nested)
Pre-registered rule (written to decision_rule.json before any S11E metric is computed), at the 10% budget:
    PASS if caught Dice < 0.1 (primary) - caught Dice < 0.1 (current) >= 5, with paired bootstrap 95% CI lower bound > 0
         and caught Dice < 0.5 (primary) >= caught Dice < 0.5 (current)
Data: SegResNet out-of-fold, 1,080 training patients; current-jury masks; official test never read. CPU only.
Outputs (<out>): decision_rule.json, risks.csv, capture.csv (budgets 5/10/20%), verdict.json
Usage (server, cids env, after s11a, s11d)
    python -u scripts/s11e_qc_rejection.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ["kept_prob_mean", "kept_prob_max", "margin_kept_min", "margin_drop_max", "n_cand", "n_kept", "log_kept_ml"]
NEW = ["best_rej_score", "best_rej_prob_max", "dropped_largest", "discarded_frac", "kept_frac", "score_gap"]
BUDGETS = [0.05, 0.10, 0.20]
RULE = dict(budget=0.10, min_gain_fail01=5, ci_lo_gt=0.0, bootstrap=5000, seed=0, primary="new",
            note="pre-registered 24 Dec 2026 before any S11E metric was computed")


def rejection_signals(c):
    """c: one patient's candidates with k, size_vox, rank, seg_prob_max, score, kept."""
    rej, kept = c[~c.kept], c[c.kept]
    tot = float(c.size_vox.sum())
    b = rej.sort_values("score", ascending=False).iloc[0] if len(rej) else None
    top_kept = float(kept.score.max()) if len(kept) else 0.0
    return dict(best_rej_score=float(b.score) if b is not None else 0.0,
                best_rej_prob_max=float(b.seg_prob_max) if b is not None else 0.0,
                dropped_largest=int(((c["rank"] == 0) & ~c.kept).any()),
                discarded_frac=float(rej.size_vox.sum() / tot) if tot else 0.0,
                kept_frac=float(kept.size_vox.sum() / tot) if tot else 0.0,
                score_gap=top_kept - (float(b.score) if b is not None else 0.0))


def model(kind):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
                                              l2_regularization=1.0, random_state=0)
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def oof_risk(df, cols, target, kind="lr"):
    """Out-of-fold risk per outer fold; empty masks get +inf (reviewed first)."""
    risk = pd.Series(np.nan, index=df.index)
    ne = df.is_empty == 0
    for f in sorted(df.outer_fold.unique()):
        te, tr = ne & (df.outer_fold == f), ne & (df.outer_fold != f)
        if not te.any():
            continue
        m = model(kind).fit(df.loc[tr, cols].to_numpy(float), df.loc[tr, target].to_numpy())
        risk[te] = m.predict_proba(df.loc[te, cols].to_numpy(float))[:, 1]
    risk[~ne] = np.inf
    return risk


def review(risk, cid, frac):
    n = int(round(frac * len(risk)))
    order = np.lexsort((np.asarray(cid), -np.asarray(risk, float)))
    sel = np.zeros(len(risk), bool)
    sel[order[:n]] = True
    return sel


def caught(fail, risk, cid, frac):
    return int((review(risk, cid, frac) & (np.asarray(fail) == 1)).sum())


def boot_diff(fail, r_a, r_b, frac, n, seed):
    """Paired bootstrap over patients of caught(r_b) - caught(r_a)."""
    rng = np.random.default_rng(seed)
    fail, r_a, r_b = map(np.asarray, (fail, r_a, r_b))
    N = len(fail)
    tie = np.arange(N)
    d = np.empty(n)
    for b in range(n):
        i = rng.integers(0, N, N)
        d[b] = caught(fail[i], r_b[i], tie, frac) - caught(fail[i], r_a[i], tie, frac)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def auc(y, r):
    from sklearn.metrics import roc_auc_score
    r = np.where(np.isinf(r), 1e9, r)
    return float(roc_auc_score(y, r)) if len(np.unique(y)) == 2 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(ROOT / "outputs" / "s3n_qc"))
    ap.add_argument("--s11a", default=str(ROOT / "outputs" / "s11a_failure_audit"))
    ap.add_argument("--s11d", default=str(ROOT / "outputs" / "s11d_selective_recovery" / "oof_benefit.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11e_qc_rejection"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(dict(rule=RULE, base=BASE, new=NEW, budgets=BUDGETS),
                                                       indent=1))
    rv = pd.read_csv(Path(a.s3n) / "train_oof_review.csv").set_index("cache_id")
    folds = pd.read_csv(Path(a.s3k) / "folds.csv").set_index("cache_id").outer_fold
    pp = pd.read_csv(Path(a.s3k) / "per_patient.csv")
    pp = pp[pp.split == "train_oof"].set_index("cache_id")
    tab = pd.read_csv(Path(a.s3k) / "train_oof_table.csv")
    js = pd.read_csv(Path(a.s3n) / "jury_scores.csv")
    js = js[js.split == "train_oof"][["cache_id", "k", "score", "kept"]]
    cand = tab[tab.k >= 0].merge(js, on=["cache_id", "k"], how="left", validate="one_to_one")
    cand["kept"] = cand.kept.fillna(False).astype(bool)
    sig = {cid: rejection_signals(c) for cid, c in cand.groupby("cache_id")}
    df = rv.copy()
    for col in NEW:
        df[col] = [sig.get(c, {}).get(col, 0.0) for c in df.index]
    df["outer_fold"] = folds.reindex(df.index).to_numpy()
    if df.outer_fold.isna().any():
        raise SystemExit("patients without an outer fold")
    df["dice"] = pp.reindex(df.index).B0_rad_dice.to_numpy()
    if (df.dice - df.a_dice).abs().max() > 1e-6:
        raise SystemExit("QC table Dice differs from the S3k jury Dice")
    df["fail05"], df["fail01"] = (df.dice < 0.5).astype(int), (df.dice < 0.1).astype(int)
    harmed = set()
    fa = Path(a.s11a) / "failures.csv"
    if fa.exists():
        f = pd.read_csv(fa); harmed = set(f.loc[f.state == "harmed", "cache_id"])
    df["harmed"] = df.index.isin(harmed).astype(int)
    s11d = Path(a.s11d)
    if s11d.exists():
        b = pd.read_csv(s11d).set_index("cache_id")
        df["s11d_benefit"] = b.prob.reindex(df.index).fillna(0.0).to_numpy()

    cid = df.index.to_numpy()
    risks = {"current": df.risk_baseline.to_numpy(),
             "base_refit": oof_risk(df, BASE, "fail05").to_numpy(),
             "new": oof_risk(df, BASE + NEW, "fail05").to_numpy(),
             "new_t01": oof_risk(df, BASE + NEW, "fail01").to_numpy(),
             "new_hgb": oof_risk(df, BASE + NEW, "fail05", "hgb").to_numpy()}
    if "s11d_benefit" in df:
        risks["new_s11d"] = oof_risk(df, BASE + NEW + ["s11d_benefit"], "fail05").to_numpy()
    pd.DataFrame(risks, index=df.index).assign(fail01=df.fail01, fail05=df.fail05, harmed=df.harmed).to_csv(
        out / "risks.csv")
    rows = []
    for name, r in risks.items():
        for frac in BUDGETS:
            rows.append(dict(arm=name, budget=frac, queue=int(round(frac * len(df))),
                             caught_fail01=caught(df.fail01, r, cid, frac), caught_fail05=caught(df.fail05, r, cid, frac),
                             caught_harmed=caught(df.harmed, r, cid, frac)))
    cap = pd.DataFrame(rows)
    cap["auc_fail01"] = cap.arm.map({n: auc(df.fail01, r) for n, r in risks.items()})
    cap["auc_fail05"] = cap.arm.map({n: auc(df.fail05, r) for n, r in risks.items()})
    cap.to_csv(out / "capture.csv", index=False)

    at = cap[cap.budget == RULE["budget"]].set_index("arm")
    cur, new = at.loc["current"], at.loc[RULE["primary"]]
    lo, hi = boot_diff(df.fail01, risks["current"], risks[RULE["primary"]], RULE["budget"], RULE["bootstrap"],
                       RULE["seed"])
    gain = int(new.caught_fail01 - cur.caught_fail01)
    passed = bool(gain >= RULE["min_gain_fail01"] and lo > RULE["ci_lo_gt"]
                  and new.caught_fail05 >= cur.caught_fail05)
    ver = dict(note="SegResNet train_oof; current-jury masks; test not read", n=len(df),
               failures=dict(fail01=int(df.fail01.sum()), fail05=int(df.fail05.sum()), harmed=int(df.harmed.sum())),
               parity_refit_vs_current_caught01=int(at.loc["base_refit"].caught_fail01 - cur.caught_fail01),
               gain_caught_fail01=gain, gain_ci95=[lo, hi],
               caught05_current=int(cur.caught_fail05), caught05_new=int(new.caught_fail05),
               verdict="PASS" if passed else "FAIL")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))

    pd.set_option("display.width", 160)
    print(f"S11E | {len(df)} patients | Dice<0.1 {ver['failures']['fail01']} | Dice<0.5 {ver['failures']['fail05']} "
          f"| jury-created failures {ver['failures']['harmed']}")
    print(cap.round(3).to_string(index=False))
    print(f"\nat 10%: caught Dice<0.1  current {int(cur.caught_fail01)} -> new {int(new.caught_fail01)} "
          f"(gain {gain:+d}, 95% CI [{lo:+.0f}, {hi:+.0f}]); Dice<0.5 {int(cur.caught_fail05)} -> "
          f"{int(new.caught_fail05)}; jury-created {int(cur.caught_harmed)} -> {int(new.caught_harmed)}")
    print(f"refit parity (base_refit - current, Dice<0.1 caught): {ver['parity_refit_vs_current_caught01']:+d}")
    print(f"verdict (primary '{RULE['primary']}' only): {ver['verdict']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
