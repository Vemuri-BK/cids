"""S11E.2 (EXPLORATORY): feature-vs-target ablation of the QC and a dual-risk QC (persistent + jury-created failure).

Second look at the same 1,080 SegResNet out-of-fold training patients after S11E (whose primary failed); labelled
exploratory - confirmation needs other patients (frozen test with the guide's approval, or external data).
Official validation / test never read. CPU only; no segmentation network is retrained.

Failure groups (from the S8a per-patient Dice; mutually exclusive, together = all jury Dice < 0.1)
    persistent     raw Dice < 0.1  and jury Dice < 0.1      (expected 24)
    jury_created   raw Dice >= 0.1 and jury Dice < 0.1      (expected 36)
1) Four-way ablation, logistic regression (standardised, median-imputed, C 1.0), same S3k outer folds:
    A  7 current signals, target Dice < 0.5      B  7 current signals, target Dice < 0.1
    C  7 + 6 rejection signals, Dice < 0.5       D  7 + 6 rejection signals, Dice < 0.1
   Paired patient bootstrap CIs (5,000) for B-A, C-A, D-B, D-C and each vs the stored current QC: caught Dice<0.1,
   Dice<0.5, jury-created, persistent at 10%; AUROC differences.
2) Dual-risk QC: R1 = logistic regression on the 7 current signals, target persistent; R2 = logistic regression on
   7 + 6 signals, target jury_created. Combined by percentile rank:
    dual_max   max(rank R1, rank R2)                                   PRIMARY
    dual_mean  mean of the two ranks
    dual_split 54 from R1 + refill from R2 (deterministic, duplicates skipped) up to the budget
    fuse_cur_D max(rank current, rank D)                               baseline fusion
   Empty masks are reviewed first in every queue; ties by cache_id.
Pre-registered rule (decision_rule.json, written before any S11E.2 metric), primary dual_max at 10%:
    PASS if caught Dice<0.1 >= current + 5 with paired 95% CI lower bound > 0, caught Dice<0.5 >= 65 and the queue holds
    exactly round(0.10 x N) unique patients. Also reported: dual_max vs D (the strongest single model).
Outputs (<out>): decision_rule.json, risks.csv, queues.csv (10% membership), capture.csv, comparisons.csv,
                 overlap.json, by_fold.csv, by_collection.csv, verdict.json
Usage (server, cids env, after s11a and s11e)
    python -u scripts/s11e2_dual_qc.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from s11e_qc_rejection import BASE, NEW, rejection_signals, review  # noqa: E402

BUDGETS = [0.05, 0.10, 0.20]
RULE = dict(budget=0.10, min_gain_fail01=5, ci_lo_gt=0.0, min_caught_fail05=65, bootstrap=5000, seed=0,
            primary="dual_max", label="EXPLORATORY (second look at the same development patients)",
            note="pre-registered 24 Dec 2026 before any S11E.2 metric was computed")
ENDPOINTS = ["fail01", "fail05", "jury_created", "persistent"]


def lr():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def oof_risk(df, cols, target, log=None, name=""):
    risk = pd.Series(np.nan, index=df.index)
    ne = df.is_empty == 0
    for f in sorted(df.outer_fold.unique()):
        te, tr = ne & (df.outer_fold == f), ne & (df.outer_fold != f)
        if not te.any():
            continue
        y = df.loc[tr, target].to_numpy()
        if log is not None:
            log.append(dict(model=name, fold=int(f), train_pos=int(y.sum()), train_n=int(len(y)),
                            eval_pos=int(df.loc[te, target].sum()), eval_n=int(te.sum())))
        if len(np.unique(y)) < 2:
            risk[te] = 0.0
            continue
        m = lr().fit(df.loc[tr, cols].to_numpy(float), y)
        risk[te] = m.predict_proba(df.loc[te, cols].to_numpy(float))[:, 1]
    risk[~ne] = np.inf
    return risk.to_numpy()


def pct_rank(r):
    """Percentile rank in [0, 1]; +inf (empty mask) -> above 1 so it stays first."""
    r = np.asarray(r, float)
    fin = np.isfinite(r)
    out = np.full(len(r), 2.0)
    out[fin] = pd.Series(r[fin]).rank(pct=True, method="average").to_numpy()
    return out


def split_queue(r1, r2, cid, n, n1):
    """n1 from r1's order, then refill from r2's order skipping duplicates, up to n. Returns a membership mask."""
    o1 = np.lexsort((cid, -np.asarray(r1, float)))
    o2 = np.lexsort((cid, -np.asarray(r2, float)))
    chosen, seen = [], set()
    for i in o1[:n1]:
        chosen.append(i); seen.add(i)
    for i in o2:
        if len(chosen) >= n:
            break
        if i not in seen:
            chosen.append(i); seen.add(i)
    for i in o1:
        if len(chosen) >= n:
            break
        if i not in seen:
            chosen.append(i); seen.add(i)
    m = np.zeros(len(r1), bool); m[chosen] = True
    return m


def queues_for(risks, cid, frac, n_total):
    n = int(round(frac * n_total))
    q = {k: review(v, cid, frac) for k, v in risks.items() if k != "_split"}
    r1, r2 = risks["_split"]
    q["dual_split"] = split_queue(r1, r2, cid, n, n // 2)
    return q


def auc_pr(y, r):
    from sklearn.metrics import average_precision_score, roc_auc_score
    r = np.where(np.isinf(r), 1e9, r)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, r)), float(average_precision_score(y, r))


def boot_caught(y, qa, qb, n, seed):
    """Paired bootstrap CI of caught(qb) - caught(qa) with fixed queues (patient-level resampling)."""
    a, b = (np.asarray(qa) & (np.asarray(y) == 1)).astype(int), (np.asarray(qb) & (np.asarray(y) == 1)).astype(int)
    d = b - a
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    bs = d[idx].sum(1)
    return int(d.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_auc(y, ra, rb, n, seed):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); ra = np.where(np.isinf(ra), 1e9, ra); rb = np.where(np.isinf(rb), 1e9, rb)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], rb[i]) - roc_auc_score(y[i], ra[i]))
    return float(roc_auc_score(y, rb) - roc_auc_score(y, ra)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def build(a):
    rv = pd.read_csv(Path(a.s3n) / "train_oof_review.csv").set_index("cache_id")
    folds = pd.read_csv(Path(a.s3k) / "folds.csv").set_index("cache_id").outer_fold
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
    pm = pd.read_csv(a.s8a)
    pm = pm[(pm.backbone == "segresnet") & (pm.split == "train_oof")].pivot(index="cache_id", columns="arm",
                                                                             values="dice")
    df["raw_dice"], df["dice"] = pm.raw.reindex(df.index).to_numpy(), pm.jury.reindex(df.index).to_numpy()
    if df[["raw_dice", "dice"]].isna().any().any() or (df.dice - df.a_dice).abs().max() > 1e-6:
        raise SystemExit("S8a Dice missing or different from the QC table")
    df["fail05"], df["fail01"] = (df.dice < 0.5).astype(int), (df.dice < 0.1).astype(int)
    df["persistent"] = ((df.raw_dice < 0.1) & (df.dice < 0.1)).astype(int)
    df["jury_created"] = ((df.raw_dice >= 0.1) & (df.dice < 0.1)).astype(int)
    if a.splits and Path(a.splits).exists():
        df["collection"] = pd.read_csv(a.splits).set_index("cache_id").collection.reindex(df.index).to_numpy()
    else:
        df["collection"] = "all"
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(ROOT / "outputs" / "s3n_qc"))
    ap.add_argument("--s8a", default=str(ROOT / "outputs" / "s8a_mask_metrics" / "per_patient.csv"))
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11e2_dual_qc"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(dict(rule=RULE, base=BASE, new=NEW, budgets=BUDGETS),
                                                       indent=1))
    df = build(a)
    N = len(df)
    if (df.persistent & df.jury_created).any():
        raise SystemExit("persistent and jury_created overlap")
    if not (df.persistent + df.jury_created == df.fail01).all():
        raise SystemExit("persistent + jury_created != Dice < 0.1")
    groups = dict(fail01=int(df.fail01.sum()), fail05=int(df.fail05.sum()), persistent=int(df.persistent.sum()),
                  jury_created=int(df.jury_created.sum()))
    print(f"S11E.2 (exploratory) | {N} patients | {groups}", flush=True)

    cid, plog = df.index.to_numpy(), []
    risks = {"current": df.risk_baseline.to_numpy(),
             "A": oof_risk(df, BASE, "fail05", plog, "A"), "B": oof_risk(df, BASE, "fail01", plog, "B"),
             "C": oof_risk(df, BASE + NEW, "fail05", plog, "C"), "D": oof_risk(df, BASE + NEW, "fail01", plog, "D")}
    r1 = oof_risk(df, BASE, "persistent", plog, "R1_persistent")
    r2 = oof_risk(df, BASE + NEW, "jury_created", plog, "R2_jury_created")
    p1, p2 = pct_rank(r1), pct_rank(r2)
    risks["R1"], risks["R2"] = r1, r2
    risks["dual_max"], risks["dual_mean"] = np.maximum(p1, p2), (p1 + p2) / 2
    risks["fuse_cur_D"] = np.maximum(pct_rank(risks["current"]), pct_rank(risks["D"]))
    risks["_split"] = (p1, p2)
    pd.DataFrame({k: v for k, v in risks.items() if k != "_split"}, index=df.index).assign(
        **{e: df[e] for e in ENDPOINTS}, collection=df.collection, outer_fold=df.outer_fold).to_csv(out / "risks.csv")
    pd.DataFrame(plog).to_csv(out / "positives_per_fold.csv", index=False)

    rows, Q10 = [], None
    for frac in BUDGETS:
        Q = queues_for(risks, cid, frac, N)
        if frac == RULE["budget"]:
            Q10 = Q
        for name, q in Q.items():
            r = dict(arm=name, budget=frac, queue=int(q.sum()))
            for e in ENDPOINTS:
                c = int((q & (df[e].to_numpy() == 1)).sum())
                r[f"caught_{e}"], r[f"recall_{e}"] = c, c / max(int(df[e].sum()), 1)
            r["precision_fail01"] = r["caught_fail01"] / max(r["queue"], 1)
            r["missed_fail01"] = groups["fail01"] - r["caught_fail01"]
            rows.append(r)
    cap = pd.DataFrame(rows)
    aucs = {k: dict(zip(("auroc01", "auprc01"), auc_pr(df.fail01, v))) for k, v in risks.items() if k != "_split"}
    cap["auroc_fail01"] = cap.arm.map({k: v["auroc01"] for k, v in aucs.items()})
    cap["auprc_fail01"] = cap.arm.map({k: v["auprc01"] for k, v in aucs.items()})
    cap.to_csv(out / "capture.csv", index=False)
    pd.DataFrame({k: v for k, v in Q10.items()}, index=df.index).astype(int).to_csv(out / "queues.csv")

    B, S = RULE["bootstrap"], RULE["seed"]
    pairs = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("current", "A"), ("current", "B"), ("current", "C"),
             ("current", "D"), ("current", "dual_max"), ("current", "dual_mean"), ("current", "dual_split"),
             ("current", "fuse_cur_D"), ("D", "dual_max"), ("D", "fuse_cur_D")]
    comp = []
    for x, y in pairs:
        r = dict(comparison=f"{y} - {x}")
        for e in ENDPOINTS:
            d, lo, hi = boot_caught(df[e], Q10[x], Q10[y], B, S)
            r[f"{e}_diff"], r[f"{e}_lo"], r[f"{e}_hi"] = d, lo, hi
        if x in risks and y in risks and y != "dual_split":
            d, lo, hi = boot_auc(df.fail01, risks[x], risks[y], 1000, S)
            r["auroc01_diff"], r["auroc01_lo"], r["auroc01_hi"] = d, lo, hi
        comp.append(r)
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "comparisons.csv", index=False)

    qc, qd = Q10["current"], Q10["D"]
    f = df.fail01.to_numpy() == 1
    ov = dict(both=int((qc & qd).sum()), only_current=int((qc & ~qd).sum()), only_D=int((~qc & qd).sum()),
              fail01_only_current=int((qc & ~qd & f).sum()), fail01_only_D=int((~qc & qd & f).sum()),
              fail01_both=int((qc & qd & f).sum()), fail01_missed_by_both=int((~qc & ~qd & f).sum()))
    (out / "overlap.json").write_text(json.dumps(ov, indent=1))

    def grouped(col):
        g = []
        for v, sub in df.groupby(col):
            m = df.index.isin(sub.index)
            r = {col: v, "n": len(sub), "fail01": int(sub.fail01.sum())}
            for name in ("current", "D", "dual_max"):
                r[f"caught01_{name}"] = int((Q10[name] & m & f).sum())
            g.append(r)
        return pd.DataFrame(g)
    grouped("outer_fold").to_csv(out / "by_fold.csv", index=False)
    grouped("collection").to_csv(out / "by_collection.csv", index=False)

    at = cap[cap.budget == RULE["budget"]].set_index("arm")
    prim = comp.set_index("comparison").loc[f"{RULE['primary']} - current"]
    unique_ok = int(Q10[RULE["primary"]].sum()) == int(round(RULE["budget"] * N))
    passed = bool(prim.fail01_diff >= RULE["min_gain_fail01"] and prim.fail01_lo > RULE["ci_lo_gt"]
                  and at.loc[RULE["primary"], "caught_fail05"] >= RULE["min_caught_fail05"] and unique_ok)
    ver = dict(label=RULE["label"], n=N, groups=groups, overlap_current_vs_D=ov, queue_unique_ok=unique_ok,
               primary=RULE["primary"], primary_vs_current=prim.to_dict(),
               primary_vs_D=comp.set_index("comparison").loc[f"{RULE['primary']} - D"].to_dict(),
               verdict="PASS" if passed else "FAIL")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))

    pd.set_option("display.width", 200)
    show = cap[cap.budget == RULE["budget"]][["arm", "queue", "caught_fail01", "caught_fail05", "caught_jury_created",
                                              "caught_persistent", "missed_fail01", "auroc_fail01", "auprc_fail01"]]
    print(f"\nAt {RULE['budget']:.0%} (queue {int(round(RULE['budget'] * N))}):\n" + show.round(3).to_string(index=False))
    cols = ["comparison", "fail01_diff", "fail01_lo", "fail01_hi", "fail05_diff", "jury_created_diff",
            "persistent_diff", "auroc01_diff", "auroc01_lo", "auroc01_hi"]
    print("\nPaired comparisons at 10% (diff [95% CI]):\n" + comp[cols].round(3).to_string(index=False))
    print(f"\noverlap current vs D: {ov}")
    print("\npositives per fold (train / eval):\n" + pd.DataFrame(plog).groupby("model")[
        ["train_pos", "eval_pos"]].agg(["min", "max"]).to_string())
    print(f"\nverdict (primary {RULE['primary']}, {RULE['label']}): {ver['verdict']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
