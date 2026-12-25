"""S18A (PRE-REGISTERED, development data): does the rejection-aware self-check (Model D) transfer to another segmenter?

B1 showed the SegResNet-trained radiomics jury transfers unchanged to ResEnc-M out-of-fold candidates (raw 0.705 ->
0.764), but complete failures rise (27 -> 42), as for SegResNet (28 -> 60). The paper's pipeline answers those failures
with the rejection-aware self-check D (S11E.2: logistic regression, 7 current + 6 rejection signals, target Dice < 0.1).
Here D is trained ONLY on SegResNet signals and applied unchanged to ResEnc-M (the plug-in claim for the whole
pipeline, not only the jury). CPU only; 1,080 training patients; official validation / test never read.

Steps
  --step scores   re-fit the transfer jury per outer fold EXACTLY as s6k (B1) does (SegResNet pool, same folds, seeds,
                  config) and save every ResEnc candidate's score / threshold / kept; parity: the kept sets reproduce
                  B1's transfer Dice for all 1,080 patients (else stop).
  --step analyse  signals for every ResEnc patient (S3n's 7 + S11E's 6 definitions), then QC arms:
                    current_T   7 signals, target Dice < 0.5, fitted on SegResNet       (transfer)
                    D_T         13 signals, target Dice < 0.1, fitted on SegResNet      (transfer)  PRIMARY
                    current_R / D_R   same, refitted on ResEnc out-of-fold            (upper reference)
                    simple: low margin_kept_min, low kept_prob_max (descriptive);  random (expected value)
                  Transfer models are CROSS-FITTED: for outer fold f, fitted on SegResNet patients outside f and
                  applied to ResEnc patients in f (the same patients appear in both tables, so this avoids leakage).
                  Empty masks first; ties by cache_id; budgets 5 / 10 / 20 %.
Pre-registered rules (decision_rule.json, written before any S18A metric), 10% budget (108), ResEnc + transfer jury:
  Q1 transfer is enough:  caught Dice<0.1 (D_T) >= caught (D_R) - 3
  Q2 D still adds:        caught jury-created failures (raw >= 0.1, jury < 0.1): D_T - current_T, paired bootstrap
                          (5,000) 95% CI lower bound > 0
Outputs (<out>): decision_rule.json, candidate_scores.csv, signals.csv, risks.csv, capture.csv, comparisons.csv,
                 verdict.json
Usage (server, cids env)
  python -u scripts/s18a_qc_transfer.py --step scores  --b1 <B1 s6k output folder>
  python -u scripts/s18a_qc_transfer.py --step analyse --b1 <B1 s6k output folder>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from s11e_qc_rejection import BASE, NEW, rejection_signals, review  # noqa: E402

BUDGETS = [0.05, 0.10, 0.20]
RULE = dict(primary="D_T", budget=0.10,
            Q1="caught Dice<0.1: D_T >= D_R - 3 (transfer is enough)",
            Q2="caught jury-created: D_T - current_T paired bootstrap 95% CI lower > 0 (D still adds)",
            bootstrap=5000, seed=0, cross_fit="SegResNet folds != f -> ResEnc fold f",
            label="PRE-REGISTERED", note="written 26 Dec 2026 before any S18A metric")


# ------------------------------------------------------------------------------------------ pure functions
def base_signals(c):
    """S3n's 7 signals for one patient; c: candidates with size_vox, seg_prob_mean, seg_prob_max, score, threshold,
    kept. Returns (signals, is_empty)."""
    kept = c.kept.to_numpy(bool)
    if not len(c) or not kept.any():
        return {k: 0.0 for k in BASE} | dict(n_cand=len(c), n_kept=0), 1
    kk, s, t = c[kept], c.score.to_numpy(float), float(c.threshold.iloc[0])
    w = kk.size_vox.to_numpy(float)
    return dict(kept_prob_mean=float((kk.seg_prob_mean.to_numpy() * w).sum() / w.sum()),
                kept_prob_max=float(kk.seg_prob_max.max()), margin_kept_min=float((s[kept] - t).min()),
                margin_drop_max=float((s[~kept] - t).max()) if (~kept).any() else -1.0,
                n_cand=len(c), n_kept=int(kept.sum()), log_kept_ml=float(np.log(w.sum() / 1000))), 0


def signals_table(cand, pp, folds):
    """cand: candidate rows (cache_id, k, rank, size_vox, seg_prob_*, score, threshold, kept); pp: per patient with
    cache_id, raw_dice, dice. One row per patient of pp."""
    g = dict(tuple(cand.groupby("cache_id")))
    rows = []
    for cid in pp.cache_id:
        c = g.get(cid, cand.iloc[0:0])
        b, empty = base_signals(c)
        r = rejection_signals(c) if len(c) else {k: 0.0 for k in NEW}
        rows.append(dict(cache_id=cid, is_empty=empty, **b, **r))
    df = pd.DataFrame(rows).set_index("cache_id")
    p = pp.set_index("cache_id")
    df["raw_dice"], df["dice"] = p.raw_dice.reindex(df.index), p.dice.reindex(df.index)
    df["outer_fold"] = pd.Series(folds).reindex(df.index).to_numpy()
    df["fail05"], df["fail01"] = (df.dice < 0.5).astype(int), (df.dice < 0.1).astype(int)
    df["persistent"] = ((df.raw_dice < 0.1) & (df.dice < 0.1)).astype(int)
    df["jury_created"] = ((df.raw_dice >= 0.1) & (df.dice < 0.1)).astype(int)
    return df


def lr():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def cross_risk(src, dst, cols, target):
    """Fit on src (non-empty, fold != f), score dst fold f. src is dst itself for the refit arms. Empty -> +inf."""
    risk = pd.Series(np.nan, index=dst.index)
    for f in sorted(dst.outer_fold.unique()):
        tr = src[(src.is_empty == 0) & (src.outer_fold != f)]
        te = (dst.is_empty == 0) & (dst.outer_fold == f)
        if te.any():
            m = lr().fit(tr[cols].to_numpy(float), tr[target].to_numpy())
            risk[te] = m.predict_proba(dst.loc[te, cols].to_numpy(float))[:, 1]
    risk[dst.is_empty == 1] = np.inf
    return risk.to_numpy()


def capture(df, risk, frac):
    sel = review(risk, df.index.to_numpy(), frac)
    return {k: int((sel & (df[k].to_numpy() == 1)).sum()) for k in ("fail01", "fail05", "jury_created", "persistent")}


def boot(df, ra, rb, key, frac, n, seed):
    rng = np.random.default_rng(seed)
    y, N, tie = df[key].to_numpy(), len(df), np.arange(len(df))
    d = np.empty(n)
    for b in range(n):
        i = rng.integers(0, N, N)
        d[b] = ((review(rb[i], tie, frac) & (y[i] == 1)).sum()) - ((review(ra[i], tie, frac) & (y[i] == 1)).sum())
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def auroc(y, r):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, np.where(np.isinf(r), 1e9, r))) if len(np.unique(y)) == 2 else float("nan")


def verdict(cap, ci_q2):
    c = cap.set_index(["arm", "budget"])
    q1 = int(c.loc[("D_T", 0.10), "fail01"]) >= int(c.loc[("D_R", 0.10), "fail01"]) - 3
    q2 = ci_q2[0] > 0
    return dict(rule=RULE, Q1_holds=bool(q1), Q2_holds=bool(q2), Q2_ci=list(ci_q2),
                D_T_caught01=int(c.loc[("D_T", 0.10), "fail01"]), D_R_caught01=int(c.loc[("D_R", 0.10), "fail01"]),
                current_T_caught01=int(c.loc[("current_T", 0.10), "fail01"]))


# ------------------------------------------------------------------------------------------ steps
def step_scores(a, out):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    b1 = Path(a.b1).expanduser()
    seg = J.load_patients(Path(a.s3k).expanduser() / "train_oof_table.csv", FB, C["forbidden_features"])
    res = J.load_patients(b1 / "nnunet_oof_train_table.csv", FB, C["forbidden_features"])
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    rows, dice, t0 = [], {}, time.time()
    for f in range(C["outer_folds"]):
        arm, model, t, _ = K.fit_arm("transfer", FB, [p for p in seg if folds[p["cid"]] != f], C,
                                     C["seed"] + 101 * (f + 1))                       # = s6k step_jury
        for p in (p for p in res if folds[p["cid"]] == f):
            keep = J.decide_threshold(arm, model, p, t)
            dice[p["cid"]] = S.dice_counts(p["tgt"], keep)
            if p["K"] == 0:
                continue
            for k, s_, kp in zip(p["k"], arm.scores(model, p), keep):
                rows.append(dict(cache_id=p["cid"], k=int(k), score=float(s_), threshold=float(t), kept=bool(kp),
                                 outer_fold=f))
        print(f"  outer fold {f} done | {(time.time() - t0) / 60:.1f} min", flush=True)
    ref = pd.read_csv(b1 / "per_patient.csv")
    ref = ref[ref.split == "train_oof"].set_index("cache_id").transfer_dice
    worst = float(max(abs(dice[c] - ref[c]) for c in ref.index))
    if len(dice) != len(ref) or worst > 1e-6:
        raise SystemExit(f"PARITY FAILED: {len(dice)} vs {len(ref)} patients, max |dDice| {worst}")
    pd.DataFrame(rows).to_csv(out / "candidate_scores.csv", index=False)
    print(f"PARITY OK: kept sets reproduce B1 transfer Dice for {len(ref)} patients -> {out / 'candidate_scores.csv'}")


def step_analyse(a, out):
    import s11e2_dual_qc as E2
    b1 = Path(a.b1).expanduser()
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    tab = pd.read_csv(b1 / "nnunet_oof_train_table.csv")
    sc = pd.read_csv(out / "candidate_scores.csv")
    cand = tab[tab.k >= 0][["cache_id", "k", "rank", "size_vox", "seg_prob_mean", "seg_prob_max"]].merge(
        sc, on=["cache_id", "k"], how="inner", validate="one_to_one")
    pp = pd.read_csv(b1 / "per_patient.csv")
    pp = pp[pp.split == "train_oof"].rename(columns={"transfer_dice": "dice"})[["cache_id", "raw_dice", "dice"]]
    res = signals_table(cand, pp, folds)
    res.to_csv(out / "signals.csv")
    seg = E2.build(argparse.Namespace(s3k=a.s3k, s3n=a.s3n, s8a=a.s8a, splits=a.splits))
    print(f"S18A | ResEnc-M {len(res)} patients (empty {int(res.is_empty.sum())}), Dice<0.1 {int(res.fail01.sum())} "
          f"(jury-created {int(res.jury_created.sum())}, persistent {int(res.persistent.sum())}), "
          f"Dice<0.5 {int(res.fail05.sum())} | SegResNet source {len(seg)} patients\n")
    allc = BASE + NEW
    R = dict(current_T=cross_risk(seg, res, BASE, "fail05"), D_T=cross_risk(seg, res, allc, "fail01"),
             current_R=cross_risk(res, res, BASE, "fail05"), D_R=cross_risk(res, res, allc, "fail01"),
             low_margin_kept_min=np.where(res.is_empty == 1, np.inf, -res.margin_kept_min.to_numpy()),
             low_kept_prob_max=np.where(res.is_empty == 1, np.inf, -res.kept_prob_max.to_numpy()))
    pd.DataFrame(R, index=res.index).to_csv(out / "risks.csv")
    cap = []
    for name, r in R.items():
        for b in BUDGETS:
            cap.append(dict(arm=name, budget=b, **capture(res, r, b), auroc01=auroc(res.fail01, r)))
    for b in BUDGETS:
        n = int(round(b * len(res)))
        cap.append(dict(arm="random (expected)", budget=b, **{k: round(res[k].sum() * n / len(res), 1) for k in
                   ("fail01", "fail05", "jury_created", "persistent")}, auroc01=0.5))
    cap = pd.DataFrame(cap)
    cap.to_csv(out / "capture.csv", index=False)
    comp = []
    for (A_, B_, key) in (("current_T", "D_T", "jury_created"), ("current_T", "D_T", "fail01"),
                          ("D_R", "D_T", "fail01"), ("current_R", "D_R", "fail01")):
        lo, hi = boot(res, R[A_], R[B_], key, 0.10, a.boot, 0)
        d = capture(res, R[B_], 0.10)[key] - capture(res, R[A_], 0.10)[key]
        comp.append(dict(compare=f"{B_} - {A_}", key=key, diff=d, ci_lo=lo, ci_hi=hi))
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "comparisons.csv", index=False)
    v = verdict(cap, (comp.ci_lo[0], comp.ci_hi[0]))
    (out / "verdict.json").write_text(json.dumps(v, indent=1))
    pd.set_option("display.width", 200)
    print("Caught at each budget (ResEnc-M + transfer jury):")
    print(cap.to_string(index=False))
    print("\nPaired bootstrap at 10%:\n" + comp.to_string(index=False))
    print("\n" + json.dumps({k: v[k] for k in v if k != "rule"}, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--step", choices=["scores", "analyse"], required=True)
    ap.add_argument("--b1", required=True, help="B1 output folder of s6k (per_patient.csv, nnunet_oof_train_table.csv)")
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(O / "s3n_qc"))
    ap.add_argument("--s8a", default=str(O / "s8a_mask_metrics" / "per_patient.csv"))
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--folds", default=str(O / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--out", default=str(O / "s18a_qc_transfer"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "decision_rule.json").exists():
        (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))        # frozen before any metric
    dict(scores=step_scores, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()
