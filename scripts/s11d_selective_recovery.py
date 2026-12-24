"""S11D: selective recovery - recover the jury's best rejected blob only when adding it is predicted to help.

S11C showed that a plain score bar rescues 21 complete failures but adds a false blob to ~190 patients (only 82 of
275 recovered blobs touched the tumour). S11D learns, per patient, whether adding the best rejected blob raises Dice.
    target   y = 1 if Dice(jury + best rejected) > Dice(jury)   (expert mask used ONLY to make y and to score)
    inputs   no reference information: the best rejected blob's jury score and clues (SegResNet confidence, ring CNR,
             relative enhancement, sphericity, solidity, volume, rank, largest flag, distance to SegResNet's most
             confident blob), its distance to the kept blob, and patient signals (score gap kept - rejected,
             discarded volume fraction, 'jury dropped the largest blob', n candidates, n kept, kept volume fraction)
    models   PRIMARY  hgb_gain0   gradient boosting (HistGradientBoosting depth 3, lr 0.05, 300 trees, min leaf 20,
                                  L2 1.0, balanced) on y = 1(dDice > 0)
             SECONDARY (reported, no verdict): lr_gain0 (logistic regression, standardised, median-imputed, C 1.0,
                                  balanced) on 1(dDice > 0); hgb_gain10 / lr_gain10 on 1(dDice > 0.1);
                                  hgb_reg = gradient-boosting regressor on dDice itself (bar on the predicted dDice)
    folds    the S3k outer folds (5); per outer fold the model is trained on the other four folds only
    bar      per outer fold, chosen on those four folds' INNER 3-fold out-of-fold predictions from 0.30-0.90:
             fewest Dice < 0.1 with mean Dice >= that subset's current-jury mean; ties -> higher mean, higher bar;
             no recovery if no bar lowers the failures
Pre-registered rule (primary model, written to decision_rule.json before any S11D metric is computed):
    PASS if Dice < 0.1 <= 39 (S11C level) and mean Dice >= 0.7532 (current jury; point estimate) and Dice < 0.5 <= 137
            and tumour precision (recovered blobs touching the tumour / recovered) >= 0.50 and new Dice < 0.1 == 0
    Also reported: beneficial precision (recoveries that raise the patient's Dice / recovered), HD95, false volume.
    Wording: the Dice CI is reported; no non-inferiority claim is made from a point estimate.
Inputs: outputs/s11c_recovery/per_patient.csv (base / recovered metrics per patient; parity-checked against S3k),
        s3k train_oof_table.csv + folds.csv, s3n jury_scores.csv. CPU only; official test never read.
Outputs (<out>): decision_rule.json, oof_benefit.csv (per patient: probability, bar, decision), results.csv, verdict.json
Usage (server, cids env, after s11c)
    python -u scripts/s11d_selective_recovery.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BAR_GRID = [round(x, 2) for x in np.arange(0.30, 0.901, 0.05)]
REG_GRID = [round(x, 3) for x in (-0.02, 0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)]
VARIANTS = {"hgb_gain0": ("hgb", 0.0), "lr_gain0": ("lr", 0.0), "hgb_gain10": ("hgb", 0.1),
            "lr_gain10": ("lr", 0.1), "hgb_reg": ("hgbreg", None)}
RULE = dict(max_fail01=39, min_mean_dice=0.7532, max_fail05=137, min_precision=0.50, max_new_fail01=0,
            inner_folds=3, bootstrap=5000, seed=0, primary="hgb_gain0",
            note="pre-registered 24 Dec 2026 before any S11D metric was computed")
BLOB = ["score", "seg_prob_mean", "seg_prob_max", "rad_ring_cnr", "rad_rel_enh", "rad_sphericity", "rad_solidity",
        "log_seg_ml", "rank", "is_largest", "rad_dist_to_dom_mm", "rel_seg_prob"]
PATIENT = ["dist_to_kept_mm", "score_gap", "discarded_frac", "dropped_largest", "n_cand", "n_kept", "kept_frac"]
FEATURES = [f"rej_{c}" for c in BLOB] + PATIENT


def patient_features(c, best_k):
    """c: one patient's candidates (k, size_vox, rank, cx, cy, cz, score, kept + BLOB clues); best_k: rejected k."""
    kept, rej = c[c.kept], c[c.k == best_k].iloc[0]
    tot = float(c.size_vox.sum())
    f = {f"rej_{x}": float(rej[x]) for x in BLOB}
    if len(kept):
        kc = kept.sort_values("size_vox", ascending=False).iloc[0]
        f["dist_to_kept_mm"] = float(np.sqrt(sum((rej[a] - kc[a]) ** 2 for a in ("cx", "cy", "cz"))))
        f["score_gap"] = float(kept.score.max() - rej.score)
    else:
        f["dist_to_kept_mm"], f["score_gap"] = np.nan, np.nan
    f["discarded_frac"] = float(c.loc[~c.kept, "size_vox"].sum() / tot) if tot else np.nan
    f["dropped_largest"] = int(((c["rank"] == 0) & ~c.kept).any())
    f["n_cand"], f["n_kept"] = int(len(c)), int(len(kept))
    f["kept_frac"] = float(kept.size_vox.sum() / tot) if tot else np.nan
    return f


def make_model(kind, seed=0):
    if kind == "hgbreg":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
                                             l2_regularization=1.0, random_state=seed)
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
                                              l2_regularization=1.0, class_weight="balanced", random_state=seed)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))


def outcome(df, prob, bar):
    """Per-patient metrics when the best rejected blob is added for prob >= bar (prob NaN = no rejected blob)."""
    use = (pd.Series(prob, index=df.index) >= bar).fillna(False).to_numpy() & df.has_rej.to_numpy()
    o = pd.DataFrame(index=df.index)
    for m in ("dice", "jaccard", "hd95", "nsd"):
        o[m] = np.where(use, df[f"rec_{m}"], df[f"base_{m}"])
    o["recovered"] = use.astype(int)
    o["recovered_true"] = (use & (df.added_on_tumour == 1)).astype(int)
    o["recovered_benefit"] = (use & ((df.rec_dice - df.base_dice) > 0)).astype(int)
    o["added_false_ml"] = np.where(use & (df.added_on_tumour == 0), df.added_ml.fillna(0), 0.0)
    return o


def summary(o, base):
    h = o.hd95.dropna()
    rec = int(o.recovered.sum())
    return dict(n=len(o), dice=float(o.dice.mean()), jaccard=float(o.jaccard.mean()), hd95_mean=float(h.mean()),
                hd95_median=float(h.median()), nsd=float(o.nsd.mean()), fail01=int((o.dice < 0.1).sum()),
                fail05=int((o.dice < 0.5).sum()), recovered=rec, recovered_true=int(o.recovered_true.sum()),
                precision=float(o.recovered_true.sum() / rec) if rec else float("nan"),
                benefit_precision=float(o.recovered_benefit.sum() / rec) if rec else float("nan"),
                added_false_ml_total=float(o.added_false_ml.sum()),
                rescued_fail01=int(((base.dice < 0.1) & (o.dice >= 0.1)).sum()),
                new_fail01=int(((base.dice >= 0.1) & (o.dice < 0.1)).sum()))


def choose_bar(df, prob, grid=BAR_GRID):
    """Fewest Dice < 0.1 with mean Dice >= current mean; ties -> higher mean, higher bar; 9.0 = never recover."""
    base = outcome(df, prob, 9.0)
    floor, f0 = base.dice.mean(), int((base.dice < 0.1).sum())
    cands = []
    for b in grid:
        o = outcome(df, prob, b)
        f = int((o.dice < 0.1).sum())
        if o.dice.mean() >= floor and f < f0:
            cands.append((f, -o.dice.mean(), -b))
    return -min(cands)[2] if cands else 9.0


def fit_predict(kind, gain, tr, te, seed=0):
    """Classifier on 1(dDice > gain), or (gain None) regressor on dDice; returns a score per te patient."""
    m = make_model(kind, seed)
    trr = tr[tr.has_rej]
    d = (trr.rec_dice - trr.base_dice).to_numpy()
    y = d if gain is None else (d > gain).astype(int)
    if gain is not None and len(np.unique(y)) < 2:
        return np.full(len(te), np.nan)
    m.fit(trr[FEATURES].to_numpy(float), y)
    p = np.full(len(te), np.nan)
    r = te.has_rej.to_numpy()
    if r.any():
        X = te.loc[r, FEATURES].to_numpy(float)
        p[r] = m.predict(X) if gain is None else m.predict_proba(X)[:, 1]
    return p


def crossfit(df, kind, gain):
    """Outer folds: train on the other folds; bar from inner 3-fold out-of-fold predictions on those folds."""
    prob, bar = pd.Series(np.nan, index=df.index), pd.Series(np.nan, index=df.index)
    chosen = {}
    rng = np.random.default_rng(RULE["seed"])
    for f in sorted(df.outer_fold.unique()):
        tr, te = df[df.outer_fold != f], df[df.outer_fold == f]
        inner = pd.Series(rng.integers(0, RULE["inner_folds"], len(tr)), index=tr.index)
        ip = pd.Series(np.nan, index=tr.index)
        for g in range(RULE["inner_folds"]):
            itr, ite = tr[inner != g], tr[inner == g]
            ip.loc[ite.index] = fit_predict(kind, gain, itr, ite)
        b = choose_bar(tr, ip.to_numpy(), REG_GRID if gain is None else BAR_GRID)
        chosen[int(f)] = float(b)
        prob.loc[te.index] = fit_predict(kind, gain, tr, te)
        bar.loc[te.index] = b
    return prob, bar, chosen


def boot(x, y, B, seed):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def build(s11c, tab, folds, js):
    """One row per patient: S11C metrics + features + target."""
    pp = pd.read_csv(s11c).set_index("cache_id")
    pp["outer_fold"] = folds.reindex(pp.index).to_numpy()
    if pp.outer_fold.isna().any():
        raise SystemExit(f"{int(pp.outer_fold.isna().sum())} patients have no outer fold in folds.csv")
    pp["outer_fold"] = pp.outer_fold.astype(int)
    cand = tab[tab.k >= 0].merge(js[["cache_id", "k", "score", "kept"]], on=["cache_id", "k"], how="left",
                                 validate="one_to_one")
    cand["kept"] = cand.kept.fillna(False).astype(bool)
    g = dict(list(cand.groupby("cache_id")))
    rows = []
    for cid, r in pp.iterrows():
        has = pd.notna(r.best_rej_k)
        f = patient_features(g[cid], int(r.best_rej_k)) if has else {k: np.nan for k in FEATURES}
        rows.append(dict(cache_id=cid, has_rej=bool(has), **f))
    df = pp.join(pd.DataFrame(rows).set_index("cache_id"))
    df["y"] = ((df.rec_dice - df.base_dice) > 0).astype(int).where(df.has_rej, 0)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s11c", default=str(ROOT / "outputs" / "s11c_recovery" / "per_patient.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(ROOT / "outputs" / "s3n_qc"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11d_selective_recovery"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(dict(rule=RULE, bar_grid=BAR_GRID, features=FEATURES),
                                                       indent=1))
    tab = pd.read_csv(Path(a.s3k) / "train_oof_table.csv")
    folds = pd.read_csv(Path(a.s3k) / "folds.csv").set_index("cache_id").outer_fold
    js = pd.read_csv(Path(a.s3n) / "jury_scores.csv")
    js = js[js.split == "train_oof"]
    df = build(a.s11c, tab, folds, js)
    print(f"S11D | {len(df)} patients, {int(df.has_rej.sum())} with a rejected blob, "
          f"{int(df.y.sum())} where adding it raises Dice", flush=True)

    base = outcome(df, np.full(len(df), np.nan), 9.0)
    res, saved, chosen_all = [dict(method="current jury", **summary(base, base))], {}, {}
    for name, (kind, gain) in VARIANTS.items():
        prob, bar, chosen = crossfit(df, kind, gain)
        o = outcome(df, np.where(prob >= bar, 1.0, 0.0), 0.5)      # per-patient bar of its own outer fold
        s = summary(o, base)
        md, lo, hi = boot(o.dice, base.dice, RULE["bootstrap"], RULE["seed"])
        res.append(dict(method=name, primary=name == RULE["primary"], dice_diff=md, ci_lo=lo, ci_hi=hi, **s))
        saved[name] = (prob, bar, o); chosen_all[name] = chosen
    pd.DataFrame(res).to_csv(out / "results.csv", index=False)
    prob, bar, o = saved[RULE["primary"]]
    pd.DataFrame(dict(outer_fold=df.outer_fold, has_rej=df.has_rej, y=df.y, prob=prob, bar=bar,
                      recovered=o.recovered, base_dice=df.base_dice, dice=o.dice)).to_csv(out / "oof_benefit.csv")
    p = [r for r in res if r["method"] == RULE["primary"]][0]
    passed = bool(p["fail01"] <= RULE["max_fail01"] and p["dice"] >= RULE["min_mean_dice"]
                  and p["fail05"] <= RULE["max_fail05"] and (p["precision"] >= RULE["min_precision"])
                  and p["new_fail01"] <= RULE["max_new_fail01"])
    auc = {}
    from sklearn.metrics import roc_auc_score
    for name, (pr, _, _) in saved.items():
        m = df.has_rej & pr.notna()
        auc[name] = float(roc_auc_score(df.y[m], pr[m])) if df.y[m].nunique() == 2 else None   # vs 1(dDice > 0)
    ver = dict(note="SegResNet train_oof; test not read", primary=RULE["primary"], chosen_bar_by_fold=chosen_all,
               benefit_auc=auc, current=res[0], primary_result=p, verdict="PASS" if passed else "FAIL")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))

    pd.set_option("display.width", 170)
    cols = ["method", "dice", "fail01", "fail05", "recovered", "precision", "benefit_precision", "rescued_fail01",
            "new_fail01", "added_false_ml_total", "hd95_mean", "hd95_median", "jaccard", "nsd"]
    print(pd.DataFrame(res)[cols].round(4).to_string(index=False))
    print(f"\nDice difference vs current (primary): {p['dice_diff']:+.4f} [{p['ci_lo']:+.4f}, {p['ci_hi']:+.4f}]")
    print(f"benefit AUC (out-of-fold): {auc} | bars by fold: {chosen_all}")
    print(f"verdict (primary {RULE['primary']} only; other rows are secondary): {ver['verdict']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
