"""S12d (A2 + A4, descriptive): simple baselines for the two trained parts. CPU only. Official test never read.

1,080 SegResNet out-of-fold training patients (S3k candidates and outer folds).
A2  selection baselines on the same candidates (mean Dice, Dice < 0.1, Dice < 0.5; jury - baseline paired CI):
    keep_all, largest, rel20 (>= 20% of the largest), B0 (jury, 7 SegResNet clues), B0_rad (jury, 24 clues),
    perfect (from S5l, parity checked); NEW here:
    highest_prob   the candidate with the highest mean SegResNet probability
    prob_x_volume  the candidate with the highest mean probability x volume
    lr_finder      logistic regression on the 7 SegResNet clues, cross-fitted on the S3k outer folds
    lr_all         logistic regression on all 24 clues (same clues as the jury, linear model)
    (LR: standardised, C = 1, keep p >= 0.5; K = 1 -> keep; none >= 0.5 -> keep the highest; train medians fill gaps)
A4  QC baselines for choosing who gets the one click (empty masks first for every score):
    random (200 draws), low kept_prob_mean, low kept_prob_max, low margin_kept_min, high margin_drop_max,
    high n_cand, small log_kept_ml, current QC, D, dual_max (S11E.2 risks)
    at 5 / 10 / 20%: caught Dice < 0.1 / < 0.5, then after one click (5 mm rule: Cn, else saved nnInteractive,
    else automatic = pessimistic, counted) Dice < 0.1, mean Dice, harmful clicks (Dice drop > 0.05);
    AUROC for Dice < 0.1. dual_max - best simple score: paired bootstrap of the after-click Dice < 0.1 (10%).
    Entropy needs the probability maps and is not included here.
Bootstrap 5000, seed 0. Outputs (<out>): a2_selection.csv, a2_comparisons.csv, a4_qc.csv, a4_comparisons.csv
Usage (server, cids env)
    python -u scripts/s12d_baselines_qc.py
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

B, SEED = 5000, 0
BUDGETS = [0.05, 0.10, 0.20]
FINDER = ["rank", "n_cand", "log_seg_ml", "rel_size", "is_largest", "seg_prob_mean", "seg_prob_max"]
SIMPLE_QC = {"low kept_prob_mean": ("kept_prob_mean", -1), "low kept_prob_max": ("kept_prob_max", -1),
             "low margin_kept_min": ("margin_kept_min", -1), "high margin_drop_max": ("margin_drop_max", 1),
             "high n_cand": ("n_cand", 1), "small log_kept_ml": ("log_kept_ml", -1)}
LEARNED_QC = ["current", "D", "dual_max"]


def boot(x, y, stat="mean"):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(SEED).integers(0, len(d), (B, len(d)))
    bs = d[idx].sum(1) if stat == "sum" else d[idx].mean(1)
    pt = d.sum() if stat == "sum" else d.mean()
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def dice_of(g, keep, G):
    inter, size = g.inter_vox.to_numpy(float)[keep].sum(), g.size_vox.to_numpy(float)[keep].sum()
    return 0.0 if size + G == 0 else 2.0 * inter / (size + G)


def pick_one(g, score):
    keep = np.zeros(len(g), bool)
    keep[int(np.argmax(score))] = True
    return keep


def lr_scores(tab, cols, folds):
    """Cross-fitted LR probability per candidate (S3k outer folds)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t = tab[tab.k >= 0].copy()
    t["fold"] = t.cache_id.map(folds)
    if t.fold.isna().any():
        raise SystemExit("some candidates have no outer fold")
    y = (t.inter_vox > 0).astype(int).to_numpy()
    out = pd.Series(np.nan, index=t.index)
    for f in sorted(t.fold.unique()):
        tr, te = (t.fold != f).to_numpy(), (t.fold == f).to_numpy()
        X = t[cols].astype(float)
        med = X[tr].median()
        Xf = X.fillna(med).to_numpy()
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xf[tr], y[tr])
        out[t.index[te]] = m.predict_proba(Xf[te])[:, 1]
    return out


def a2(tab, s5l, folds, rad_cols):
    tab = tab.copy()
    tab["p_finder"] = lr_scores(tab, FINDER, folds)
    tab["p_all"] = lr_scores(tab, FINDER + rad_cols, folds)
    rows = {}
    for cid, g0 in tab.groupby("cache_id", sort=True):
        G = float(g0.gt_vox.iloc[0])
        g = g0[g0.k >= 0]
        r = {}
        if len(g) == 0:
            r = dict(highest_prob=0.0, prob_x_volume=0.0, lr_finder=0.0, lr_all=0.0)
        else:
            r["highest_prob"] = dice_of(g, pick_one(g, g.seg_prob_mean.to_numpy(float)), G)
            r["prob_x_volume"] = dice_of(g, pick_one(g, g.seg_prob_mean.to_numpy(float) * g.size_vox.to_numpy(float)), G)
            for name, col in (("lr_finder", "p_finder"), ("lr_all", "p_all")):
                p = g[col].to_numpy(float)
                keep = np.ones(len(g), bool) if len(g) == 1 else p >= 0.5
                if not keep.any():
                    keep = pick_one(g, p)
                r[name] = dice_of(g, keep, G)
        rows[cid] = r
    d = pd.DataFrame.from_dict(rows, orient="index")
    for arm in ("keep_all", "largest", "rel20", "B0", "B0_rad", "perfect"):
        d[arm] = s5l[f"{arm}_dice"].reindex(d.index).astype(float)
    if d.isna().any().any():
        raise SystemExit("A2: S5l does not cover every patient")
    order = ["keep_all", "largest", "rel20", "highest_prob", "prob_x_volume", "lr_finder", "B0", "lr_all", "B0_rad",
             "perfect"]
    summ = pd.DataFrame([dict(arm=a, mean_dice=d[a].mean(), fail01=int((d[a] < 0.1).sum()),
                              fail05=int((d[a] < 0.5).sum())) for a in order])
    comp = []
    for a in order:
        if a == "B0_rad":
            continue
        m = boot(d.B0_rad, d[a])
        f = boot((d.B0_rad < 0.1).astype(int), (d[a] < 0.1).astype(int), "sum")
        comp.append(dict(comparison=f"B0_rad - {a}", dice_diff=m[0], dice_lo=m[1], dice_hi=m[2], fail01_diff=f[0],
                         fail01_lo=f[1], fail01_hi=f[2]))
    return d, summ, pd.DataFrame(comp)


def review(risk, cid, frac):
    n = int(round(frac * len(risk)))
    order = np.lexsort((np.asarray(cid), -np.asarray(risk, float)))
    sel = np.zeros(len(risk), bool)
    sel[order[:n]] = True
    return sel


def after_click(df, sel):
    cn = sel & (df.cn_dist_mm <= 5.0).fillna(False).to_numpy()
    nn = sel & ~cn
    have = df.nni_dice.notna().to_numpy()
    d = np.where(cn, df.Cn_dice, np.where(nn & have, df.nni_dice, df.B_dice)).astype(float)
    return d, int((nn & ~have).sum())


def a4(rv, rk, oc, nni):
    from sklearn.metrics import roc_auc_score
    idx = rk.index
    df = oc.reindex(idx).copy()
    df["nni_dice"] = nni.dice.reindex(idx)
    rv = rv.reindex(idx)
    empty = (rv.is_empty == 1).to_numpy() if "is_empty" in rv else (df.B_dice.isna()).to_numpy()
    fail01, fail05 = (df.B_dice < 0.1).to_numpy(), (df.B_dice < 0.5).to_numpy()
    cid = idx.to_numpy()
    risks = {}
    for name, (col, sign) in SIMPLE_QC.items():
        r = sign * rv[col].astype(float).fillna(rv[col].median()).to_numpy()
        risks[name] = np.where(empty, np.inf, r)
    for name in LEARNED_QC:
        risks[name] = rk[name].astype(float).to_numpy()
    rows, d10 = [], {}
    for name, r in risks.items():
        auc = roc_auc_score(fail01, np.where(np.isinf(r), 1e9, r))
        for b in BUDGETS:
            sel = review(r, cid, b)
            d, miss = after_click(df, sel)
            if b == 0.10:
                d10[name] = d
            rows.append(dict(qc=name, budget=b, auroc_fail01=auc, caught_fail01=int((sel & fail01).sum()),
                             caught_fail05=int((sel & fail05).sum()), after_fail01=int((d < 0.1).sum()),
                             after_mean_dice=float(d.mean()), harmful=int((sel & (d < df.B_dice.to_numpy() - 0.05)).sum()),
                             nni_missing=miss))
    rng = np.random.default_rng(SEED)
    rr = {b: [] for b in BUDGETS}
    for _ in range(200):
        perm = rng.permutation(len(idx))
        for b in BUDGETS:
            n = int(round(b * len(idx)))
            sel = np.zeros(len(idx), bool); sel[perm[:n]] = True
            d, _ = after_click(df, sel)
            rr[b].append([(sel & fail01).sum(), (sel & fail05).sum(), (d < 0.1).sum(), d.mean()])
    for b in BUDGETS:
        m = np.mean(rr[b], 0)
        rows.append(dict(qc="random (mean of 200)", budget=b, auroc_fail01=0.5, caught_fail01=m[0], caught_fail05=m[1],
                         after_fail01=m[2], after_mean_dice=m[3]))
    tab = pd.DataFrame(rows)
    simple10 = tab[(tab.budget == 0.10) & tab.qc.isin(list(SIMPLE_QC))].sort_values(["after_fail01", "qc"])
    best = simple10.qc.iloc[0]
    comp = []
    for a, b_ in (("dual_max", best), ("current", best), ("dual_max", "current"), ("D", best)):
        f = boot((d10[a] < 0.1).astype(int), (d10[b_] < 0.1).astype(int), "sum")
        m = boot(d10[a], d10[b_])
        comp.append(dict(comparison=f"{a} - {b_} (10%)", after_fail01_diff=f[0], lo=f[1], hi=f[2],
                         after_dice_diff=m[0], dice_lo=m[1], dice_hi=m[2]))
    return tab, pd.DataFrame(comp), best


def main(argv=None):
    from cids.radiomics import RAD_CONTRAST, RAD_POS, RAD_SHAPE, RAD_TEXTURE
    import s3k_radiomics_matched as K
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--s5l", default=str(O / "s5l_feature_groups" / "per_patient_subsets.csv"))
    ap.add_argument("--s3n", default=str(O / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--risks", default=str(O / "s11e2_dual_qc" / "risks.csv"))
    ap.add_argument("--s3v", default=str(O / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5m", default=str(O / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--out", default=str(O / "s12d_baselines_qc"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    rad = list(RAD_SHAPE) + list(RAD_CONTRAST) + list(RAD_TEXTURE) + list(RAD_POS) + list(K.REL2)
    run(a, out, rad)


def run(a, out, rad_cols):
    s3k = Path(a.s3k).expanduser()
    tab = pd.read_csv(s3k / "train_oof_table.csv")
    folds = dict(pd.read_csv(s3k / "folds.csv").values)
    s5l = pd.read_csv(a.s5l)
    s5l = s5l[s5l.split == "train_oof"].set_index("cache_id")
    ref = pd.read_csv(s3k / "per_patient.csv")
    ref = ref[ref.split == "train_oof"].set_index("cache_id").B0_rad_dice
    if float((s5l.B0_rad_dice - ref.reindex(s5l.index)).abs().max()) > 1e-9:
        raise SystemExit("S5l B0_rad does not reproduce S3k")
    d, s2, c2 = a2(tab, s5l, folds, rad_cols)
    d.to_csv(out / "a2_per_patient.csv"); s2.to_csv(out / "a2_selection.csv", index=False)
    c2.to_csv(out / "a2_comparisons.csv", index=False)

    rv = pd.read_csv(a.s3n).drop_duplicates("cache_id").set_index("cache_id")
    rk = pd.read_csv(a.risks, index_col=0)
    oc = pd.read_csv(a.s3v)
    oc = oc[(oc.split == "train_oof") & (oc.click == "deep")].drop_duplicates("cache_id").set_index("cache_id")
    nni = pd.read_csv(a.s5m)
    nni = nni[(nni["mask"] == "nni_post1") & (nni.split == "train_oof")].drop_duplicates("cache_id").set_index("cache_id")
    t4, c4, best = a4(rv, rk, oc, nni)
    t4.to_csv(out / "a4_qc.csv", index=False); c4.to_csv(out / "a4_comparisons.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"S12d baselines (A2 selection, A4 QC; descriptive) | {len(d)} patients\n")
    print("A2 selection (same candidates):\n" + s2.round(4).to_string(index=False))
    print("\njury (B0_rad) - baseline, paired bootstrap 95% CI:\n" + c2.round(4).to_string(index=False))
    print("\nA4 QC: who gets the one click (empty masks first):")
    print(t4.round(4).to_string(index=False))
    print(f"\nbest simple QC score at 10% (fewest failures after the click): {best}")
    print(c4.round(4).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
