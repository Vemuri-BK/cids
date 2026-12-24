"""S12a (A5, descriptive): how well do the automatic measurements agree with the expert's? Pandas / CPU only.

Automatic = the frozen pipeline's mask (SegResNet + radiomics jury, B0_rad; S5a 'auto'). Development data only:
1,080 train out-of-fold patients (main) and 120 val (reported); official test never read.
Paper definitions (S11M): diameter = longest 3D (convex-hull Feret) diameter of the LARGEST component (S5a);
axial = longest in-plane diameter on the best axial slice (S6d report fields); volume = whole mask (ml);
size category T1 <= 20 mm < T2 <= 50 < T3, T0 = empty mask; lesions = components >= 0.1 ml.
Empty automatic masks are left out of the continuous agreement (counted) and kept in the category tables (T0).
Per quantity (3D diameter, axial diameter, volume, log volume):
    n, bias (auto - expert) with bootstrap CI, SD, Bland-Altman 95% limits, proportional bias (slope of the
    difference on the mean, bootstrap CI), median absolute error, within tolerance (5 mm / 20%), ICC(2,1)
    (absolute agreement) and Lin's CCC with bootstrap CI. Volume also as a ratio (geometric mean, limits).
Category: confusion matrix automatic vs expert (3D and axial), under- / over-staging counts.
Lesion count: confusion (0, 1, 2, 3+), exact agreement.
Bootstrap: 2000 patient resamples, seed 0.
Outputs (<out>): agreement.csv, category_confusion.csv, lesion_confusion.csv, staging_errors.csv,
                 bland_altman_<split>.png
Usage (server, cids env)
    python -u scripts/s12a_measure_agreement.py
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

B, SEED = 2000, 0
CATS = ["T0", "T1", "T2", "T3"]


def category(d):
    d = np.asarray(d, float)
    return np.where(np.isnan(d) | (d <= 0), "T0", np.where(d <= 20, "T1", np.where(d <= 50, "T2", "T3")))


def icc_21(a, b):
    """ICC(2,1), two-way random, absolute agreement, single rater (Shrout & Fleiss); as cids.radiomics.icc_21."""
    x = np.stack([np.asarray(a, float), np.asarray(b, float)], 1)
    n, k = x.shape
    gm = x.mean()
    msr = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def ccc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    cov = ((a - a.mean()) * (b - b.mean())).mean()
    return float(2 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def slope(a, b):
    d, m = a - b, (a + b) / 2
    return float(np.polyfit(m, d, 1)[0]) if np.ptp(m) > 0 else np.nan


def ci(fn, a, b, rng):
    idx = rng.integers(0, len(a), (B, len(a)))
    v = np.array([fn(a[i], b[i]) for i in idx])
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def agree(name, a, b, tol, rel, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    within = (np.abs(d) / np.maximum(b, 1e-6) <= tol) if rel else (np.abs(d) <= tol)
    r = dict(quantity=name, n=len(a), bias=float(d.mean()), sd=float(d.std(ddof=1)),
             loa_lo=float(d.mean() - 1.96 * d.std(ddof=1)), loa_hi=float(d.mean() + 1.96 * d.std(ddof=1)),
             median_abs_err=float(np.median(np.abs(d))), within_tol=float(within.mean()),
             prop_bias_slope=slope(a, b), icc21=icc_21(a, b), ccc=ccc(a, b))
    r["bias_lo"], r["bias_hi"] = ci(lambda x, y: float((x - y).mean()), a, b, rng)
    r["slope_lo"], r["slope_hi"] = ci(slope, a, b, rng)
    r["icc_lo"], r["icc_hi"] = ci(icc_21, a, b, rng)
    r["ccc_lo"], r["ccc_hi"] = ci(ccc, a, b, rng)
    return r


def table(a):
    m = pd.read_csv(a.s5a)
    m = m[m.split.isin(["train_oof", "val"])]
    e = m[m["mask"] == "expert"].set_index(["split", "cache_id"])
    au = m[m["mask"] == "auto"].set_index(["split", "cache_id"]).reindex(e.index)
    t = pd.DataFrame(index=e.index)
    t["e_d"], t["a_d"] = e.diameter_mm.astype(float), au.diameter_mm.astype(float)
    t["e_ml"], t["a_ml"] = e.volume_ml.astype(float), au.volume_ml.astype(float)
    t["e_n"], t["a_n"] = e.n_lesions.astype(int), au.n_lesions.astype(int)
    t["a_empty"] = (au.volume_ml <= 0) | (au.n_lesions == 0)
    rf = pd.read_csv(a.s6d)
    rf = rf[rf.split.isin(["train_oof", "val"])].drop_duplicates(["split", "cache_id"]).set_index(["split", "cache_id"])
    t["e_ax"], t["a_ax"] = rf.expert_axial_mm.reindex(t.index).astype(float), rf.auto_axial_mm.reindex(t.index).astype(float)
    if t[["e_d", "a_d", "e_ax"]].isna().any().any():
        raise SystemExit("S5a / S6d do not cover every development patient")
    t.loc[t.a_empty, ["a_d", "a_ax"]] = np.nan
    return t


def plot(t, split, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = t[~t.a_empty]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, (a_, b_, lab, log) in enumerate((("a_d", "e_d", "3D diameter (mm)", False),
                                            ("a_ml", "e_ml", "volume (log2 ratio)", True))):
        a, b = x[a_].to_numpy(float), x[b_].to_numpy(float)
        if log:
            d, m = np.log2(a / b), (np.log2(a) + np.log2(b)) / 2
            ax[k].set_xlabel("mean of log2 volumes")
        else:
            d, m = a - b, (a + b) / 2
            ax[k].set_xlabel("mean of automatic and expert (mm)")
        mu, sd = d.mean(), d.std(ddof=1)
        ax[k].scatter(m, d, s=5, alpha=0.4, color="#3b6ea5")
        for v, ls in ((mu, "-"), (mu - 1.96 * sd, "--"), (mu + 1.96 * sd, "--")):
            ax[k].axhline(v, color="#c0392b", ls=ls, lw=1)
        ax[k].axhline(0, color="grey", lw=0.6)
        ax[k].set_ylabel(f"automatic - expert, {lab}")
        ax[k].set_title(f"{split}: bias {mu:.2f}, limits [{mu - 1.96 * sd:.1f}, {mu + 1.96 * sd:.1f}]", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"bland_altman_{split}.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s5a", default=str(O / "s5a_answers" / "measures.csv"))
    ap.add_argument("--s6d", default=str(O / "s6d_synoptic_report" / "report_fields.csv"))
    ap.add_argument("--out", default=str(O / "s12a_measure_agreement"))
    ap.add_argument("--no_plot", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    t = table(a)
    rows, conf, lconf, stg = [], [], [], []
    for split, g in t.groupby(level="split"):
        rng = np.random.default_rng(SEED)
        ne = g[~g.a_empty]
        for name, ac, ec, tol, rel in (("3D diameter (mm)", "a_d", "e_d", 5.0, False),
                                       ("axial diameter (mm)", "a_ax", "e_ax", 5.0, False),
                                       ("volume (ml)", "a_ml", "e_ml", 0.20, True)):
            rows.append(dict(split=split, n_empty_auto=int(g.a_empty.sum()),
                             **agree(name, ne[ac].to_numpy(), ne[ec].to_numpy(), tol, rel, rng)))
        lr = np.log(ne.a_ml.to_numpy() / ne.e_ml.to_numpy())
        rows.append(dict(split=split, quantity="volume ratio (auto / expert)", n=len(lr),
                         bias=float(np.exp(lr.mean())), loa_lo=float(np.exp(lr.mean() - 1.96 * lr.std(ddof=1))),
                         loa_hi=float(np.exp(lr.mean() + 1.96 * lr.std(ddof=1))),
                         median_abs_err=float(np.median(np.abs(np.exp(lr) - 1)))))
        for ref, ac, ec in (("3D", "a_d", "e_d"), ("axial", "a_ax", "e_ax")):
            ca, ce = category(g[ac]), category(g[ec])
            cm = pd.crosstab(pd.Categorical(ce, CATS), pd.Categorical(ca, CATS), dropna=False)
            for i in CATS:
                for j in CATS:
                    conf.append(dict(split=split, reference=ref, expert=i, automatic=j, n=int(cm.loc[i, j])))
            ia, ie = np.array([CATS.index(c) for c in ca]), np.array([CATS.index(c) for c in ce])
            stg.append(dict(split=split, reference=ref, n=len(g), correct=int((ia == ie).sum()),
                            under=int((ia < ie).sum()), over=int((ia > ie).sum()), empty_T0=int((ia == 0).sum()),
                            T3_to_T2=int(((ie == 3) & (ia == 2)).sum()), T2_to_T1=int(((ie == 2) & (ia == 1)).sum()),
                            T2_to_T3=int(((ie == 2) & (ia == 3)).sum()), T1_to_T2=int(((ie == 1) & (ia == 2)).sum())))
        la, le = np.minimum(g.a_n, 3), np.minimum(g.e_n, 3)
        lc = pd.crosstab(pd.Categorical(le, [0, 1, 2, 3]), pd.Categorical(la, [0, 1, 2, 3]), dropna=False)
        for i in [0, 1, 2, 3]:
            for j in [0, 1, 2, 3]:
                lconf.append(dict(split=split, expert=i, automatic=j, n=int(lc.loc[i, j])))
        lconf.append(dict(split=split, expert="exact agreement", automatic="", n=float((la == le).mean())))
        if not a.no_plot:
            plot(g, split, out)
    ag = pd.DataFrame(rows)
    ag.to_csv(out / "agreement.csv", index=False)
    pd.DataFrame(conf).to_csv(out / "category_confusion.csv", index=False)
    pd.DataFrame(lconf).to_csv(out / "lesion_confusion.csv", index=False)
    st = pd.DataFrame(stg)
    st.to_csv(out / "staging_errors.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["split", "quantity", "n", "n_empty_auto", "bias", "bias_lo", "bias_hi", "loa_lo", "loa_hi",
            "median_abs_err", "within_tol", "prop_bias_slope", "slope_lo", "slope_hi", "icc21", "icc_lo", "icc_hi",
            "ccc", "ccc_lo", "ccc_hi"]
    print(f"S12a measurement agreement (A5, descriptive) | {len(t)} development patients\n")
    print(ag[[c for c in cols if c in ag]].round(3).to_string(index=False))
    print("\nsize category (rows expert, columns automatic):")
    c = pd.DataFrame(conf)
    for (s, r), g in c.groupby(["split", "reference"]):
        print(f"[{s} | {r}]\n" + g.pivot(index="expert", columns="automatic", values="n").reindex(CATS)[CATS]
              .to_string())
    print("\nstaging errors:\n" + st.to_string(index=False))
    l = pd.DataFrame(lconf)
    print("\nlesion count exact agreement:", json.dumps({s: float(g[g.expert == 'exact agreement'].n.iloc[0])
                                                       for s, g in l.groupby('split')}))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
