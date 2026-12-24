"""S11M: measurement consistency audit (descriptive; no model is trained or run). Official test never read.

Why: the DC slides (E1b / S6e, from S5a) gave automatic T-stage accuracy 0.806 -> 0.819 after QC clicks; S11G gave
size-category accuracy 0.783 -> 0.798 on the same 1,080 SegResNet out-of-fold patients.
Suspected cause: two diameter definitions.
    largest   S5a: longest 3D (convex-hull Feret) diameter of the LARGEST component (>= 0.1 ml); empty -> T0.
              Used by S5a, S5d, S5m (nnInteractive), S6b, S6e (E1b), the reports. AJCC: size of the largest lesion.
    whole     S3v (s3u.diameter_mm): Feret diameter over ALL voxels of the mask, i.e. across separate lesions.
              Used by S11G for the automatic, Cn and expert masks (nnInteractive came from S5m = largest: mixed).
Steps
    1  parity: automatic (S3v B) and expert (E) volumes equal S5a's (same masks?)
    2  accuracy of size within 5 mm and category under each definition (and the two mixed ones)
    3  patients whose category verdict changes between definitions; how many are multifocal
    4  S11G recomputed with the largest-component definition everywhere (paper definition), same queues
    5  measurement oracle: the 108 patients where the one-click rescue gains most on category, then size
Outputs (<out>): parity.json, definitions.csv, disagreements.csv, s11g_largest_summary.csv,
                 s11g_largest_comparisons.csv, audit.json
Usage (server, cids env, after s11g)
    python -u scripts/s11m_measure_audit.py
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
import s11g_click_queues as G  # noqa: E402

CUTS = (20.0, 50.0)
SIZE_TOL, VOL_TOL = 5.0, 0.20


def category(d):
    """T1 <= 20, T2 <= 50, T3 > 50; NaN (empty mask) -> T0."""
    d = np.asarray(d, float)
    return np.where(np.isnan(d), "T0", np.where(d <= CUTS[0], "T1", np.where(d <= CUTS[1], "T2", "T3")))


def load(a):
    df, q = G.build(argparse.Namespace(s3v=a.s3v, s5m=a.s5m, queues=a.queues))
    m = pd.read_csv(a.s5a)
    m = m[m.split == "train_oof"] if "split" in m else m
    for name, tag in (("auto", "A"), ("expert", "X")):
        s = m[m["mask"] == name].drop_duplicates("cache_id").set_index("cache_id").reindex(df.index)
        if s.diameter_mm.isna().any():
            raise SystemExit(f"S5a has no '{name}' row for {int(s.diameter_mm.isna().sum())} patients")
        empty = (s.volume_ml <= 0) | (s.n_lesions == 0)
        df[f"{tag}_ml"], df[f"{tag}_n"] = s.volume_ml.astype(float), s.n_lesions.astype(int)
        df[f"{tag}_diam"] = s.diameter_mm.astype(float).where(~empty)
        if "t_stage" in s:
            df[f"{tag}_stage"] = s.t_stage
    for c in ("B_diam", "E_diam"):
        df[c] = df[c].where(df[c.replace("diam", "ml")] > 0)
    return df, q


def parity(df):
    out = {}
    for s3v, s5a, name in (("B_ml", "A_ml", "automatic"), ("E_ml", "X_ml", "expert")):
        d = (df[s3v] - df[s5a]).abs()
        out[name] = dict(max_abs_ml=float(d.max()), n_differ_gt_0_01ml=int((d > 0.01).sum()))
    if "A_stage" in df:
        mine = category(df.A_diam) == category(df.X_diam)
        theirs = (df.A_stage == df.X_stage).to_numpy()
        out["s5a_stage_reproduced"] = int((mine == theirs).sum())
    return out


def acc(pred_d, ref_d):
    size = (np.abs(np.asarray(pred_d, float) - np.asarray(ref_d, float)) <= SIZE_TOL)
    cat = category(pred_d) == category(ref_d)
    return size, cat


def definitions(df):
    rows, per = [], {}
    for name, p, r in (("largest (S5a / E1b / reports)", "A_diam", "X_diam"), ("whole (S3v / S11G)", "B_diam",
                                                                               "E_diam"),
                       ("mixed: automatic largest, expert whole", "A_diam", "E_diam"),
                       ("mixed: automatic whole, expert largest", "B_diam", "X_diam")):
        size, cat = acc(df[p], df[r])
        per[name] = cat
        rows.append(dict(definition=name, size_within_5mm=float(size.mean()), category_correct=float(cat.mean())))
    return pd.DataFrame(rows), per


def disagreements(df, per):
    lg, wh = per["largest (S5a / E1b / reports)"], per["whole (S3v / S11G)"]
    d = df.loc[lg != wh, ["A_n", "X_n", "A_diam", "B_diam", "X_diam", "E_diam"]].copy()
    d["largest_ok"], d["whole_ok"] = lg[lg != wh].astype(int), wh[lg != wh].astype(int)
    d["cat_largest_auto"], d["cat_whole_auto"] = category(d.A_diam), category(d.B_diam)
    d["cat_largest_expert"], d["cat_whole_expert"] = category(d.X_diam), category(d.E_diam)
    d["multifocal_any"] = ((d.A_n >= 2) | (d.X_n >= 2)).astype(int)
    gap = pd.DataFrame(dict(auto=(df.B_diam - df.A_diam), expert=(df.E_diam - df.X_diam)))
    summ = dict(n_changed=int(len(d)), largest_only_ok=int((d.largest_ok == 1).sum()),
                whole_only_ok=int((d.whole_ok == 1).sum()), changed_multifocal=int(d.multifocal_any.sum()),
                multifocal_auto=int((df.A_n >= 2).sum()), multifocal_expert=int((df.X_n >= 2).sum()),
                whole_minus_largest_mm={k: dict(median=float(v.median()), p90=float(v.quantile(0.9)),
                                                n_gt_1mm=int((v > 1).sum())) for k, v in gap.items()})
    return d, summ


def final_largest(df, sel):
    """Like G.final, but every diameter is largest-component (Cn is one component; S5m nnInteractive is largest)."""
    sel = np.asarray(sel, bool)
    cn, nn = sel & (df.choice == "cn").to_numpy(), sel & (df.choice == "nni").to_numpy()
    out = pd.DataFrame(index=df.index)
    out["dice"] = np.where(cn, df.Cn_dice, np.where(nn, df.nni_dice, df.B_dice))
    out["ml"] = np.where(cn, df.Cn_ml, np.where(nn, df.nni_ml, df.B_ml))
    out["diam"] = np.where(cn, df.Cn_diam, np.where(nn, df.nni_diam, df.A_diam))
    out.loc[out.ml <= 0, "diam"] = np.nan
    return out


def endpoints(f, df):
    size, cat = acc(f.diam, df.X_diam)
    vol = np.abs(f.ml - df.X_ml) / np.maximum(df.X_ml, 1e-6) <= VOL_TOL
    return pd.DataFrame(dict(dice=f.dice, fail01=(f.dice < 0.1).astype(int), fail05=(f.dice < 0.5).astype(int),
                             size_ok=size.astype(int), vol_ok=vol.astype(int), cat_ok=cat.astype(int)), index=f.index)


def measurement_oracle(df, n):
    none = endpoints(final_largest(df, np.zeros(len(df), bool)), df)
    allc = endpoints(final_largest(df, np.ones(len(df), bool)), df)
    e_none = np.abs(final_largest(df, np.zeros(len(df), bool)).diam - df.X_diam).fillna(1e3)
    e_all = np.abs(final_largest(df, np.ones(len(df), bool)).diam - df.X_diam).fillna(1e3)
    key = pd.DataFrame(dict(g=allc.cat_ok - none.cat_ok, s=e_none - e_all), index=df.index)
    order = key.sort_values(["g", "s"], ascending=False, kind="stable").index[:n]
    sel = df.index.isin(order)
    return sel, int((key.g > 0).sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3v", default=str(ROOT / "outputs" / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5m", default=str(ROOT / "outputs" / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers" / "measures.csv"))
    ap.add_argument("--queues", default=str(ROOT / "outputs" / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11m_measure_audit"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    df, q = load(a)
    N, n = len(df), int(q[G.ARMS[0]].sum())

    par = parity(df)
    (out / "parity.json").write_text(json.dumps(par, indent=1))
    defs, per = definitions(df)
    defs.to_csv(out / "definitions.csv", index=False)
    dis, dsum = disagreements(df, per)
    dis.to_csv(out / "disagreements.csv")

    eps, rows = {}, []
    def add(name, sel):
        ep = endpoints(final_largest(df, sel), df)
        eps[name] = ep
        rows.append(dict(arm=name, clicks=int(np.sum(sel)), mean_dice=float(ep.dice.mean()),
                         fail01=int(ep.fail01.sum()), fail05=int(ep.fail05.sum()), size_ok=float(ep.size_ok.mean()),
                         vol_ok=float(ep.vol_ok.mean()), cat_ok=float(ep.cat_ok.mean())))
    add("none", np.zeros(N, bool))
    for arm in [x for x in G.ARMS if x in q]:
        add(arm, q[arm].to_numpy() == 1)
    ora = np.zeros(N, bool); ora[np.argsort(df.B_dice.to_numpy(), kind="stable")[:n]] = True
    add("oracle (108 lowest Dice)", ora)
    msel, n_gain = measurement_oracle(df, n)
    add("measurement oracle", msel)
    add("everyone clicked", np.ones(N, bool))
    rng = np.random.default_rng(0)
    rr = []
    for _ in range(200):
        s = np.zeros(N, bool); s[rng.choice(N, n, replace=False)] = True
        ep = endpoints(final_largest(df, s), df)
        rr.append([ep.dice.mean(), ep.fail01.sum(), ep.fail05.sum(), ep.size_ok.mean(), ep.vol_ok.mean(),
                   ep.cat_ok.mean()])
    rr = np.mean(rr, 0)
    rows.append(dict(arm="random (mean of 200)", clicks=n, mean_dice=rr[0], fail01=rr[1], fail05=rr[2],
                     size_ok=rr[3], vol_ok=rr[4], cat_ok=rr[5]))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "s11g_largest_summary.csv", index=False)

    comp = []
    for x, y in (("none", "current"), ("current", "dual_max"), ("current", "D"), ("D", "dual_max")):
        if x in eps and y in eps:
            r = dict(comparison=f"{y} - {x}")
            for k, st in (("fail01", "sum"), ("size_ok", "mean"), ("vol_ok", "mean"), ("cat_ok", "mean")):
                r[f"{k}_diff"], r[f"{k}_lo"], r[f"{k}_hi"] = G.boot(eps[y][k], eps[x][k], 5000, 0, st)
            comp.append(r)
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "s11g_largest_comparisons.csv", index=False)
    (out / "audit.json").write_text(json.dumps(dict(n=N, queue=n, parity=par, disagreements=dsum,
                                                    patients_click_can_fix_category=n_gain), indent=1))

    pd.set_option("display.width", 180)
    print(f"S11M measurement audit (descriptive) | {N} patients | queue {n}\n")
    print("1 parity (S3v vs S5a masks):", json.dumps(par))
    print("\n2 accuracy of the AUTOMATIC mask under each diameter definition:")
    print(defs.round(4).to_string(index=False))
    print("\n3 category verdict changes between largest and whole:", json.dumps(dsum, indent=1))
    print("\n4 S11G recomputed with the largest-component definition (volume and Dice unchanged):")
    print(summ.round(4).to_string(index=False))
    print("\npaired differences [95% CI]:")
    print(comp.round(4).to_string(index=False))
    print(f"\n5 patients whose category a click could fix at all: {n_gain}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
