"""S12b (A6, descriptive): does the pipeline work equally well across subgroups? Pandas / CPU only.

1,080 SegResNet out-of-fold training patients (val 120 is too small to split); official test never read.
Subgroups: source collection (DUKE, ISPY1, ISPY2, NACT), expert size category (T1 / T2 / T3, 3D, paper definition),
expert lesions (single / multifocal), automatic mask quality (jury Dice >= 0.5 / < 0.5; measurement only).
Per subgroup:
    selection   mean Dice of keep-all, largest blob, jury (B0_rad), perfect selection (S5l); jury - largest and
                jury - keep-all with paired bootstrap CI; jury Dice < 0.1 / < 0.5
    measurement 3D diameter bias and median absolute error, within 5 mm, size category correct (S5a)
    QC + click  jury complete failures caught by the 10% queue (current / dual_max, S11E.2) and complete failures
                left after one click (S11G: current / D / dual_max)
Bootstrap: 2000 patient resamples within the subgroup, seed 0. Subgroups with < 20 patients are flagged (small).
Outputs (<out>): subgroups.csv
Usage (server, cids env)
    python -u scripts/s12b_subgroups.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

B, SEED, SMALL = 2000, 0, 20


def category(d):
    d = np.asarray(d, float)
    return np.where(np.isnan(d) | (d <= 0), "T0", np.where(d <= 20, "T1", np.where(d <= 50, "T2", "T3")))


def boot_mean(d, rng):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan, np.nan
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def table(a):
    sp = pd.read_csv(a.splits).drop_duplicates("cache_id").set_index("cache_id")
    s5l = pd.read_csv(a.s5l)
    s5l = s5l[s5l.split == "train_oof"].set_index("cache_id")
    t = pd.DataFrame(index=s5l.index)
    for arm in ("keep_all", "largest", "B0_rad", "perfect"):
        t[arm] = s5l[f"{arm}_dice"].astype(float)
    t["collection"] = sp.collection.reindex(t.index)
    m = pd.read_csv(a.s5a)
    m = m[m.split == "train_oof"]
    e = m[m["mask"] == "expert"].drop_duplicates("cache_id").set_index("cache_id").reindex(t.index)
    au = m[m["mask"] == "auto"].drop_duplicates("cache_id").set_index("cache_id").reindex(t.index)
    t["e_d"], t["e_n"] = e.diameter_mm.astype(float), e.n_lesions.astype(int)
    t["a_d"] = au.diameter_mm.astype(float).where((au.volume_ml > 0) & (au.n_lesions > 0))
    q = pd.read_csv(a.queues, index_col=0).reindex(t.index)
    for c in ("current", "dual_max"):
        t[f"q_{c}"] = q[c].fillna(0).astype(int)
    g = pd.read_csv(a.s11g, header=[0, 1], index_col=0).reindex(t.index)
    for arm in ("none", "current", "D", "dual_max"):
        t[f"f01_{arm}"] = g[(arm, "fail01")].astype(float)
    if t[["B0_rad", "e_d", "f01_none", "collection"]].isna().any().any():
        raise SystemExit("inputs do not cover every training patient")
    if (t.f01_none != (t.B0_rad < 0.1)).any():
        raise SystemExit("S11G 'none' failures do not match the jury Dice (parity)")
    t["size_group"] = category(t.e_d)
    t["lesion_group"] = np.where(t.e_n >= 2, "multifocal", "single")
    t["quality_group"] = np.where(t.B0_rad >= 0.5, "jury Dice >= 0.5", "jury Dice < 0.5")
    return t


def summarise(name, level, g, rng):
    j = g.B0_rad.to_numpy()
    d1, d2 = j - g.largest.to_numpy(), j - g.keep_all.to_numpy()
    ne = g[g.a_d.notna()]
    err = (ne.a_d - ne.e_d).to_numpy()
    fail = g.B0_rad < 0.1
    c1, c2 = boot_mean(d1, rng), boot_mean(d2, rng)
    r = dict(group=name, level=level, n=len(g), small=int(len(g) < SMALL),
             keep_all=g.keep_all.mean(), largest=g.largest.mean(), jury=j.mean(), perfect=g.perfect.mean(),
             jury_minus_largest=d1.mean(), jml_lo=c1[0], jml_hi=c1[1],
             jury_minus_keepall=d2.mean(), jmk_lo=c2[0], jmk_hi=c2[1],
             fail01=int(fail.sum()), fail05=int((g.B0_rad < 0.5).sum()),
             diam_bias=float(err.mean()) if len(err) else np.nan,
             diam_median_abs=float(np.median(np.abs(err))) if len(err) else np.nan,
             within5=float((np.abs(g.a_d - g.e_d) <= 5).mean()),
             category_ok=float((category(g.a_d) == category(g.e_d)).mean()),
             qc_caught_current=int((fail & (g.q_current == 1)).sum()),
             qc_caught_dual=int((fail & (g.q_dual_max == 1)).sum()),
             left_after_click_current=int(g.f01_current.sum()), left_after_click_D=int(g.f01_D.sum()),
             left_after_click_dual=int(g.f01_dual_max.sum()))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s5l", default=str(O / "s5l_feature_groups" / "per_patient_subsets.csv"))
    ap.add_argument("--s5a", default=str(O / "s5a_answers" / "measures.csv"))
    ap.add_argument("--queues", default=str(O / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--s11g", default=str(O / "s11g_click_queues" / "per_patient.csv"))
    ap.add_argument("--out", default=str(O / "s12b_subgroups"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    t = table(a)
    rng = np.random.default_rng(SEED)
    rows = [summarise("all", "all", t, rng)]
    for col, name in (("collection", "source collection"), ("size_group", "expert size"),
                      ("lesion_group", "expert lesions"), ("quality_group", "mask quality")):
        for lev, g in t.groupby(col, sort=True):
            rows.append(summarise(name, lev, g, rng))
    df = pd.DataFrame(rows)
    df.to_csv(out / "subgroups.csv", index=False)
    pd.set_option("display.width", 240)
    print(f"S12b subgroups (A6, descriptive) | {len(t)} training out-of-fold patients\n")
    sel = ["group", "level", "n", "keep_all", "largest", "jury", "perfect", "jury_minus_largest", "jml_lo", "jml_hi",
           "jury_minus_keepall", "jmk_lo", "jmk_hi", "fail01", "fail05"]
    print("selection (mean Dice; paired bootstrap 95% CI):")
    print(df[sel].round(3).to_string(index=False))
    mea = ["group", "level", "n", "diam_bias", "diam_median_abs", "within5", "category_ok"]
    print("\nmeasurement (3D diameter, automatic jury mask):")
    print(df[mea].round(3).to_string(index=False))
    qc = ["group", "level", "n", "fail01", "qc_caught_current", "qc_caught_dual", "left_after_click_current",
          "left_after_click_D", "left_after_click_dual"]
    print("\nQC + one click (complete failures, Dice < 0.1):")
    print(df[qc].to_string(index=False))
    if df.small.any():
        print("\nsmall subgroups (< 20 patients):", ", ".join(f"{r.group}={r.level}" for r in df[df.small == 1].itertuples()))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
