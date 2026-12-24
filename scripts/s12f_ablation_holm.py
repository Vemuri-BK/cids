"""S12f (A3 + A9): one ablation table with confidence intervals and Holm-adjusted p-values. Pandas / CPU only.

Reads saved per-patient outputs only (1,080 SegResNet out-of-fold training patients); nothing is refitted; official
test never read. Every comparison: paired patient bootstrap (5000, seed 0); two-sided bootstrap p-value
p = 2 x min(P(diff* <= 0), P(diff* >= 0)), floored at 1/5000 (percentile approximation); Holm within each family.
Families
    F1 jury vs selection baselines (mean Dice)            S12d a2_per_patient.csv
    F2 jury clue groups vs full jury (mean Dice)          S5l per_patient_subsets.csv (plus_ / minus_ groups, B0)
                                                          + S11F per_patient_subsets.csv (SegResNet-clue arms)
    F3 jury clue groups vs full jury (Dice < 0.1 count)   same arms as F2
    F4 QC variants vs current QC: Dice < 0.1 caught at 10% S11E.2 risks.csv + queues.csv
    F5 QC variants vs current QC: Dice < 0.1 left after one click (10%)   S11G per_patient.csv
Outputs (<out>): ablation_holm.csv, summary.json
Usage (server, cids env)
    python -u scripts/s12f_ablation_holm.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B, SEED, ALPHA = 5000, 0, 0.05


def boot(x, y, stat="mean"):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(SEED).integers(0, len(d), (B, len(d)))
    bs = d[idx].sum(1) if stat == "sum" else d[idx].mean(1)
    pt = d.sum() if stat == "sum" else d.mean()
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(min(max(p, 1 / B), 1.0))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def review(risk, cid, frac):
    n = int(round(frac * len(risk)))
    order = np.lexsort((np.asarray(cid), -np.asarray(risk, float)))
    sel = np.zeros(len(risk), bool)
    sel[order[:n]] = True
    return sel


def family(name, rows):
    if not rows:
        return []
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r.update(family=name, p_holm=float(a), holds_after_holm=bool(a < ALPHA))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--a2", default=str(O / "s12d_baselines_qc" / "a2_per_patient.csv"))
    ap.add_argument("--s5l", default=str(O / "s5l_feature_groups" / "per_patient_subsets.csv"))
    ap.add_argument("--s11f", default=str(O / "s11f_jury_clues" / "per_patient_subsets.csv"))
    ap.add_argument("--risks", default=str(O / "s11e2_dual_qc" / "risks.csv"))
    ap.add_argument("--queues", default=str(O / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--s11g", default=str(O / "s11g_click_queues" / "per_patient.csv"))
    ap.add_argument("--out", default=str(O / "s12f_ablation_holm"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    allrows = []

    # F1 jury vs selection baselines
    d = pd.read_csv(a.a2, index_col=0)
    rows = []
    for arm in [c for c in d.columns if c not in ("B0_rad", "perfect")]:
        pt, lo, hi, p = boot(d.B0_rad, d[arm])
        rows.append(dict(comparison=f"jury - {arm}", endpoint="mean Dice", diff=pt, lo=lo, hi=hi, p=p))
    allrows += family("F1 jury vs selection baselines", rows)

    # F2 / F3 clue groups
    s5l = pd.read_csv(a.s5l); s5l = s5l[s5l.split == "train_oof"].set_index("cache_id")
    f11 = pd.read_csv(a.s11f); f11 = f11[f11.split == "train_oof"].set_index("cache_id").reindex(s5l.index)
    ref = s5l.B0_rad_dice
    if float((f11.B0_rad_dice - ref).abs().max()) > 1e-9:
        raise SystemExit("S5l and S11F B0_rad differ (parity)")
    arms = {}
    for c in s5l.columns:
        if c.endswith("_dice") and (c.startswith("plus_") or c.startswith("minus_") or c == "B0_dice"):
            arms[f"S5l {c[:-5]}"] = s5l[c]
    for c in f11.columns:
        if c.endswith("_dice") and c not in ("B0_rad_dice", "B0_dice"):
            arms[f"S11F {c[:-5]}"] = f11[c]
    r2, r3 = [], []
    for n, x in arms.items():
        pt, lo, hi, p = boot(x, ref)
        r2.append(dict(comparison=f"{n} - jury", endpoint="mean Dice", diff=pt, lo=lo, hi=hi, p=p))
        pt, lo, hi, p = boot((x < 0.1).astype(int), (ref < 0.1).astype(int), "sum")
        r3.append(dict(comparison=f"{n} - jury", endpoint="Dice<0.1 count", diff=pt, lo=lo, hi=hi, p=p))
    allrows += family("F2 jury clue groups (Dice)", r2) + family("F3 jury clue groups (failures)", r3)

    # F4 QC caught at 10%
    rk = pd.read_csv(a.risks, index_col=0)
    q = pd.read_csv(a.queues, index_col=0).reindex(rk.index)
    y = rk.fail01.to_numpy() == 1
    cid = rk.index.to_numpy()
    cur = review(rk.current.to_numpy(float), cid, 0.10)
    if (cur != (q.current.to_numpy() == 1)).any():
        raise SystemExit("current queue parity failed")
    rows = []
    for arm in [c for c in ("A", "B", "C", "D", "dual_max", "dual_mean", "fuse_cur_D", "dual_split") if c in q]:
        sel = q[arm].to_numpy() == 1
        pt, lo, hi, p = boot((sel & y).astype(int), (cur & y).astype(int), "sum")
        rows.append(dict(comparison=f"{arm} - current", endpoint="Dice<0.1 caught at 10%", diff=pt, lo=lo, hi=hi, p=p))
    allrows += family("F4 QC caught (10%)", rows)

    # F5 after one click
    g = pd.read_csv(a.s11g, header=[0, 1], index_col=0)
    rows = []
    for arm in [c for c in ("D", "dual_max", "fuse_cur_D", "dual_split") if (c, "fail01") in g.columns]:
        pt, lo, hi, p = boot(g[(arm, "fail01")], g[("current", "fail01")], "sum")
        rows.append(dict(comparison=f"{arm} - current", endpoint="Dice<0.1 after one click", diff=pt, lo=lo, hi=hi, p=p))
    pt, lo, hi, p = boot(g[("current", "fail01")], g[("none", "fail01")], "sum")
    rows.append(dict(comparison="current - no click", endpoint="Dice<0.1 after one click", diff=pt, lo=lo, hi=hi, p=p))
    allrows += family("F5 QC after one click (10%)", rows)

    df = pd.DataFrame(allrows)[["family", "comparison", "endpoint", "diff", "lo", "hi", "p", "p_holm",
                                "holds_after_holm"]]
    df.to_csv(out / "ablation_holm.csv", index=False)
    summ = {f: dict(tests=int(len(g_)), raw_p_lt_05=int((g_.p < ALPHA).sum()), holm_holds=int(g_.holds_after_holm.sum()))
            for f, g_ in df.groupby("family", sort=False)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(f"S12f ablation + Holm (A3 + A9) | {len(d)} patients | bootstrap {B}\n")
    for f, g_ in df.groupby("family", sort=False):
        print(f"[{f}] {summ[f]}")
        print(g_.drop(columns="family").round(4).to_string(index=False), "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
