"""S11G (EXPLORATORY): does a better QC queue give better FINAL masks and measurements after one click?

For each 10% queue saved by S11E.2 (current QC, D, dual_max, fuse_cur_D, dual_split), every patient in the queue gets
the existing one-click rescue (5 mm rule, E1a): the simulated deep click (S3v) lands within 5 mm of a SegResNet
candidate -> that blob (Cn); otherwise -> frozen nnInteractive, one positive point on post-contrast (S5m nni_post1).
Everyone else keeps the automatic jury mask. Results over ALL 1,080 SegResNet out-of-fold training patients.
No new model is run: S3v outcomes hold the automatic (B) and Cn masks' Dice / volume / diameter for every patient,
S5m holds nnInteractive for the patients that need it (the script stops if one is missing). Official test never read.
References: no click; random 10% queue (200 draws, mean); oracle queue = the 108 lowest automatic Dice (ceiling).
Endpoints: mean Dice, Dice < 0.1, Dice < 0.5; size within 5 mm, volume within 20%, size category (T1 <= 20 mm,
T2 <= 50, T3 > 50) equal to the expert mask's (empty mask -> wrong). Diameters: S3v measurement for the automatic / Cn
masks and the expert; S5m measurement for nnInteractive (same 3D diameter definition; parity not re-checked here).
Pre-registered rule (decision_rule.json before any S11G metric; exploratory because dual_max is):
    PASS if final Dice < 0.1 (dual_max) <= final Dice < 0.1 (current) - 3, paired bootstrap 95% CI upper bound of the
         difference < 0, and mean Dice (dual_max) >= mean Dice (current)
Outputs (<out>): decision_rule.json, per_patient.csv, summary.csv, comparisons.csv, verdict.json
Usage (server, cids env, after s11e2)
    python -u scripts/s11g_click_queues.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D_MM = 5.0
ARMS = ["current", "D", "dual_max", "fuse_cur_D", "dual_split"]
RULE = dict(primary="dual_max", reference="current", min_fewer_fail01=3, ci_hi_lt=0.0, bootstrap=5000, seed=0,
            random_draws=200, label="EXPLORATORY", note="pre-registered 24 Dec 2026 before any S11G metric")


def category(d):
    d = np.asarray(d, float)
    return np.where(np.isnan(d), "none", np.where(d <= 20, "T1", np.where(d <= 50, "T2", "T3")))


def rescue_choice(dist):
    dist = np.asarray(dist, float)
    return np.where(np.isfinite(dist) & (dist <= D_MM), "cn", "nni")


def final(df, sel):
    """Per-patient final Dice / ml / diameter: queue members get the rescue, others the automatic mask."""
    sel = np.asarray(sel, bool)
    use_cn, use_nni = sel & (df.choice == "cn").to_numpy(), sel & (df.choice == "nni").to_numpy()
    out = pd.DataFrame(index=df.index)
    for q in ("dice", "ml", "diam"):
        out[q] = np.where(use_cn, df[f"Cn_{q}"], np.where(use_nni, df[f"nni_{q}"], df[f"B_{q}"]))
    out.loc[out.ml <= 0, "diam"] = np.nan                     # empty mask: no diameter (S5m stores 0.0)
    out["clicked"] = sel.astype(int)
    return out


def endpoints(f, e):
    size_ok = (f.diam - e.E_diam).abs() <= 5.0
    vol_ok = (f.ml - e.E_ml).abs() / np.maximum(e.E_ml, 1e-6) <= 0.20
    cat_ok = category(f.diam) == category(e.E_diam)
    return pd.DataFrame(dict(dice=f.dice, fail01=(f.dice < 0.1).astype(int), fail05=(f.dice < 0.5).astype(int),
                             size_ok=size_ok.fillna(False).astype(int), vol_ok=vol_ok.fillna(False).astype(int),
                             cat_ok=cat_ok.astype(int)), index=f.index)


def summarise(name, ep, clicked):
    return dict(arm=name, clicks=int(clicked), mean_dice=float(ep.dice.mean()), fail01=int(ep.fail01.sum()),
                fail05=int(ep.fail05.sum()), size_ok=float(ep.size_ok.mean()), vol_ok=float(ep.vol_ok.mean()),
                cat_ok=float(ep.cat_ok.mean()))


def boot(x, y, B, seed, stat="mean"):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].sum(1) if stat == "sum" else d[idx].mean(1)
    pt = d.sum() if stat == "sum" else d.mean()
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def build(a):
    oc = pd.read_csv(a.s3v)
    oc = oc[(oc.split == "train_oof") & (oc.click == "deep")].drop_duplicates("cache_id").set_index("cache_id")
    q = pd.read_csv(a.queues, index_col=0)
    if set(q.index) - set(oc.index):
        raise SystemExit(f"{len(set(q.index) - set(oc.index))} queue patients have no S3v outcome")
    df = oc.reindex(q.index)
    df["choice"] = rescue_choice(df.cn_dist_mm)
    nni = pd.read_csv(a.s5m)
    nni = nni[(nni["mask"] == "nni_post1") & (nni.split == "train_oof")].drop_duplicates("cache_id").set_index("cache_id")
    vol = "volume_ml" if "volume_ml" in nni else "ml"
    dia = "diameter_mm" if "diameter_mm" in nni else "diam"
    df["nni_dice"] = nni.dice.reindex(df.index)
    df["nni_ml"], df["nni_diam"] = nni[vol].reindex(df.index), nni[dia].reindex(df.index)
    need = set()
    for arm in ARMS:
        if arm in q:
            need |= set(df.index[(q[arm] == 1) & (df.choice == "nni")])
    miss = sorted(c for c in need if pd.isna(df.loc[c, "nni_dice"]))
    if miss:
        raise SystemExit(f"{len(miss)} queue patients need nnInteractive but have no saved mask: {miss[:5]}")
    return df, q


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3v", default=str(ROOT / "outputs" / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5m", default=str(ROOT / "outputs" / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--queues", default=str(ROOT / "outputs" / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11g_click_queues"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(dict(rule=RULE, arms=ARMS, d_mm=D_MM), indent=1))
    df, q = build(a)
    N, n = len(df), int(q[ARMS[0]].sum())
    e = df[["E_ml", "E_diam"]]

    eps, rows = {}, []
    none = endpoints(final(df, np.zeros(N, bool)), e)
    eps["none"] = none; rows.append(summarise("no click", none, 0))
    for arm in [x for x in ARMS if x in q]:
        sel = q[arm].to_numpy() == 1
        ep = endpoints(final(df, sel), e)
        eps[arm] = ep
        r = summarise(arm, ep, sel.sum())
        r["nni_share"] = float(((df.choice == "nni").to_numpy() & sel).sum() / max(sel.sum(), 1))
        rows.append(r)
    ora = np.zeros(N, bool); ora[np.argsort(df.B_dice.to_numpy(), kind="stable")[:n]] = True
    eps["oracle"] = endpoints(final(df, ora), e); rows.append(summarise("oracle (108 lowest Dice)", eps["oracle"], n))
    rng = np.random.default_rng(RULE["seed"])
    rr = []
    for _ in range(RULE["random_draws"]):
        sel = np.zeros(N, bool); sel[rng.choice(N, n, replace=False)] = True
        rr.append(summarise("random", endpoints(final(df, sel), e), n))
    rnd = pd.DataFrame(rr)
    rows.append(dict(arm="random (mean of 200)", clicks=n, **{k: float(rnd[k].mean()) for k in
                                                          ("mean_dice", "fail01", "fail05", "size_ok", "vol_ok",
                                                           "cat_ok")}))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    pd.concat({k: v for k, v in eps.items()}, axis=1).to_csv(out / "per_patient.csv")

    B, S = RULE["bootstrap"], RULE["seed"]
    comp = []
    for x, y in [("current", "dual_max"), ("current", "D"), ("current", "fuse_cur_D"), ("D", "dual_max"),
                 ("none", "current"), ("none", "dual_max")]:
        if x not in eps or y not in eps:
            continue
        r = dict(comparison=f"{y} - {x}")
        for k, st in (("dice", "mean"), ("fail01", "sum"), ("fail05", "sum"), ("size_ok", "mean"),
                      ("vol_ok", "mean"), ("cat_ok", "mean")):
            pt, lo, hi = boot(eps[y][k], eps[x][k], B, S, st)
            r[f"{k}_diff"], r[f"{k}_lo"], r[f"{k}_hi"] = pt, lo, hi
        comp.append(r)
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "comparisons.csv", index=False)

    c = comp.set_index("comparison").loc[f"{RULE['primary']} - {RULE['reference']}"]
    passed = bool(c.fail01_diff <= -RULE["min_fewer_fail01"] and c.fail01_hi < RULE["ci_hi_lt"]
                  and c.dice_diff >= 0)
    ver = dict(label=RULE["label"], n=N, queue=n, primary_vs_current=c.to_dict(),
               verdict="PASS" if passed else "FAIL")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))

    pd.set_option("display.width", 180)
    print(f"S11G (exploratory) | {N} patients | 10% queue = {n} one-click rescues (5 mm rule)\n")
    print(summ.round(4).to_string(index=False))
    cols = ["comparison", "dice_diff", "dice_lo", "dice_hi", "fail01_diff", "fail01_lo", "fail01_hi",
            "fail05_diff", "cat_ok_diff", "size_ok_diff", "vol_ok_diff"]
    print("\npaired differences [95% CI] (fail counts = patients; others = mean over 1,080):")
    print(comp[cols].round(4).to_string(index=False))
    print(f"\nverdict (primary {RULE['primary']} vs {RULE['reference']}, exploratory): {ver['verdict']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
