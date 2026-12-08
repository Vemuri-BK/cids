"""S5h: sensitivity of the help-type findings to the two simulation assumptions. CPU only. Development data only.

Assumption 1 -- the caliper is perfect (S5e/S5f use the expert-mask diameter).
    Here the radiologist's caliper = expert diameter + Gaussian reader error, SD in {3, 5} mm, 200 repeats
    (seeds 0..199). T-stage from the noisy diameter (AJCC cuts 20 / 50 mm). Per patient we use the expected
    correctness over the repeats (fraction of repeats in which the caliper stage equals the expert stage).
Assumption 2 -- a caliper costs 6x a click (5 s vs 30 s).
    Here the click stays 5 s and the caliper costs 5 x r s, r in {3, 6, 9, 12} (15 / 30 / 45 / 60 s).

Inputs (unchanged files): S5a measures.csv (expert, auto), S5d rescue_measures.csv (v1_rescue = Version 1 click),
    S3n QC review files (Version 1 QC decides who gets help, as in S5e).
Policies as in S5e (QC order, top n get help): all_click, all_caliper, routed (S5e router, TAU 0.25).

Frozen claims (sensitivity_rule.json written before anything is scored; train OOF 1,080 decides; val reported)
    S1  for reader SD 3 mm and 5 mm: caliper on the top 10% (all_caliper, b=10%) > clicking everyone
        (all_click, b=100%) in T-stage accuracy  (paired patient bootstrap 95% CI lower bound > 0)
    S2  for reader SD 3 mm and 5 mm: C8 still holds -- routed (b=10%) > all_click (b=10%)  (CI lower bound > 0)
    S3  for cost ratio 1:3, 1:6, 1:9, 1:12 (perfect caliper): at the clinician minutes of clicking everyone,
        caliper-first (all_caliper with as many patients as those minutes allow) > clicking everyone (CI > 0)
    S4  worst case together (SD 5 mm AND ratio 1:12): as S3
EXPLORATORY (labelled): the cost ratio at which S3 flips, for SD 0 / 3 / 5 mm (ratios 2..40);
    accuracy at equal minutes for every SD x ratio; P(size within 5 mm) for the noisy caliper.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5a_answers as A  # noqa: E402
import s5e_routing as R  # noqa: E402

CLICK_S = 5.0
SDS = [0.0, 3.0, 5.0]
RATIOS = [3, 6, 9, 12]
N_REPEATS = 200
SIZE_TOL_MM = 5.0
RULE = dict(
    caliper_noise=f"caliper diameter = expert diameter + N(0, SD^2), SD in (3, 5) mm, {N_REPEATS} repeats (seeds 0..{N_REPEATS - 1}); "
                  "per-patient expected correctness over repeats",
    cost=f"click {CLICK_S} s; caliper {CLICK_S} x r s, r in {RATIOS}",
    who="Version 1 QC (S3n risk_baseline, empty first), as S5e",
    S1="SD 3 and 5 mm: all_caliper at b=10% > all_click at b=100% in T-stage accuracy (paired bootstrap CI lower > 0)",
    S2="SD 3 and 5 mm: routed at b=10% > all_click at b=10% (C8 under reader noise; CI lower > 0)",
    S3="ratio 3, 6, 9, 12 (perfect caliper): at the minutes of clicking everyone, all_caliper > all_click b=100% (CI lower > 0)",
    S4="SD 5 mm and ratio 12 together: as S3",
    decides="train_oof (1,080); val reported", bootstrap=dict(n=5000, seed=0))


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def base_table(m5a, mres):
    """S5e table plus the expert diameter and stage."""
    t = R.table(m5a, mres)
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id").reindex(t.index)
    t["d_expert"] = e.diameter_mm.astype(float)
    t["ok_auto"] = t.ok_auto.astype(float); t["ok_click"] = t.ok_click.astype(float)
    return t


def stage_of(d):
    """AJCC size stage of diameters (mm): <= 20 T1, <= 50 T2, > 50 T3 (same cuts as S5a t_stage)."""
    return np.array(["T1", "T2", "T3"], dtype=object)[np.searchsorted(np.asarray(A.T_CUTS), np.asarray(d, float), side="left")]


def caliper_ok(d_expert, t_expert, sd, n_rep=N_REPEATS):
    """Expected T-stage correctness and size-within-5-mm of a noisy caliper, per patient (Monte Carlo)."""
    d = np.asarray(d_expert, float)
    te = np.asarray(t_expert, object)
    if sd <= 0:
        return np.ones(len(d)), np.ones(len(d))
    stage_ok, size_ok = np.zeros(len(d)), np.zeros(len(d))
    for s in range(n_rep):
        err = np.random.default_rng(s).normal(0.0, sd, len(d))
        dn = d + err
        stage_ok += stage_of(dn) == te
        size_ok += np.abs(err) <= SIZE_TOL_MM
    return stage_ok / n_rep, size_ok / n_rep


# ----------------------------------------------------------------------------------------------
# policies: per-patient expected correctness and seconds
# ----------------------------------------------------------------------------------------------
def actions(t, order, n, pol):
    rev = np.zeros(len(t), bool)
    pos = pd.Index(t.index).get_indexer(order[:n])
    rev[pos] = True
    act = np.full(len(t), "none", dtype=object)
    if pol == "all_click":
        act[rev] = "click"
    elif pol == "all_caliper":
        act[rev] = "caliper"
    elif pol == "routed":
        act[rev] = t.route.to_numpy()[rev]
    return act


def evaluate(t, ok_cal, act, caliper_s):
    ok = np.where(act == "click", t.ok_click, np.where(act == "caliper", ok_cal, t.ok_auto)).astype(float)
    sec = np.where(act == "click", CLICK_S, np.where(act == "caliper", caliper_s, 0.0))
    return ok, sec


def at_seconds(t, order, pol, ok_cal, caliper_s, budget_s):
    """Help as many QC-ordered patients as `budget_s` clinician seconds allow (patient steps)."""
    act_all = actions(t, order, len(t), pol)
    pos = pd.Index(t.index).get_indexer(order)
    cost = np.where(act_all[pos] == "click", CLICK_S, np.where(act_all[pos] == "caliper", caliper_s, 0.0))
    n = int(np.searchsorted(np.cumsum(cost), budget_s + 1e-9, side="right"))
    return evaluate(t, ok_cal, actions(t, order, n, pol), caliper_s) + (n,)


def paired(x, y, idx):
    d = np.asarray(x, float) - np.asarray(y, float)
    bs = d[idx].mean(1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return dict(acc_a=float(np.mean(x)), acc_b=float(np.mean(y)), diff=float(d.mean()), ci95=[lo, hi], holds=bool(lo > 0))


# ----------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------
def analyse(t, qc_csv, split, B=RULE["bootstrap"]):
    order = A.qc_order(qc_csv, t.index)
    N = len(t)
    n10 = int(np.ceil(0.10 * N))
    idx = np.random.default_rng(B["seed"]).integers(0, N, (B["n"], N))
    cal = {sd: caliper_ok(t.d_expert, t.t_expert, sd) for sd in SDS}
    click_all = evaluate(t, cal[0.0][0], actions(t, order, N, "all_click"), 30.0)[0]
    click_all_s = CLICK_S * N
    claims, noise_rows, cost_rows = {}, [], []

    for sd in SDS:                                                    # assumption 1: reader noise (30 s caliper)
        oc = cal[sd][0]
        v = {p: evaluate(t, oc, actions(t, order, n10, p), 30.0)[0] for p in ("all_click", "all_caliper", "routed")}
        noise_rows.append(dict(split=split, reader_sd_mm=sd, all_click_10=v["all_click"].mean(),
                               all_caliper_10=v["all_caliper"].mean(), routed_10=v["routed"].mean(),
                               all_click_100=click_all.mean(), auto=t.ok_auto.mean(),
                               caliper_stage_ok=float(oc.mean()), caliper_size_within_5mm=float(cal[sd][1].mean())))
        if sd > 0:
            claims[f"S1_sd{int(sd)}"] = paired(v["all_caliper"], click_all, idx)
            claims[f"S2_sd{int(sd)}"] = paired(v["routed"], v["all_click"], idx)

    for sd in SDS:                                                    # assumption 2: cost ratio (and together)
        for r in sorted(set(RATIOS) | set(range(2, 41))):
            cs = CLICK_S * r
            ok_c, sec_c, n_c = at_seconds(t, order, "all_caliper", cal[sd][0], cs, click_all_s)
            ok_r, sec_r, n_r = at_seconds(t, order, "routed", cal[sd][0], cs, click_all_s)
            res = paired(ok_c, click_all, idx)
            cost_rows.append(dict(split=split, reader_sd_mm=sd, ratio=r, caliper_s=cs, minutes=click_all_s / 60,
                                  all_click_100=click_all.mean(), caliper_first=ok_c.mean(), n_caliper=n_c,
                                  routed=ok_r.mean(), n_routed=n_r, diff=res["diff"], ci_lo=res["ci95"][0],
                                  ci_hi=res["ci95"][1], holds=res["holds"],
                                  preregistered=bool((sd == 0 and r in RATIOS) or (sd == 5 and r == 12))))
            if sd == 0 and r in RATIOS:
                claims[f"S3_ratio{r}"] = res
            if sd == 5 and r == 12:
                claims["S4_sd5_ratio12"] = res
    cost = pd.DataFrame(cost_rows)
    flip = {}
    for sd in SDS:                                                    # EXPLORATORY
        c = cost[cost.reader_sd_mm == sd].sort_values("ratio")
        bad = c[~c.holds]
        flip[f"sd{int(sd)}"] = dict(first_ratio_not_holding=(int(bad.ratio.iloc[0]) if len(bad) else None),
                                    first_ratio_caliper_not_better=(int(c[c["diff"] <= 0].ratio.iloc[0])
                                                                    if (c["diff"] <= 0).any() else None))
    return claims, pd.DataFrame(noise_rows), cost, flip


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "sensitivity_rule.json").exists():
        (out / "sensitivity_rule.json").write_text(json.dumps(RULE, indent=1))       # frozen before scoring
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    if (m5a.split == "test").any() or (mres.split == "test").any():
        m5a, mres = m5a[m5a.split != "test"], mres[mres.split != "test"]           # development data only
    allc, noise, cost = {}, [], []
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        ms, mr = m5a[m5a.split == split], mres[mres.split == split]
        if not len(ms):
            continue
        c, nz, cs, flip = analyse(base_table(ms, mr), qc, split)
        allc[split] = dict(claims=c, exploratory_flip=flip)
        noise.append(nz); cost.append(cs)
    noise, cost = pd.concat(noise, ignore_index=True), pd.concat(cost, ignore_index=True)
    noise.to_csv(out / "noise.csv", index=False)
    cost.to_csv(out / "cost_ratio.csv", index=False)
    (out / "sensitivity_claims.json").write_text(json.dumps(allc, indent=1, default=bool))
    pd.set_option("display.width", 220)
    print("Assumption 1 -- reader noise on the caliper (T-stage accuracy; caliper 30 s):")
    print(noise.round(3).to_string(index=False))
    print("\nAssumption 2 -- cost ratio, at the minutes of clicking everyone (pre-registered rows):")
    cols = ["split", "reader_sd_mm", "ratio", "caliper_s", "minutes", "all_click_100", "caliper_first", "n_caliper",
            "routed", "diff", "ci_lo", "ci_hi", "holds"]
    print(cost[cost.preregistered][cols].round(3).to_string(index=False))
    print("\nclaims:")
    for split, d in allc.items():
        for k, v in d["claims"].items():
            print(f"  {split:9s} {k:15s} diff {v['diff']:+.4f}  CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  "
                  f"{'HOLDS' if v['holds'] else 'FAILS'}")
        print(f"  {split:9s} EXPLORATORY flip points: {d['exploratory_flip']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
