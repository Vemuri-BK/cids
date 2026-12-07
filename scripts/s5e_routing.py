"""S5e: help-type routing -- Version 1 QC decides WHO gets clinician help; a router decides WHICH help:
a one-click repair (fixes the target) or a caliper check (fixes the size). CPU only. Development data only.

Inputs: S5a measures.csv (expert, auto), S5d rescue_measures.csv (v1_rescue = Version 1 one-click repair),
        S3n QC risk (Version 1 QC, unchanged).
Router (fixed before analysis, uses automatic outputs only)
    caliper  if the automatic answer is fragile: |log(d_auto / c)| < TAU for a cut-off c in {20, 50} mm
    click    otherwise (incl. empty masks: a caliper cannot measure a tumour the mask has not found)
    TAU = 0.25 (about +-25% around a cut-off; set from the S5a diameter error ~9.5 mm at ~40 mm, before looking)
Policies at QC budget b (the top b by Version 1 QC get help)
    none | all_click (Version 1) | all_caliper | routed
Cost model (clinician seconds; reported, sensitivity in claims): click 5 s, caliper 30 s.

Frozen claims (routing_rule.json written before analysis; train OOF 1,080 decides; val reported)
    C8  at b = 10%: routed > all_click in T-stage accuracy (paired bootstrap 95% CI lower bound > 0)
    C9  at b = 10%: routed >= all_caliper - 0.005 in T-stage accuracy, with fewer clinician seconds (reported)
EXPLORATORY (added after C9, labelled as such): accuracy vs clinician MINUTES for each policy (1% budget steps), and
    the best policy at fixed time budgets -> equal_time.csv, minutes_curves.csv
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

TAU = 0.25
COST = dict(click=5.0, caliper=30.0)
POLICIES = ["none", "all_click", "all_caliper", "routed"]
RULE = dict(router=f"caliper if |log(d_auto / c)| < {TAU} for c in (20, 50) mm and the mask is not empty, else click",
            who="Version 1 QC (S3n risk_baseline, empty first), top b", cost_seconds=COST,
            C8="at b=10%: routed > all_click in T-stage accuracy (paired bootstrap CI lower bound > 0)",
            C9="at b=10%: routed >= all_caliper - 0.005 in T-stage accuracy, fewer clinician seconds (reported)",
            caliper="simulated: reviewed case gets the expert-mask T-stage (upper bound; reader variability ignored)",
            bootstrap=dict(n=5000, seed=0))


def route(diam_auto, empty, tau=TAU):
    d = np.maximum(np.asarray(diam_auto, float), 1e-3)
    near = (np.abs(np.log(d[:, None] / np.asarray(A.T_CUTS)[None, :])) < tau).any(1)
    return np.where(near & ~np.asarray(empty, bool), "caliper", "click")


def table(m5a, mres):
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id")
    au = m5a[m5a["mask"] == "auto"].set_index("cache_id").reindex(e.index)
    v1 = mres[mres["mask"] == "v1_rescue"].set_index("cache_id").reindex(e.index)
    t = pd.DataFrame(dict(t_expert=e.t_stage, ok_auto=(au.t_stage == e.t_stage),
                          ok_click=(v1.t_stage == e.t_stage).where(v1.t_stage.notna(), au.t_stage == e.t_stage),
                          ok_caliper=True, diam_auto=au.diameter_mm, empty=(au.volume_ml <= 0)), index=e.index)
    t["route"] = route(t.diam_auto, t.empty)
    return t


def policy_vec(t, order, n, pol):
    """Per-patient T-stage correctness and clinician seconds for one policy."""
    rev = pd.Series(False, index=t.index); rev[order[:n]] = True
    r = rev.to_numpy()
    act = np.full(len(t), "none", dtype=object)
    if pol == "all_click":
        act[r] = "click"
    elif pol == "all_caliper":
        act[r] = "caliper"
    elif pol == "routed":
        act[r] = t.route.to_numpy()[r]
    ok = np.where(act == "click", t.ok_click, np.where(act == "caliper", True, t.ok_auto)).astype(float)
    sec = np.where(act == "click", COST["click"], np.where(act == "caliper", COST["caliper"], 0.0))
    return ok, sec, act


def analyse(t, qc_csv, split, B):
    order = A.qc_order(qc_csv, t.index)
    rng = np.random.default_rng(B["seed"])
    rows = []
    for b in A.BUDGETS:
        n = int(np.ceil(b * len(t)))
        for pol in POLICIES:
            ok, sec, act = policy_vec(t, order, n, pol)
            rows.append(dict(split=split, policy=pol, budget=b, n_reviewed=n, t_stage_acc=ok.mean(),
                             clinician_min=sec.sum() / 60, n_click=int((act == "click").sum()),
                             n_caliper=int((act == "caliper").sum())))
    n10 = int(np.ceil(0.10 * len(t)))
    v = {p: policy_vec(t, order, n10, p) for p in POLICIES}
    idx = rng.integers(0, len(t), (B["n"], len(t)))
    def ci(x):
        bs = x[idx].mean(1); return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    d8 = v["routed"][0] - v["all_click"][0]
    d9 = v["routed"][0] - v["all_caliper"][0]
    claims = dict(C8=dict(diff=float(d8.mean()), ci95=ci(d8), holds=bool(ci(d8)[0] > 0)),
                  C9=dict(diff=float(d9.mean()), ci95=ci(d9),
                          seconds_routed=float(v["routed"][1].sum()), seconds_caliper=float(v["all_caliper"][1].sum()),
                          holds=bool(d9.mean() >= -0.005 and v["routed"][1].sum() < v["all_caliper"][1].sum())))
    return rows, claims


MINUTE_GRID = [2, 5, 10, 15, 20, 30, 45, 60, 90, 120]


def minutes_curve(t, order, pol, step=0.01):
    """(minutes, accuracy) as the QC budget grows in 1% steps (EXPLORATORY: equal-clinician-time view)."""
    pts = []
    for b in np.arange(0, 1.0 + 1e-9, step):
        ok, sec, _ = policy_vec(t, order, int(np.ceil(b * len(t))), pol)
        pts.append((float(sec.sum() / 60), float(ok.mean())))
    return pts


def acc_at_minutes(pts, minutes):
    """Best accuracy reachable without exceeding `minutes` of clinician time on this policy's curve."""
    ok = [a for m, a in pts if m <= minutes + 1e-9]
    return max(ok) if ok else np.nan


def equal_time(t, qc_csv, split):
    order = A.qc_order(qc_csv, t.index)
    curves = {p: minutes_curve(t, order, p) for p in ("all_click", "all_caliper", "routed")}
    rows = []
    for mnt in MINUTE_GRID:
        r = dict(split=split, minutes_per_1000_patients=round(mnt * 1000 / len(t), 1), minutes=mnt)
        for p, pts in curves.items():
            r[p] = acc_at_minutes(pts, mnt)
        r["best"] = max(("all_click", "all_caliper", "routed"), key=lambda p: (r[p] if np.isfinite(r[p]) else -1))
        rows.append(r)
    pts = [dict(split=split, policy=p, minutes=m, t_stage_acc=a) for p, c in curves.items() for m, a in c]
    return rows, pts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "routing_rule.json").exists():
        (out / "routing_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before analysis
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    allr, allc, eq_rows, eq_pts = [], {}, [], []
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        ms, mr = m5a[m5a.split == split], mres[mres.split == split]
        if not len(ms):
            continue
        t = table(ms, mr)
        r, c = analyse(t, qc, split, RULE["bootstrap"])
        allr += r; allc[split] = c
        et, pts = equal_time(t, qc, split)
        eq_rows += et; eq_pts += pts
        t.to_csv(out / f"routing_table_{split}.csv")
    cur = pd.DataFrame(allr)
    cur.to_csv(out / "routing_curves.csv", index=False)
    (out / "routing_claims.json").write_text(json.dumps(allc, indent=1, default=bool))
    pd.set_option("display.width", 220)
    print("T-stage accuracy (Version 1 QC picks who; policy picks which help):")
    print(cur.pivot_table(index=["split", "budget"], columns="policy", values="t_stage_acc").round(3).to_string())
    print("\nclinician minutes / actions at 10%:")
    print(cur[cur.budget == 0.10][["split", "policy", "t_stage_acc", "clinician_min", "n_click", "n_caliper"]]
          .round(3).to_string(index=False))
    print("\nclaims:", json.dumps(allc, indent=1, default=bool))
    eq = pd.DataFrame(eq_rows)
    eq.to_csv(out / "equal_time.csv", index=False)
    pd.DataFrame(eq_pts).to_csv(out / "minutes_curves.csv", index=False)
    print("\nEXPLORATORY -- best T-stage accuracy for the same clinician time (minutes for this split):")
    print(eq.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
