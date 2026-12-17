"""S6e (E1b, part A): value-of-information routing + split-conformal diameter intervals. CPU, development only.

Question (novelty claim: question-aware help under a clinician-time budget). E7 showed that the fixed router
(caliper if |log(d_auto / c)| < 0.25 for c in {20, 50} mm) is no better than clicks with a realistic caliper, and E6a
showed it flags 46% of patients. Here help is allocated from calibrated, patient-level estimates instead.

Outcomes (as E7, reference R3D = expert 3D diameter / stage; realistic caliper = expert best-axial-slice diameter
+ N(0, 3^2) mm, 200 repeats; click = Version 1 rescue (S5d), else automatic): per patient, T-stage correct and
All-Fields-Correct for none / click / caliper.
Expected value of each action (cross-fitted on the S3k outer folds; val from a model fitted on all train)
    HistGradientBoostingRegressor(max_iter 200, max_depth 3, learning_rate 0.05, min_samples_leaf 20, seed 0)
    features: the 7 Version 1 QC features + QC risk, automatic 3D and axial diameter (log) and their |log(d/c)|
              distances to 20 / 50 mm, automatic volume, lesion count, empty mask
    targets:  stage and All-Fields correctness after none / click / caliper
Policies at the same clinician seconds S (S = seconds of 'QC clicks on 10%': ceil(0.1 N) x 5 s)
    qc_click, qc_caliper, old_router (S5e rule), conformal_router (caliper if 20 or 50 mm lies in the patient's 90%
    3D interval, else click) -- all in the same Version 1 QC order, filled greedily up to S;
    voi_stage: per patient the action with the larger predicted stage gain per second; patients ranked by it; no
               help if the predicted gain <= 0;  voi_u: the same with utility = 0.5 stage + 0.5 All-Fields;
    random_click (mean of 200 orders), none.
Split-conformal intervals (alpha 0.10), separately for the 3D and the axial diameter:
    sigma(x) = cross-fitted regressor of |d_expert - d_auto| (floor 1 mm); score = |d_expert - d_auto| / sigma;
    train patients: q from the OOF scores of the OTHER folds (cross-conformal); val: q from all train OOF scores.
    Interval d_auto +- q sigma. Matched-plane, caliper-only comparison of the conformal rule and the old rule
    (3D under R3D, axial under R2D), same QC order, isolates the effect of the interval.

Frozen claims (voi_rule.json written before anything is scored; train OOF decides, val reported;
paired patient bootstrap n 5000, seed 0)
    V1  voi_stage vs qc_click at S: T-stage accuracy, CI lower bound > 0
    V2  voi_u: point estimate of T-stage AND of All-Fields-Correct each >= the best of qc_click / qc_caliper /
        old_router at S minus 0.005
    V3  val empirical coverage of the 90% 3D interval in [0.85, 0.95] (axial reported alongside); mean widths
    V4  descriptive: share flagged by the conformal rule vs the old rule; conformal_router vs old_router (paired)
Usage (vlm env; needs S5a, S5d, S6b diameters, S6d report_fields, S3n review files, S3k folds)
    python -u scripts/s6e_voi_conformal.py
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
import s6b_caliper_realism as C  # noqa: E402

QC_FEATS = ["kept_prob_mean", "kept_prob_max", "margin_kept_min", "margin_drop_max", "n_cand", "n_kept",
            "log_kept_ml", "risk_baseline"]
ALPHA = 0.10
CAL_SD = 3.0
CLICK_S, CALIPER_S = 5.0, 30.0
BUDGET_FRAC = 0.10
CURVE_MULT = [0.5, 1, 2, 4, 8]
HGB = dict(max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=0)
TARGETS = ["st_auto", "st_click", "st_cal", "all_auto", "all_click", "all_cal"]
RULE = dict(
    outcomes="R3D; realistic caliper = expert best-axial-slice diameter + N(0, 3^2) mm (E7); click = S5d v1_rescue",
    model=f"HistGradientBoostingRegressor {HGB}, cross-fitted on S3k outer folds; val from all-train fit",
    features=QC_FEATS + ["log_d3d", "dist20_3d", "dist50_3d", "log_dax", "dist20_ax", "dist50_ax", "auto_ml",
                         "auto_lesions", "empty"],
    budget=f"S = ceil({BUDGET_FRAC} N) x {CLICK_S} s (QC clicks on 10%); policies filled greedily up to S",
    conformal=f"split-conformal alpha {ALPHA}, normalised by a cross-fitted |error| regressor (floor 1 mm); "
              "3D and axial separately; train: cross-conformal (q from other folds); val: q from all train",
    V1="train OOF: stage(voi_stage) - stage(qc_click) at S, paired bootstrap 95% CI lower bound > 0",
    V2="train OOF: voi_u point estimates of stage AND All-Fields each >= max(qc_click, qc_caliper, old_router) - 0.005",
    V3="val coverage of the 90% 3D interval in [0.85, 0.95]; axial and widths reported",
    V4="descriptive: share flagged (conformal vs old rule); conformal_router vs old_router at S (paired)",
    bootstrap=dict(n=5000, seed=0), data="train OOF decides; val reported; test never read")


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def build_table(m5a, mres, dia, rf, rv):
    """Per patient: outcomes (none / click / caliper), diameters and features. Index = cache_id."""
    t = C.outcome_table(m5a, mres, dia, "R3D")
    s = int(CAL_SD)
    t = t.rename(columns={f"st_cal{s}": "st_cal", f"all_cal{s}": "all_cal"})
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id").reindex(t.index)
    au = m5a[m5a["mask"] == "auto"].set_index("cache_id").reindex(t.index)
    d = dia.set_index("cache_id").reindex(t.index)
    f = rf.set_index("cache_id").reindex(t.index)
    v = rv.set_index("cache_id").reindex(t.index)
    if f.auto_axial_mm.isna().any() or v.risk_baseline.isna().any():
        raise SystemExit("report_fields / QC review files do not cover every patient")
    t["d_expert3d"], t["d_expert_ax"] = e.diameter_mm.astype(float), d.d_axial.astype(float)
    t["d_auto3d"], t["d_auto_ax"] = au.diameter_mm.astype(float), f.auto_axial_mm.astype(float)
    for c in QC_FEATS:
        t[c] = v[c].astype(float)
    t["is_empty_qc"] = v.is_empty.astype(float) if "is_empty" in v else t["empty"].astype(float)
    for tag, col in (("3d", "d_auto3d"), ("ax", "d_auto_ax")):
        x = np.maximum(t[col].to_numpy(float), 1.0)
        t[f"log_d{tag}" if tag == "3d" else "log_dax"] = np.log(x)
        t[f"dist20_{tag}"], t[f"dist50_{tag}"] = np.abs(np.log(x / 20)), np.abs(np.log(x / 50))
    t["auto_ml"], t["auto_lesions"] = au.volume_ml.astype(float), au.n_lesions.astype(float)
    t["empty"] = t["empty"].astype(float)
    # matched-plane (axial, reference R2D) caliper-only outcomes
    ref_ax = C.stage_of(t.d_expert_ax)
    st_auto_ax = np.where(t["empty"].astype(bool), "T0", C.stage_of(t.d_auto_ax))
    t["st_auto_ax"] = (st_auto_ax == ref_ax).astype(float)
    ok = np.zeros(len(t))
    for r in range(C.N_REPEATS):
        err = np.random.default_rng(r).normal(0.0, CAL_SD, len(t))
        ok += C.stage_of(t.d_expert_ax.to_numpy(float) + err) == ref_ax
    t["st_cal_ax"] = ok / C.N_REPEATS
    return t


FEATURES = RULE["features"]


def crossfit(t, cols, target, folds, fit_all=None):
    """OOF predictions on train (folds: cid -> fold); if fit_all is a table, predictions for it from all-train."""
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    X, y = t[cols].to_numpy(float), t[target].to_numpy(float)
    f = t.index.map(folds).to_numpy()
    pred = np.full(len(t), np.nan)
    for k in np.unique(f):
        tr, te = f != k, f == k
        pred[te] = H(**HGB).fit(X[tr], y[tr]).predict(X[te])
    other = None
    if fit_all is not None:
        other = H(**HGB).fit(X, y).predict(fit_all[cols].to_numpy(float))
    return pred, other


def conformal(tr, va, folds, d_auto, d_true):
    """Normalised split-conformal 90% intervals for train (cross-conformal) and val. Returns dict of arrays."""
    tr = tr.assign(_err=(tr[d_true] - tr[d_auto]).abs())
    va = va.assign(_err=(va[d_true] - va[d_auto]).abs())
    sig_tr, sig_va = crossfit(tr, FEATURES, "_err", folds, va)
    sig_tr, sig_va = np.maximum(sig_tr, 1.0), np.maximum(sig_va, 1.0)
    s_tr = tr._err.to_numpy(float) / sig_tr
    f = tr.index.map(folds).to_numpy()

    def qhat(scores):
        n = len(scores)
        return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher"))
    q_tr = np.array([qhat(s_tr[f != k]) for k in f])
    q_va = qhat(s_tr)
    out = {}
    for name, d, sig, q in (("train_oof", tr, sig_tr, q_tr), ("val", va, sig_va, q_va)):
        lo = np.maximum(d[d_auto].to_numpy(float) - q * sig, 0.0)
        hi = d[d_auto].to_numpy(float) + q * sig
        inside = (d[d_true].to_numpy(float) >= lo) & (d[d_true].to_numpy(float) <= hi)
        crosses = ((lo <= 20) & (hi >= 20)) | ((lo <= 50) & (hi >= 50))
        out[name] = dict(lo=lo, hi=hi, inside=inside, crosses=crosses & ~d["empty"].astype(bool).to_numpy())
    return out, q_va


# ----------------------------------------------------------------------------------------------
# policies
# ----------------------------------------------------------------------------------------------
def outcome(t, act, q="st"):
    v = np.where(act == "click", t[f"{q}_click"], np.where(act == "caliper", t[f"{q}_cal"], t[f"{q}_auto"]))
    return v.astype(float)


def fill(order_pos, actions, seconds):
    """Walk patients in order, give each its action if it still fits in the budget (greedy fill)."""
    act = np.full(len(actions), "none", dtype=object)
    left = seconds
    for i in order_pos:
        a = actions[i]
        if a == "none":
            continue
        c = CLICK_S if a == "click" else CALIPER_S
        if c <= left + 1e-9:
            act[i] = a; left -= c
    return act


def voi_actions(g_click, g_cal):
    """Per patient: best action by gain per second (none if no positive gain) and its ratio."""
    r_click, r_cal = g_click / CLICK_S, g_cal / CALIPER_S
    best = np.where(r_cal > r_click, "caliper", "click").astype(object)
    ratio = np.maximum(r_click, r_cal)
    best[ratio <= 0] = "none"
    return best, ratio


def policies(t, qc_pos, pred, flags, seconds, n_random=200):
    acts = {}
    n = len(t)
    acts["none"] = np.full(n, "none", dtype=object)
    acts["qc_click"] = fill(qc_pos, np.full(n, "click", dtype=object), seconds)
    acts["qc_caliper"] = fill(qc_pos, np.full(n, "caliper", dtype=object), seconds)
    acts["old_router"] = fill(qc_pos, t.route.to_numpy(object), seconds)
    conf = np.where(flags, "caliper", "click").astype(object)
    acts["conformal_router"] = fill(qc_pos, conf, seconds)
    for name, (gc, gk) in (("voi_stage", (pred["st_click"] - pred["st_auto"], pred["st_cal"] - pred["st_auto"])),
                           ("voi_u", (0.5 * (pred["st_click"] - pred["st_auto"] + pred["all_click"] - pred["all_auto"]),
                                      0.5 * (pred["st_cal"] - pred["st_auto"] + pred["all_cal"] - pred["all_auto"])))):
        best, ratio = voi_actions(gc, gk)
        acts[name] = fill(np.argsort(-ratio, kind="mergesort"), best, seconds)
    res = {k: dict(st=outcome(t, a, "st"), all=outcome(t, a, "all"), act=a) for k, a in acts.items()}
    rs, ra = np.zeros(n), np.zeros(n)
    for s in range(n_random):
        a = fill(np.random.default_rng(s).permutation(n), np.full(n, "click", dtype=object), seconds)
        rs += outcome(t, a, "st"); ra += outcome(t, a, "all")
    res["random_click"] = dict(st=rs / n_random, all=ra / n_random, act=None)
    return res


def caliper_only(t, qc_pos, flags, seconds, st_auto, st_cal):
    a = fill(qc_pos, np.where(flags, "caliper", "none").astype(object), seconds)
    return np.where(a == "caliper", st_cal, st_auto).astype(float), int((a == "caliper").sum())


def paired(x, y, idx):
    d = np.asarray(x, float) - np.asarray(y, float)
    bs = d[idx].mean(1)
    return dict(a=float(np.mean(x)), b=float(np.mean(y)), diff=float(d.mean()),
                ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], holds=bool(np.percentile(bs, 2.5) > 0))


# ----------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6e_voi_conformal"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--s6b", default=str(ROOT / "outputs" / "s6b_caliper_realism"))
    ap.add_argument("--s6d", default=str(ROOT / "outputs" / "s6d_synoptic_report"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "voi_rule.json").exists():
        (out / "voi_rule.json").write_text(json.dumps(RULE, indent=1))             # frozen before scoring
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    dia = pd.read_csv(Path(a.s6b).expanduser() / "diameters.csv")
    rf = pd.read_csv(Path(a.s6d).expanduser() / "report_fields.csv")
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    tabs = {}
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        tabs[split] = build_table(m5a[m5a.split == split], mres[mres.split == split], dia[dia.split == split],
                                  rf[rf.split == split], pd.read_csv(Path(qc).expanduser()))
    tr, va = tabs["train_oof"], tabs["val"]
    if set(tr.index) - set(folds):
        raise SystemExit("folds.csv does not cover every training patient")
    pred = {"train_oof": {}, "val": {}}
    for y in TARGETS:
        p_tr, p_va = crossfit(tr, FEATURES, y, folds, va)
        pred["train_oof"][y], pred["val"][y] = np.clip(p_tr, 0, 1), np.clip(p_va, 0, 1)
    conf3d, q3d = conformal(tr, va, folds, "d_auto3d", "d_expert3d")
    confax, qax = conformal(tr, va, folds, "d_auto_ax", "d_expert_ax")

    rows, claims, cov, curve = [], {}, [], []
    for split, t in tabs.items():
        N = len(t)
        S = int(np.ceil(BUDGET_FRAC * N)) * CLICK_S
        qc_pos = pd.Index(t.index).get_indexer(A.qc_order(a.qc_train if split == "train_oof" else a.qc_val, t.index))
        idx = np.random.default_rng(0).integers(0, N, (5000, N))
        for name, c in (("3d", conf3d[split]), ("axial", confax[split])):
            ne = ~t["empty"].astype(bool).to_numpy()
            cov.append(dict(split=split, plane=name, n=int(ne.sum()), coverage=float(c["inside"][ne].mean()),
                            mean_width_mm=float((c["hi"] - c["lo"])[ne].mean()),
                            share_flagged=float(c["crosses"].mean()),
                            q=float(q3d if name == "3d" else qax) if split == "val" else np.nan))
        cov.append(dict(split=split, plane="old_rule_3d", n=N, share_flagged=float((t.route == "caliper").mean())))
        for mult, secs in [(m, S * m) for m in CURVE_MULT] + [("click_all", N * CLICK_S)]:
            res = policies(t, qc_pos, pred[split], conf3d[split]["crosses"], secs)
            for k, r in res.items():
                curve.append(dict(split=split, seconds=secs, minutes=secs / 60, policy=k, t_stage=r["st"].mean(),
                                  all_fields=r["all"].mean(),
                                  n_click=int((r["act"] == "click").sum()) if r["act"] is not None else np.nan,
                                  n_caliper=int((r["act"] == "caliper").sum()) if r["act"] is not None else np.nan))
            if mult == 1:
                main_res = res
        for k, r in main_res.items():
            rows.append(dict(split=split, seconds=S, policy=k, t_stage=r["st"].mean(), all_fields=r["all"].mean(),
                             n_click=int((r["act"] == "click").sum()) if r["act"] is not None else np.nan,
                             n_caliper=int((r["act"] == "caliper").sum()) if r["act"] is not None else np.nan))
        # matched-plane caliper-only: conformal flag vs old rule, same QC order
        old3 = (t.route == "caliper").to_numpy()
        oldax = (np.minimum(t.dist20_ax, t.dist50_ax) < R.TAU).to_numpy() & ~t["empty"].astype(bool).to_numpy()
        mp = {}
        for plane, flags_c, flags_o, sa, sc in (("3d_R3D", conf3d[split]["crosses"], old3, t.st_auto, t.st_cal),
                                                ("axial_R2D", confax[split]["crosses"], oldax, t.st_auto_ax, t.st_cal_ax)):
            yc, nc = caliper_only(t, qc_pos, flags_c, S, sa.to_numpy(float), sc.to_numpy(float))
            yo, no = caliper_only(t, qc_pos, flags_o, S, sa.to_numpy(float), sc.to_numpy(float))
            mp[plane] = dict(conformal=float(yc.mean()), old_rule=float(yo.mean()), n_cal_conformal=nc, n_cal_old=no,
                             paired=paired(yc, yo, idx))
        st = {k: r["st"] for k, r in main_res.items()}
        al = {k: r["all"] for k, r in main_res.items()}
        best = ["qc_click", "qc_caliper", "old_router"]
        claims[split] = dict(
            budget_seconds=S,
            V1_voi_stage_vs_qc_click=paired(st["voi_stage"], st["qc_click"], idx),
            V2_voi_u=dict(stage=float(st["voi_u"].mean()), all_fields=float(al["voi_u"].mean()),
                          best_stage=float(max(st[b].mean() for b in best)),
                          best_all_fields=float(max(al[b].mean() for b in best)),
                          holds=bool(st["voi_u"].mean() >= max(st[b].mean() for b in best) - 0.005
                                     and al["voi_u"].mean() >= max(al[b].mean() for b in best) - 0.005)),
            V4_conformal_router_vs_old_router=paired(st["conformal_router"], st["old_router"], idx),
            matched_plane_caliper_only=mp)
    cv = pd.DataFrame(cov)
    v3 = cv[(cv.split == "val") & (cv.plane == "3d")].iloc[0]
    claims["V3_val_coverage_3d"] = dict(coverage=float(v3.coverage), mean_width_mm=float(v3.mean_width_mm),
                                        holds=bool(0.85 <= v3.coverage <= 0.95))
    P, Cu = pd.DataFrame(rows), pd.DataFrame(curve)
    P.to_csv(out / "policies_at_budget.csv", index=False); Cu.to_csv(out / "budget_curves.csv", index=False)
    cv.to_csv(out / "conformal_coverage.csv", index=False)
    (out / "voi_claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 200)
    print("policies at the budget S (seconds of QC clicks on 10%):")
    print(P.round(3).to_string(index=False))
    print("\nconformal intervals (90%) and flag rates:")
    print(cv.round(3).to_string(index=False))
    for split in tabs:
        x = Cu[(Cu.split == split) & Cu.policy.isin(["qc_click", "qc_caliper", "old_router", "conformal_router",
                                                       "voi_stage", "voi_u"])]
        print(f"\n[{split}] T-stage by clinician minutes:")
        print(x.pivot_table(index="minutes", columns="policy", values="t_stage").round(3).to_string())
        print(f"[{split}] All-Fields-Correct by clinician minutes:")
        print(x.pivot_table(index="minutes", columns="policy", values="all_fields").round(3).to_string())
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
