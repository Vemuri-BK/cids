"""S6h: upgrade pass on E1b (EXPLORATORY, post hoc, development only) -- risk-stratified (Mondrian) conformal,
empty-mask fix, QC-calibrated VoI, cost-ratio sweep, optional TTA features. Test never read.

Everything here was designed AFTER S6e/S6f were scored. It selects ONE candidate configuration on train OOF, which
must then be frozen and confirmed on data not used here (the frozen test run); no claim is made from this script.

Changes vs S6e
  * empty automatic masks never get a caliper (a caliper cannot measure a tumour the mask did not find): any
    caliper action on an empty mask becomes a click, in every policy (incl. qc_caliper)
  * Mondrian split-conformal: strata = QC risk tier, HIGH = QC risk >= the train-OOF (1 - p) quantile (empty masks
    excluded from intervals), p in {0.10, 0.15, 0.20}; q per stratum (cross-conformal on train: other folds, same
    stratum; val: all-train q of its stratum). Variants: constant / normalised sigma, mm / log scale (log half-width
    capped at log 2, i.e. at most x2 / /2, labelled 'log_cap'). p and the variant are chosen on TRAIN OOF only:
    the smallest overall median width among variants with train coverage >= 0.89 in BOTH strata
  * VoI_clean: click value = isotonic calibration of QC risk -> click gain (cross-fitted); caliper value = the S6e
    regressor's predicted caliper gain, allowed only when the chosen Mondrian interval crosses 20 or 50 mm;
    voi_clean_stage (stage gains) and voi_clean_u (0.5 stage + 0.5 All-Fields gains)
  * cost-ratio sweep 1-6 (fine 0.25 steps) at the S6e budget; figure cost_ratio.png
  * if s6g tta_features.csv exists: TTA features added to the sigma regressor; Mondrian widths with vs without TTA
Usage (vlm env; inputs as S6e)
    python -u scripts/s6h_mondrian_voi.py [--tta ~/CIDS/outputs/s6g_tta/tta_features.csv]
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
import s6e_voi_conformal as V  # noqa: E402
import s6f_voi_diagnostics as F  # noqa: E402

P_HIGH = [0.10, 0.15, 0.20]
VARIANTS = [("mm", "constant"), ("mm", "normalised"), ("log_cap", "constant"), ("log_cap", "normalised")]
RATIOS = [round(1 + 0.25 * i, 2) for i in range(21)]
TTA_COLS = ["tta_d3_std", "tta_d3_range", "tta_dax_std", "tta_entropy", "tta_pair_dice", "tta_largest_off"]
ALPHA = 0.10
LOG_CAP = np.log(2.0)


def qhat(x, alpha=ALPHA):
    n = len(x)
    if n == 0:
        return np.inf
    return float(np.quantile(x, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def mondrian(tabs, folds, d_auto, d_true, scale, sigma, p_high, feats):
    """Risk-stratified cross-conformal intervals. Returns {split: dict(lo, hi, inside, crosses, high)}."""
    tr, va = tabs["train_oof"], tabs["val"]
    thr = float(tr.risk_baseline.quantile(1 - p_high))
    def tf(x):
        x = np.maximum(np.asarray(x, float), 1.0)
        return np.log(x) if scale.startswith("log") else x
    p = {s: tf(t[d_auto]) for s, t in tabs.items()}
    y = {s: tf(t[d_true]) for s, t in tabs.items()}
    if sigma == "normalised":
        trx = tr.assign(_e=np.abs(y["train_oof"] - p["train_oof"]))
        vax = va.assign(_e=np.abs(y["val"] - p["val"]))
        s_tr, s_va = V.crossfit(trx, feats, "_e", folds, vax)
        fl = 0.05 if scale.startswith("log") else 1.0
        sig = {"train_oof": np.maximum(s_tr, fl), "val": np.maximum(s_va, fl)}
    else:
        sig = {s: np.ones(len(t)) for s, t in tabs.items()}
    high = {s: (t.risk_baseline.to_numpy(float) >= thr) for s, t in tabs.items()}
    ne = {s: ~t["empty"].astype(bool).to_numpy() for s, t in tabs.items()}
    sc = np.abs(y["train_oof"] - p["train_oof"]) / sig["train_oof"]
    f = tr.index.map(folds).to_numpy()
    q_tr = np.array([qhat(sc[(f != f[i]) & (high["train_oof"] == high["train_oof"][i]) & ne["train_oof"]])
                     for i in range(len(tr))])
    q_va = np.where(high["val"], qhat(sc[high["train_oof"] & ne["train_oof"]]),
                    qhat(sc[~high["train_oof"] & ne["train_oof"]]))
    out = {}
    for s, q in (("train_oof", q_tr), ("val", q_va)):
        hw = q * sig[s]
        if scale == "log_cap":
            hw = np.minimum(hw, LOG_CAP)
        lo, hi = p[s] - hw, p[s] + hw
        if scale.startswith("log"):
            lo, hi = np.exp(lo), np.exp(hi)
        lo = np.maximum(lo, 0.0)
        yt = tabs[s][d_true].to_numpy(float)
        cross = (((lo <= 20) & (hi >= 20)) | ((lo <= 50) & (hi >= 50))) & ne[s]
        out[s] = dict(lo=lo, hi=hi, inside=(yt >= lo) & (yt <= hi), crosses=cross, high=high[s], ne=ne[s])
    return out, thr


def summarise_intervals(c):
    rows = []
    for s, d in c.items():
        for g, sel in (("all", d["ne"]), ("LOW", d["ne"] & ~d["high"]), ("HIGH", d["ne"] & d["high"])):
            w = (d["hi"] - d["lo"])[sel]
            rows.append(dict(split=s, stratum=g, n=int(sel.sum()), coverage=float(d["inside"][sel].mean()) if sel.any()
                             else np.nan, median_width=float(np.median(w)) if sel.any() else np.nan,
                             mean_width=float(w.mean()) if sel.any() else np.nan,
                             share_flagged=float(d["crosses"][sel].mean()) if sel.any() else np.nan))
    return rows


def no_caliper_on_empty(actions, empty):
    a = np.asarray(actions, dtype=object).copy()
    a[(a == "caliper") & empty] = "click"
    return a


def isotonic_gain(tabs, folds, target):
    """Cross-fitted isotonic map QC risk -> target gain (train OOF; val from all train)."""
    from sklearn.isotonic import IsotonicRegression as I
    tr, va = tabs["train_oof"], tabs["val"]
    def risk(t):
        r = t.risk_baseline.to_numpy(float).copy()
        top = np.nanmax(r[np.isfinite(r)]) + 1.0 if np.isfinite(r).any() else 1.0
        r[~np.isfinite(r) | t["empty"].astype(bool).to_numpy()] = top       # empty / infinite risk = riskiest (QC order)
        return r
    xr, yr = risk(tr), target(tr)
    f = tr.index.map(folds).to_numpy()
    p_tr = np.zeros(len(tr))
    for k in np.unique(f):
        m = I(increasing=True, out_of_bounds="clip").fit(xr[f != k], yr[f != k])
        p_tr[f == k] = m.predict(xr[f == k])
    p_va = I(increasing=True, out_of_bounds="clip").fit(xr, yr).predict(risk(va))
    return {"train_oof": p_tr, "val": p_va}


def run_policies(t, qc_pos, pred, iso, crosses, seconds, cal_s):
    old = V.CALIPER_S
    V.CALIPER_S = cal_s
    try:
        n, empty = len(t), t["empty"].astype(bool).to_numpy()
        acts = dict(none=np.full(n, "none", dtype=object))
        acts["qc_click"] = V.fill(qc_pos, np.full(n, "click", dtype=object), seconds)
        acts["qc_caliper"] = V.fill(qc_pos, no_caliper_on_empty(np.full(n, "caliper", dtype=object), empty), seconds)
        acts["old_router"] = V.fill(qc_pos, no_caliper_on_empty(t.route.to_numpy(object), empty), seconds)
        acts["mondrian_router"] = V.fill(qc_pos, no_caliper_on_empty(
            np.where(crosses, "caliper", "click").astype(object), empty), seconds)
        for name, gc, gk in (
                ("voi_clean_stage", iso["st"], (pred["st_cal"] - pred["st_auto"]) * crosses),
                ("voi_clean_u", 0.5 * (iso["st"] + iso["all"]),
                 0.5 * (pred["st_cal"] - pred["st_auto"] + pred["all_cal"] - pred["all_auto"]) * crosses)):
            best, ratio = V.voi_actions(np.asarray(gc, float), np.where(empty, -1.0, np.asarray(gk, float)))
            acts[name] = V.fill(np.argsort(-ratio, kind="mergesort"), no_caliper_on_empty(best, empty), seconds)
        return {k: dict(st=V.outcome(t, a, "st"), all=V.outcome(t, a, "all"), act=a) for k, a in acts.items()}
    finally:
        V.CALIPER_S = old


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6h_mondrian_voi"))
    for k, v in (("s5a", "s5a_answers"), ("s5d", "s5d_rescue"), ("s6b", "s6b_caliper_realism"),
                 ("s6d", "s6d_synoptic_report")):
        ap.add_argument(f"--{k}", default=str(ROOT / "outputs" / v))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--tta", default="")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    tabs, qcp, pred, folds = F.load(a)
    S = {s: int(np.ceil(V.BUDGET_FRAC * len(t))) * V.CLICK_S for s, t in tabs.items()}
    feat_sets = {"no_tta": V.FEATURES}
    if a.tta:
        tt = pd.read_csv(Path(a.tta).expanduser()).drop_duplicates("cache_id").set_index("cache_id")
        for s, t in tabs.items():
            miss = set(t.index) - set(tt.index)
            if miss:
                raise SystemExit(f"TTA features missing for {len(miss)} {s} patients")
            for c in TTA_COLS:
                t[c] = tt.loc[t.index, c].astype(float).to_numpy()
        feat_sets["with_tta"] = V.FEATURES + TTA_COLS
    pd.set_option("display.width", 220)

    # --- Mondrian grid (3D intervals drive the router; axial reported) and selection on train OOF only
    rows, cands = [], []
    for fs, feats in feat_sets.items():
        for plane, da, dt in (("3d", "d_auto3d", "d_expert3d"), ("axial", "d_auto_ax", "d_expert_ax")):
            for p_high in P_HIGH:
                for scale, sigma in VARIANTS:
                    c, thr = mondrian(tabs, folds, da, dt, scale, sigma, p_high, feats)
                    for r in summarise_intervals(c):
                        rows.append(dict(features=fs, plane=plane, p_high=p_high, scale=scale, sigma=sigma,
                                         risk_threshold=thr, **r))
                    if plane == "3d":
                        cands.append((fs, p_high, scale, sigma, c))
    M = pd.DataFrame(rows); M.to_csv(out / "mondrian_grid.csv", index=False)
    tr3 = M[(M.split == "train_oof") & (M.plane == "3d")]
    ok = tr3.pivot_table(index=["features", "p_high", "scale", "sigma"], columns="stratum", values="coverage")
    med = tr3[tr3.stratum == "all"].set_index(["features", "p_high", "scale", "sigma"]).median_width
    elig = ok[(ok["LOW"] >= 0.89) & (ok["HIGH"] >= 0.89)].index
    if not len(elig):
        raise SystemExit("no Mondrian variant reaches 0.89 train coverage in both strata")
    chosen = med.loc[elig].idxmin()
    c3 = next(x[4] for x in cands if x[:4] == chosen)
    print("Mondrian grid (3D and axial; strata LOW / HIGH / all):")
    print(M.round(3).to_string(index=False))
    print(f"\nchosen on TRAIN OOF (min median width, coverage >= 0.89 in both strata): features={chosen[0]} "
          f"p_high={chosen[1]} scale={chosen[2]} sigma={chosen[3]}")
    sel = M[(M.features == chosen[0]) & (M.p_high == chosen[1]) & (M.scale == chosen[2]) & (M.sigma == chosen[3])]
    print(sel.round(3).to_string(index=False))
    if "with_tta" in feat_sets:
        cmp = M[(M.stratum == "all") & (M.plane == "3d") & (M.sigma == "normalised")].pivot_table(
            index=["split", "p_high", "scale"], columns="features", values="median_width")
        print("\nTTA vs no TTA (3D, normalised, median width mm):"); print(cmp.round(2).to_string())

    # --- policies with the chosen intervals
    iso = {}
    for key, tgt in (("st", lambda t: (t.st_click - t.st_auto).to_numpy(float)),
                     ("all", lambda t: (t.all_click - t.all_auto).to_numpy(float))):
        iso[key] = isotonic_gain(tabs, folds, tgt)
    sw = []
    for ratio in RATIOS:
        for s, t in tabs.items():
            res = run_policies(t, qcp[s], pred[s], {k: iso[k][s] for k in iso}, c3[s]["crosses"], S[s],
                               V.CLICK_S * ratio)
            for k, r in res.items():
                sw.append(dict(split=s, ratio=ratio, policy=k, t_stage=float(r["st"].mean()),
                               all_fields=float(r["all"].mean()), n_click=int((r["act"] == "click").sum()),
                               n_caliper=int((r["act"] == "caliper").sum())))
    SW = pd.DataFrame(sw); SW.to_csv(out / "cost_ratio_sweep.csv", index=False)
    main_r = [1.0, 2.0, 3.0, 4.0, 6.0]
    for s in tabs:
        x = SW[(SW.split == s) & SW.ratio.isin(main_r)]
        for v in ("t_stage", "all_fields", "n_caliper"):
            print(f"\n[{s}] {v} by caliper/click cost ratio (budget {S[s]:.0f} s):")
            print(x.pivot_table(index="ratio", columns="policy", values=v).round(3).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for j, s in enumerate(["train_oof", "val"]):
            for i, v in enumerate(["t_stage", "all_fields"]):
                for pol in ["none", "qc_click", "qc_caliper", "old_router", "mondrian_router", "voi_clean_stage",
                            "voi_clean_u"]:
                    x = SW[(SW.split == s) & (SW.policy == pol)].sort_values("ratio")
                    ax[i, j].plot(x.ratio, x[v], label=pol, lw=1.6 if pol.startswith("voi") else 1.0)
                ax[i, j].set_title(f"{s}: {'T-stage accuracy' if v == 't_stage' else 'All-Fields-Correct'}")
                ax[i, j].grid(alpha=0.3)
        for j in range(2):
            ax[1, j].set_xlabel("caliper cost / click cost (budget = 10% of patients x 5 s)")
        ax[0, 0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "cost_ratio.png", dpi=150)
    except Exception as e:                                      # the figure is optional
        print(f"figure skipped: {e}")
    cfg = dict(chosen_on="train_oof", features=chosen[0], p_high=chosen[1], scale=chosen[2], sigma=chosen[3],
               alpha=ALPHA, voi="click gain = isotonic(QC risk); caliper gain = S6e regressor x Mondrian crossing",
               status="EXPLORATORY candidate: freeze, then confirm on held-out data before any claim")
    (out / "candidate_config.json").write_text(json.dumps(cfg, indent=1, default=float))
    print("\ncandidate config:", json.dumps(cfg, indent=1, default=float))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
