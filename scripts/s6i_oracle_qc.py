"""S6i: how much could a BETTER QC (MedGemma, TTA, ...) ever help? CPU, development only, EXPLORATORY.

1. Oracle Mondrian: conformal intervals stratified by the TRUE localisation (Dice >= 0.5 vs < 0.5), i.e. a perfect
   QC; vs no strata and vs the S6h QC strata (top 20% QC risk). 3D and axial; constant and normalised sigma.
   Width, coverage, % flagged, and the router (QC order, caliper if the 90% interval crosses 20/50 mm else click,
   empty -> click) at caliper/click cost ratio 2 and 6.
   Smooth alternative: P(stage flip | x) = share of same-stratum calibration residuals (other folds; signed,
   d_expert - d_auto) that would move the automatic diameter across a cut-off. AUROC for 'automatic stage wrong'
   and a policy: QC order, caliper if P(flip) >= 0.5 else click.
2. QC baseline: AUROC and precision@10% of the Version 1 QC risk for Dice < 0.5 and Dice < 0.1; how many of the
   click-fixable stage cases (and of the total All-Fields gain of a click) the QC top 10% reaches.
3. --step montage: contact sheet of 15 random Dice < 0.5 train-OOF patients (post-contrast axial slice through the
   automatic mask, red = automatic, green = expert; and the slice through the expert tumour).
Usage (vlm env)
    python -u scripts/s6i_oracle_qc.py --step analyse
    python -u scripts/s6i_oracle_qc.py --step montage --cache_root ~/data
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
import s6h_mondrian_voi as H  # noqa: E402

RATIOS = [2.0, 6.0]


def stratified_intervals(tabs, folds, da, dt, strata, sigma):
    """Cross-conformal intervals (mm) per stratum. strata: {split: bool array, True = 'bad' stratum}."""
    tr, va = tabs["train_oof"], tabs["val"]
    p = {s: tabs[s][da].to_numpy(float) for s in tabs}
    y = {s: tabs[s][dt].to_numpy(float) for s in tabs}
    if sigma == "normalised":
        s_tr, s_va = V.crossfit(tr.assign(_e=np.abs(y["train_oof"] - p["train_oof"])), V.FEATURES, "_e", folds,
                                va.assign(_e=np.abs(y["val"] - p["val"])))
        sig = {"train_oof": np.maximum(s_tr, 1.0), "val": np.maximum(s_va, 1.0)}
    else:
        sig = {s: np.ones(len(t)) for s, t in tabs.items()}
    ne = {s: ~t["empty"].astype(bool).to_numpy() for s, t in tabs.items()}
    sc = np.abs(y["train_oof"] - p["train_oof"]) / sig["train_oof"]
    res = y["train_oof"] - p["train_oof"]                        # signed residuals (for P(flip))
    f = tr.index.map(folds).to_numpy()
    g = strata["train_oof"]
    q_tr = np.array([H.qhat(sc[(f != f[i]) & (g == g[i]) & ne["train_oof"]]) for i in range(len(tr))])
    q_va = np.where(strata["val"], H.qhat(sc[g & ne["train_oof"]]), H.qhat(sc[~g & ne["train_oof"]]))
    out = {}
    for s, q in (("train_oof", q_tr), ("val", q_va)):
        lo, hi = np.maximum(p[s] - q * sig[s], 0.0), p[s] + q * sig[s]
        cross = (((lo <= 20) & (hi >= 20)) | ((lo <= 50) & (hi >= 50))) & ne[s]
        # smooth P(stage flip): same-stratum residuals of other folds (train) / all train (val)
        pf = np.full(len(p[s]), np.nan)
        for i in range(len(p[s])):
            if not ne[s][i]:
                continue
            m = (g == strata[s][i]) & ne["train_oof"]
            if s == "train_oof":
                m &= f != f[i]
            d = p[s][i] + res[m] * (sig[s][i] / sig["train_oof"][m]) if sigma == "normalised" else p[s][i] + res[m]
            pf[i] = float((V.C.stage_of(d) != V.C.stage_of([p[s][i]])[0]).mean())
        out[s] = dict(lo=lo, hi=hi, inside=(y[s] >= lo) & (y[s] <= hi), crosses=cross, ne=ne[s], pflip=pf,
                      bad=strata[s])
    return out


def auroc(score, label):
    from sklearn.metrics import roc_auc_score
    score, label = np.asarray(score, float), np.asarray(label, int)
    ok = np.isfinite(score)
    return float(roc_auc_score(label[ok], score[ok])) if 0 < label[ok].sum() < ok.sum() else np.nan


def policy(t, qc_pos, actions, seconds, cal_s):
    old = V.CALIPER_S
    V.CALIPER_S = cal_s
    try:
        a = V.fill(qc_pos, H.no_caliper_on_empty(actions, t["empty"].astype(bool).to_numpy()), seconds)
        return float(V.outcome(t, a, "st").mean()), float(V.outcome(t, a, "all").mean()), int((a == "caliper").sum())
    finally:
        V.CALIPER_S = old


def step_analyse(a, out):
    tabs, qcp, pred, folds = F.load(a)
    S = {s: int(np.ceil(V.BUDGET_FRAC * len(t))) * V.CLICK_S for s, t in tabs.items()}
    thr = float(tabs["train_oof"].risk_baseline.replace(np.inf, np.nan).quantile(0.8))
    strata_sets = {
        "none": {s: np.zeros(len(t), bool) for s, t in tabs.items()},
        "qc_top20": {s: (t.risk_baseline.to_numpy(float) >= thr) for s, t in tabs.items()},
        "oracle_dice": {s: (t.dice.to_numpy(float) < 0.5) for s, t in tabs.items()}}
    rows, pol = [], []
    for sname, strata in strata_sets.items():
        for plane, da, dt in (("3d", "d_auto3d", "d_expert3d"), ("axial", "d_auto_ax", "d_expert_ax")):
            for sigma in ("constant", "normalised"):
                c = stratified_intervals(tabs, folds, da, dt, strata, sigma)
                for s, d in c.items():
                    for gname, sel in (("all", d["ne"]), ("good", d["ne"] & ~d["bad"]), ("bad", d["ne"] & d["bad"])):
                        if not sel.any():
                            continue
                        w = (d["hi"] - d["lo"])[sel]
                        rows.append(dict(strata=sname, plane=plane, sigma=sigma, split=s, group=gname,
                                         n=int(sel.sum()), coverage=float(d["inside"][sel].mean()),
                                         median_width=float(np.median(w)), mean_width=float(w.mean()),
                                         share_flagged=float(d["crosses"][sel].mean())))
                    t = tabs[s]
                    wrong = (t.st_auto < 1).to_numpy() if plane == "3d" else (t.st_auto_ax < 1).to_numpy()
                    r = dict(strata=sname, plane=plane, sigma=sigma, split=s,
                             auroc_pflip_stage_wrong=auroc(d["pflip"], wrong),
                             share_pflip_ge_0_5=float(np.nanmean(d["pflip"] >= 0.5)))
                    if plane == "3d":                            # routers are graded against the 3D reference
                        for ratio in RATIOS:
                            for pname, acts in (("interval_router", np.where(d["crosses"], "caliper", "click")),
                                                ("pflip_router", np.where(np.nan_to_num(d["pflip"]) >= 0.5,
                                                                          "caliper", "click"))):
                                st, al, nc = policy(t, qcp[s], acts.astype(object), S[s], V.CLICK_S * ratio)
                                r[f"{pname}_r{int(ratio)}_stage"] = st
                                r[f"{pname}_r{int(ratio)}_all"] = al
                                r[f"{pname}_r{int(ratio)}_ncal"] = nc
                    pol.append(r)
    W, P = pd.DataFrame(rows), pd.DataFrame(pol)
    W.to_csv(out / "oracle_intervals.csv", index=False); P.to_csv(out / "oracle_routers.csv", index=False)
    ref = {}
    for s, t in tabs.items():
        for ratio in RATIOS:
            st, al, _ = policy(t, qcp[s], np.full(len(t), "click", dtype=object), S[s], V.CLICK_S * ratio)
            ref[f"{s}_qc_click"] = dict(stage=st, all_fields=al)
    # QC baseline
    qc = []
    for s, t in tabs.items():
        risk = t.risk_baseline.to_numpy(float).copy()
        risk[~np.isfinite(risk)] = np.nanmax(risk[np.isfinite(risk)]) + 1
        k = int(np.ceil(0.10 * len(t)))
        top = np.zeros(len(t), bool); top[qcp[s][:k]] = True
        fix = ((t.st_click - t.st_auto) > 0).to_numpy()
        gain_all = (t.all_click - t.all_auto).to_numpy(float)
        for lab, y in (("dice<0.5", t.dice < 0.5), ("dice<0.1", t.dice < 0.1), ("click_fixes_stage", fix)):
            y = np.asarray(y, bool)
            qc.append(dict(split=s, target=lab, n_pos=int(y.sum()), auroc=auroc(risk, y),
                           precision_at_10pct=float(y[top].mean()), recall_at_10pct=float(y[top].sum() / max(y.sum(), 1))))
        qc.append(dict(split=s, target="all_fields_click_gain", n_pos=int((gain_all > 0).sum()),
                       auroc=auroc(risk, gain_all > 0), precision_at_10pct=float((gain_all[top] > 0).mean()),
                       recall_at_10pct=float(gain_all[top].clip(min=0).sum() / max(gain_all.clip(min=0).sum(), 1e-9))))
    Q = pd.DataFrame(qc); Q.to_csv(out / "qc_baseline.csv", index=False)
    pd.set_option("display.width", 230)
    print("1. intervals by strata (none / QC top 20% / ORACLE true Dice):")
    print(W.round(3).to_string(index=False))
    print("\n1. routers at the S6e budget (QC order; caliper/click cost ratio 2 and 6):")
    print(P.round(3).to_string(index=False))
    print("reference QC clicks:", json.dumps(ref, indent=1))
    print("\n2. Version 1 QC baseline (AUROC, top-10% precision / recall):")
    print(Q.round(3).to_string(index=False))
    print(f"-> {out}  (EXPLORATORY)")


def step_montage(a, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    au = m5a[(m5a.split == "train_oof") & (m5a["mask"] == "auto")]
    bad = au[au.dice < 0.5].sample(n=min(15, int((au.dice < 0.5).sum())), random_state=0)
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    pp = pp[pp.split == "train_oof"].set_index("cache_id")
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    paths = dict(require_cases(pd.read_csv(a.splits), root, "train"))
    cd = Path(a.train_cases).expanduser(); cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
    fig, axs = plt.subplots(len(bad), 2, figsize=(7, 3.2 * len(bad)))
    axs = np.atleast_2d(axs)
    for i, r in enumerate(bad.itertuples(index=False)):
        img, gt = load_case(paths[r.cache_id]); gt = gt > 0
        s = pp.loc[r.cache_id, "B0_rad_subset"] if r.cache_id in pp.index else ""
        kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
        lab = np.load(cd / f"{r.cache_id}.npz")["lab"]
        auto = np.isin(lab, kept) if kept else np.zeros(gt.shape, bool)
        for j, (m, title) in enumerate(((auto, "slice through AUTOMATIC mask"), (gt, "slice through EXPERT tumour"))):
            ax = axs[i, j]
            if m.any():
                z = int(round(ndimage.center_of_mass(m)[2]))
            else:
                z = gt.shape[2] // 2
            ax.imshow(np.rot90(img[1][:, :, z]), cmap="gray")
            for mm, col in ((auto, "red"), (gt, "lime")):
                sl = np.rot90(mm[:, :, z])
                if sl.any():
                    ax.contour(sl, levels=[0.5], colors=col, linewidths=0.8)
            ax.set_title(f"{r.cache_id}  Dice {r.dice:.2f}  auto {r.diameter_mm:.0f} mm\n{title} (z={z})", fontsize=7)
            ax.axis("off")
    fig.suptitle("Dice < 0.5 (train OOF): red = automatic, green = expert (axial, post-contrast)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "failure_montage.png", dpi=110)
    bad[["cache_id", "dice", "diameter_mm", "volume_ml", "n_lesions"]].to_csv(out / "failure_montage_cases.csv", index=False)
    print(f"-> {out / 'failure_montage.png'} ({len(bad)} patients)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["analyse", "montage"], required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6i_oracle_qc"))
    for k, v in (("s5a", "s5a_answers"), ("s5d", "s5d_rescue"), ("s6b", "s6b_caliper_realism"),
                 ("s6d", "s6d_synoptic_report"), ("s3k", "s3k_radiomics")):
        ap.add_argument(f"--{k}", default=str(ROOT / "outputs" / v))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(analyse=step_analyse, montage=step_montage)[a.step](a, out)


if __name__ == "__main__":
    main()
