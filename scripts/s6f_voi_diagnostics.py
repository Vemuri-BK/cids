"""S6f: diagnostics of the E1b-A result (S6e). CPU, development only, EXPLORATORY (post hoc, after S6e was scored).

Nothing here changes S6e's frozen claims. A router suggested by these diagnostics would need its own pre-registered
rule and a confirmation run before it could be claimed.

D1  sanity
    - matched-plane axial baseline: automatic stage from the automatic AXIAL diameter vs expert axial stage
      (S6b's R2D baseline used the automatic 3D stage) -> both printed
    - empty automatic masks: counted, excluded only from interval coverage (no diameter), forced to 'click' by the
      conformal and old routers; how many calipers each policy gave them
    - spread estimator used by S6e: cross-fitted regressor of |error| from mask-level features (no TTA)
D2  interval width
    - |d_expert - d_auto| quantiles (50/75/90%) for Dice >= 0.5 vs < 0.5, 3D and axial
    - conformal variants: additive (sigma = 1), normalised (S6e), log-diameter additive, log-diameter normalised;
      alpha 0.10 / 0.20 / 0.30 / 0.40: coverage (train cross-conformal, val), median / mean width, share flagged,
      conformal_router T-stage and All-Fields at the S6e budget
    - who to help (clicks only, S6e budget): ranking by QC risk, by P(wrong) = 1 - E[stage correct | none], by the
      predicted click gain, by P(wrong) x P(correct after click); precision@k and AUROC for 'a click changes the
      stage from wrong to right'
D3  cost-ratio sweep: caliper / click cost in {1, 2, 3, 4, 6} (fine grid 1-6 for the break-even), budget fixed at
    the S6e budget (10% of patients x 5 s): every policy's T-stage and All-Fields, calipers chosen by VoI
Usage (vlm env, same inputs as S6e)
    python -u scripts/s6f_voi_diagnostics.py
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

ALPHAS = [0.10, 0.20, 0.30, 0.40]
RATIOS = [1, 2, 3, 4, 6]
FINE = [round(1 + 0.25 * i, 2) for i in range(21)]


def load(a):
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    dia = pd.read_csv(Path(a.s6b).expanduser() / "diameters.csv")
    rf = pd.read_csv(Path(a.s6d).expanduser() / "report_fields.csv")
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    tabs, qcp = {}, {}
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        t = V.build_table(m5a[m5a.split == split], mres[mres.split == split], dia[dia.split == split],
                          rf[rf.split == split], pd.read_csv(Path(qc).expanduser()))
        au = m5a[(m5a.split == split) & (m5a["mask"] == "auto")].set_index("cache_id").reindex(t.index)
        t["dice"] = au.dice.astype(float)
        tabs[split] = t
        qcp[split] = pd.Index(t.index).get_indexer(A.qc_order(qc, t.index))
    pred = {"train_oof": {}, "val": {}}
    for y in V.TARGETS:
        p_tr, p_va = V.crossfit(tabs["train_oof"], V.FEATURES, y, folds, tabs["val"])
        pred["train_oof"][y], pred["val"][y] = np.clip(p_tr, 0, 1), np.clip(p_va, 0, 1)
    return tabs, qcp, pred, folds


def conformal_variant(tr, va, folds, d_auto, d_true, log, normalised, alpha):
    """Split-conformal interval (cross-conformal on train, all-train q for val) in mm."""
    out = {}
    def tf(x):
        x = np.maximum(np.asarray(x, float), 1.0)
        return np.log(x) if log else x
    p_tr, y_tr, p_va, y_va = tf(tr[d_auto]), tf(tr[d_true]), tf(va[d_auto]), tf(va[d_true])
    if normalised:
        trx = tr.assign(_e=np.abs(y_tr - p_tr)); vax = va.assign(_e=np.abs(y_va - p_va))
        s_tr, s_va = V.crossfit(trx, V.FEATURES, "_e", folds, vax)
        floor = 0.05 if log else 1.0
        s_tr, s_va = np.maximum(s_tr, floor), np.maximum(s_va, floor)
    else:
        s_tr, s_va = np.ones(len(tr)), np.ones(len(va))
    sc = np.abs(y_tr - p_tr) / s_tr
    f = tr.index.map(folds).to_numpy()

    def qhat(x):
        n = len(x)
        return float(np.quantile(x, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))
    q_tr = np.array([qhat(sc[f != k]) for k in f]); q_va = qhat(sc)
    for name, d, p, s, q in (("train_oof", tr, p_tr, s_tr, q_tr), ("val", va, p_va, s_va, q_va)):
        lo, hi = p - q * s, p + q * s
        if log:
            lo, hi = np.exp(lo), np.exp(hi)
        lo = np.maximum(lo, 0.0)
        y = d[d_true].to_numpy(float)
        ne = ~d["empty"].astype(bool).to_numpy()
        cross = (((lo <= 20) & (hi >= 20)) | ((lo <= 50) & (hi >= 50))) & ne
        out[name] = dict(coverage=float(((y >= lo) & (y <= hi))[ne].mean()), median_width=float(np.median((hi - lo)[ne])),
                         mean_width=float((hi - lo)[ne].mean()), share_flagged=float(cross.mean()), crosses=cross)
    return out


def auroc(score, label):
    from sklearn.metrics import roc_auc_score
    label = np.asarray(label, int)
    return float(roc_auc_score(label, score)) if 0 < label.sum() < len(label) else np.nan


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6f_voi_diagnostics"))
    for k, v in (("s5a", "s5a_answers"), ("s5d", "s5d_rescue"), ("s6b", "s6b_caliper_realism"),
                 ("s6d", "s6d_synoptic_report")):
        ap.add_argument(f"--{k}", default=str(ROOT / "outputs" / v))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    tabs, qcp, pred, folds = load(a)
    tr, va = tabs["train_oof"], tabs["val"]
    pd.set_option("display.width", 220)
    S = {s: int(np.ceil(V.BUDGET_FRAC * len(t))) * V.CLICK_S for s, t in tabs.items()}
    rep = {}

    # ------------------------------------------------------------------ D1 sanity
    d1 = []
    for split, t in tabs.items():
        ne = ~t["empty"].astype(bool)
        res = V.policies(t, qcp[split], pred[split], np.zeros(len(t), bool), S[split], n_random=1)
        cal_on_empty = {k: int(((r["act"] == "caliper") & ~ne.to_numpy()).sum()) for k, r in res.items()
                        if r["act"] is not None}
        d1.append(dict(split=split, n=len(t), n_empty_auto=int((~ne).sum()),
                       auto_stage_from_3d_vs_axial_truth=float((np.where(ne.to_numpy(), V.C.stage_of(t.d_auto3d), "T0")
                                                                == V.C.stage_of(t.d_expert_ax)).mean()),
                       auto_stage_from_axial_vs_axial_truth=float(t.st_auto_ax.mean()),
                       auto_stage_from_3d_vs_3d_truth=float(t.st_auto.mean()),
                       calipers_on_empty_masks=cal_on_empty))
    rep["D1"] = d1
    print("D1 sanity:\n" + json.dumps(d1, indent=1))
    print("spread estimator used by S6e: cross-fitted HistGradientBoosting regressor of |error| on mask-level "
          "features (QC features, diameters, distances to cut-offs, volume, lesions); NO TTA")

    # ------------------------------------------------------------------ D2 errors and interval variants
    q = []
    for split, t in tabs.items():
        for plane, da, dt in (("3d", "d_auto3d", "d_expert3d"), ("axial", "d_auto_ax", "d_expert_ax")):
            err = (t[dt] - t[da]).abs()
            for g, sel in (("dice>=0.5", t.dice >= 0.5), ("dice<0.5", t.dice < 0.5), ("all", t.dice.notna())):
                e = err[sel]
                q.append(dict(split=split, plane=plane, group=g, n=int(sel.sum()), p50=e.quantile(0.5),
                              p75=e.quantile(0.75), p90=e.quantile(0.9), within_5mm=float((e <= 5).mean())))
    Q = pd.DataFrame(q); Q.to_csv(out / "d2_error_quantiles.csv", index=False)
    print("\nD2 |d_expert - d_auto| (mm) by localisation quality:")
    print(Q.round(2).to_string(index=False))

    var = []
    for plane, da, dt in (("3d", "d_auto3d", "d_expert3d"), ("axial", "d_auto_ax", "d_expert_ax")):
        for log in (False, True):
            for norm in (False, True):
                for al in ALPHAS:
                    c = conformal_variant(tr, va, folds, da, dt, log, norm, al)
                    row = dict(plane=plane, scale="log" if log else "mm", sigma="normalised" if norm else "constant",
                               alpha=al)
                    for split in ("train_oof", "val"):
                        r = V.policies(tabs[split], qcp[split], pred[split], c[split]["crosses"], S[split],
                                       n_random=1)["conformal_router"]
                        row.update({f"{split}_coverage": c[split]["coverage"],
                                    f"{split}_median_width": c[split]["median_width"],
                                    f"{split}_mean_width": c[split]["mean_width"],
                                    f"{split}_flagged": c[split]["share_flagged"],
                                    f"{split}_router_stage": float(r["st"].mean()),
                                    f"{split}_router_all_fields": float(r["all"].mean())})
                    var.append(row)
    W = pd.DataFrame(var); W.to_csv(out / "d2_conformal_variants.csv", index=False)
    print("\nD2 conformal variants (plane x scale x sigma x alpha):")
    print(W.round(3).to_string(index=False))

    rk = []
    for split, t in tabs.items():
        p = pred[split]
        k = int(S[split] / V.CLICK_S)
        benefit = ((t.st_click - t.st_auto) > 0).to_numpy()
        scores = {"qc_risk": None, "p_wrong": 1 - p["st_auto"], "pred_click_gain": p["st_click"] - p["st_auto"],
                  "p_wrong_x_p_correct_after_click": (1 - p["st_auto"]) * p["st_click"]}
        for name, sc in scores.items():
            order = qcp[split] if sc is None else np.argsort(-sc, kind="mergesort")
            act = V.fill(order, np.full(len(t), "click", dtype=object), S[split])
            top = order[:k]
            if sc is None:
                sc = np.zeros(len(t)); sc[qcp[split]] = np.arange(len(t), 0, -1)
            rk.append(dict(split=split, ranking=name, k=k, t_stage=float(V.outcome(t, act, "st").mean()),
                           all_fields=float(V.outcome(t, act, "all").mean()),
                           precision_at_k=float(benefit[top].mean()), auroc_click_fixes_stage=auroc(sc, benefit),
                           n_benefit=int(benefit.sum())))
    K = pd.DataFrame(rk); K.to_csv(out / "d2_who_to_help.csv", index=False)
    print("\nD2 who to help (clicks only, S6e budget): ranking ablation")
    print(K.round(3).to_string(index=False))

    # ------------------------------------------------------------------ D3 cost-ratio sweep
    conf = V.conformal(tr, va, folds, "d_auto3d", "d_expert3d")[0]
    sw, be = [], {}
    old = V.CALIPER_S
    try:
        for ratio in sorted(set(RATIOS) | set(FINE)):
            V.CALIPER_S = V.CLICK_S * ratio
            for split, t in tabs.items():
                res = V.policies(t, qcp[split], pred[split], conf[split]["crosses"], S[split], n_random=1)
                for name, r in res.items():
                    if name == "random_click":
                        continue
                    sw.append(dict(split=split, ratio=ratio, caliper_s=V.CALIPER_S, policy=name,
                                   t_stage=float(r["st"].mean()), all_fields=float(r["all"].mean()),
                                   n_click=int((r["act"] == "click").sum()), n_caliper=int((r["act"] == "caliper").sum()),
                                   in_main_grid=ratio in RATIOS))
    finally:
        V.CALIPER_S = old
    SW = pd.DataFrame(sw); SW.to_csv(out / "d3_cost_ratio_sweep.csv", index=False)
    for split in tabs:
        for pol in ("voi_stage", "voi_u"):
            x = SW[(SW.split == split) & (SW.policy == pol) & (SW.n_caliper > 0)]
            be[f"{split}_{pol}"] = float(x.ratio.max()) if len(x) else None
    rep["D3_break_even_largest_ratio_with_calipers"] = be
    for split in tabs:
        x = SW[(SW.split == split) & SW.in_main_grid]
        print(f"\nD3 [{split}] T-stage by caliper/click cost ratio (budget {S[split]:.0f} s):")
        print(x.pivot_table(index="ratio", columns="policy", values="t_stage").round(3).to_string())
        print(f"D3 [{split}] All-Fields-Correct:")
        print(x.pivot_table(index="ratio", columns="policy", values="all_fields").round(3).to_string())
        print(f"D3 [{split}] calipers chosen:")
        print(x.pivot_table(index="ratio", columns="policy", values="n_caliper").to_string())
    print("\nD3 largest cost ratio at which VoI still chooses any caliper:", json.dumps(be))
    (out / "diagnostics.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"-> {out}  (EXPLORATORY: post hoc, not part of S6e's frozen claims)")


if __name__ == "__main__":
    main()
