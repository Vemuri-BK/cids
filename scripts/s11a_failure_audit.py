"""S11a (A1): failure audit of the radiomics jury - who is harmed, who is rescued, and why (descriptive, no rule).

Question: on the 1,080 out-of-fold training patients, mean Dice rises with the jury (all blobs 0.698 -> jury 0.753) but
complete failures (Dice < 0.1) rise too (28 -> 60). Which patients change, and what causes each jury failure?

Inputs (saved results only; CPU; official test never read)
    s8a  per_patient.csv        Dice per patient for arms raw / largest / jury (segresnet + nnunet, train_oof)
    s3k  train_oof_table.csv    every candidate blob: rank, size, overlap with the expert mask (inter_vox, on_tumour)
    s3k  per_patient.csv        B0_rad_subset / B0_rad_dice (the jury's kept blobs; parity check)
    s3n  jury_scores.csv        out-of-fold jury score per candidate, the fold's threshold, kept flag, outer fold
    s3n  train_oof_review.csv   QC risk (risk_baseline) and empty flag per patient
    configs/splits.csv          source collection per patient
Cause of each jury failure (SegResNet, Dice < 0.1), checked in this order
    missed_by_segmenter   no tumour voxel in any SegResNet component (all-blobs Dice == 0)
    found_but_filtered    the tumour touches a SegResNet component, but no candidate (>= 0.1 ml, top 5) touches it
    dropped_by_jury       a candidate touches the tumour, but the jury kept none of them
    kept_but_poor         a kept candidate touches the tumour, but the delivered Dice is still < 0.1
QC queue: empty masks first, then highest risk_baseline; size = round(budget x patients) (default 10%).
Outputs (<out>): transitions.csv, failures.csv, cause_summary.csv, harmed_detail.csv, qc_capture.csv, summary.json
Usage (server, cids env)
    python -u scripts/s11a_failure_audit.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAUSES = ["missed_by_segmenter", "found_but_filtered", "dropped_by_jury", "kept_but_poor"]


def ids(v):
    return set() if pd.isna(v) or str(v) == "" else {int(float(x)) for x in str(v).split("+")}


def transition(before, after, thr):
    """before / after: Dice Series indexed by cache_id (same patients). Returns counts of the four states."""
    b, a = before < thr, after < thr
    return dict(stays_ok=int((~b & ~a).sum()), rescued=int((b & ~a).sum()), harmed=int((~b & a).sum()),
                stays_failed=int((b & a).sum()), before_failed=int(b.sum()), after_failed=int(a.sum()))


def classify(raw_dice, cands, kept):
    """cands: DataFrame of one patient's candidates (k, on_tumour); kept: set of kept k."""
    tum = set(cands.loc[cands.on_tumour > 0, "k"].astype(int))
    if raw_dice <= 0:
        return "missed_by_segmenter"
    if not tum:
        return "found_but_filtered"
    if not (tum & kept):
        return "dropped_by_jury"
    return "kept_but_poor"


def tumour_candidate(cands, scores):
    """Facts about the candidate that overlaps the tumour most (or None)."""
    t = cands[cands.on_tumour > 0]
    if t.empty:
        return {}
    r = t.sort_values("inter_vox", ascending=False).iloc[0]
    s = scores.set_index("k")
    k = int(r.k)
    sc = float(s.loc[k, "score"]) if k in s.index else np.nan
    th = float(s.threshold.iloc[0]) if len(s) else np.nan
    kept_scores = s.loc[s.kept.astype(bool), "score"] if len(s) else pd.Series(dtype=float)
    return dict(tum_k=k, tum_rank=int(r["rank"]), tum_ml=float(r.size_vox) / 1000, tum_is_largest=int(r["rank"] == 0),
                tum_cover=float(r.inter_vox / max(r.gt_vox, 1)), tum_score=sc, threshold=th, tum_margin=sc - th,
                top_kept_score=float(kept_scores.max()) if len(kept_scores) else np.nan)


def qc_queue(review, budget):
    n = int(round(budget * len(review)))
    order = review.sort_values(["is_empty", "risk_baseline"], ascending=[False, False])
    return set(order.cache_id.head(n)), n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s8a", default=str(ROOT / "outputs" / "s8a_mask_metrics" / "per_patient.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(ROOT / "outputs" / "s3n_qc"))
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11a_failure_audit"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    pm = pd.read_csv(a.s8a)
    pm = pm[pm.split == "train_oof"]
    tab = pd.read_csv(Path(a.s3k) / "train_oof_table.csv")
    pp = pd.read_csv(Path(a.s3k) / "per_patient.csv", dtype={"B0_rad_subset": str})
    pp = pp[pp.split == "train_oof"].set_index("cache_id")
    js = pd.read_csv(Path(a.s3n) / "jury_scores.csv")
    js = js[js.split == "train_oof"]
    rv = pd.read_csv(Path(a.s3n) / "train_oof_review.csv")
    coll = pd.read_csv(a.splits).set_index("cache_id").collection

    # ---- transitions (both backbones) ----
    trows = []
    for bb, g in pm.groupby("backbone"):
        w = g.pivot(index="cache_id", columns="arm", values="dice")
        for before in ("raw", "largest"):
            for thr in (0.1, 0.5):
                trows.append(dict(backbone=bb, before=before, after="jury", threshold=thr, n=len(w),
                                  **transition(w[before], w["jury"], thr)))
    pd.DataFrame(trows).to_csv(out / "transitions.csv", index=False)

    # ---- SegResNet: parity + causes ----
    w = pm[pm.backbone == "segresnet"].pivot(index="cache_id", columns="arm", values="dice")
    if set(w.index) != set(pp.index):
        raise SystemExit("s8a and s3k per-patient tables hold different patients")
    par = float((w["jury"] - pp.loc[w.index, "B0_rad_dice"]).abs().max())
    kept_js = js[js.kept.astype(bool)].groupby("cache_id").k.apply(lambda s: set(s.astype(int)))
    mism = [c for c in w.index if kept_js.get(c, set()) != ids(pp.loc[c, "B0_rad_subset"])]
    if par > 1e-6 or mism:
        raise SystemExit(f"parity failed: max |Dice diff| {par:.2e}, kept-set mismatches {len(mism)} {mism[:5]}")

    queue, qn = qc_queue(rv, a.budget)
    tg, sg = dict(list(tab.groupby("cache_id"))), dict(list(js.groupby("cache_id")))
    frows = []
    for cid in w.index:
        d_raw, d_lar, d_j = w.loc[cid, "raw"], w.loc[cid, "largest"], w.loc[cid, "jury"]
        if d_j >= 0.1 and d_raw >= 0.1:
            continue
        cands = tg.get(cid, pd.DataFrame(columns=["k", "on_tumour", "inter_vox", "gt_vox", "size_vox", "rank"]))
        sc = sg.get(cid, pd.DataFrame(columns=["k", "score", "threshold", "kept", "outer_fold"]))
        kept = ids(pp.loc[cid, "B0_rad_subset"])
        state = ("stays_failed" if d_raw < 0.1 else "harmed") if d_j < 0.1 else "rescued"
        frows.append(dict(cache_id=cid, collection=coll.get(cid, ""), state=state,
                          outer_fold=int(sc.outer_fold.iloc[0]) if len(sc) else -1,
                          dice_raw=d_raw, dice_largest=d_lar, dice_jury=d_j, n_cand=len(cands), n_kept=len(kept),
                          cause=classify(d_raw, cands, kept) if d_j < 0.1 else "",
                          in_qc_queue=int(cid in queue), **tumour_candidate(cands, sc)))
    f = pd.DataFrame(frows)
    f.to_csv(out / "failures.csv", index=False)

    jf = f[f.dice_jury < 0.1]
    cs = (jf.groupby(["state", "cause"]).size().unstack(fill_value=0).reindex(columns=CAUSES, fill_value=0))
    cs.loc["all"] = cs.sum()
    cs.to_csv(out / "cause_summary.csv")
    h = f[f.state == "harmed"]
    h.to_csv(out / "harmed_detail.csv", index=False)

    qrows = []
    for name, sub in (("all jury failures", jf), ("harmed (new)", h), ("stays failed", f[f.state == "stays_failed"])):
        qrows.append(dict(group=name, n=len(sub), in_queue=int(sub.in_qc_queue.sum()),
                          missed_by_queue=int(len(sub) - sub.in_qc_queue.sum())))
    for c in CAUSES:
        sub = jf[jf.cause == c]
        qrows.append(dict(group=f"cause: {c}", n=len(sub), in_queue=int(sub.in_qc_queue.sum()),
                          missed_by_queue=int(len(sub) - sub.in_qc_queue.sum())))
    pd.DataFrame(qrows).to_csv(out / "qc_capture.csv", index=False)

    summ = dict(
        note="descriptive audit, SegResNet train_oof (1,080); test not read",
        parity_max_abs_dice_diff=par, qc_budget=a.budget, qc_queue_size=qn,
        transitions=trows,
        causes=jf.cause.value_counts().reindex(CAUSES, fill_value=0).astype(int).to_dict(),
        harmed_by_fold=h.groupby("outer_fold").size().astype(int).to_dict() if len(h) else {},
        threshold_by_fold=js.groupby("outer_fold").threshold.first().to_dict(),
        harmed_by_collection=h.groupby("collection").size().astype(int).to_dict() if len(h) else {},
        harmed_tumour_candidate=dict(
            median_rank=float(h.tum_rank.median()) if "tum_rank" in h and len(h) else None,
            share_largest=float(h.tum_is_largest.mean()) if "tum_is_largest" in h and len(h) else None,
            median_ml=float(h.tum_ml.median()) if "tum_ml" in h and len(h) else None,
            median_margin=float(h.tum_margin.median()) if "tum_margin" in h and len(h) else None),
        qc_capture=qrows)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))

    print(pd.DataFrame(trows).to_string(index=False))
    print("\njury failures (Dice < 0.1) by state x cause:\n" + cs.to_string())
    print("\nQC queue capture:\n" + pd.DataFrame(qrows).to_string(index=False))
    print(f"\nharmed by fold: {summ['harmed_by_fold']}  | fold thresholds: {summ['threshold_by_fold']}")
    print(f"harmed tumour candidate: {summ['harmed_tumour_candidate']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
