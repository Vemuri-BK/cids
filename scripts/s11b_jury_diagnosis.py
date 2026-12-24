"""S11b (A1b): why does the radiomics jury drop the real tumour? (descriptive diagnosis for the jury / QC fix)

Uses the S11a failure audit and the saved out-of-fold candidate table + jury scores (1,080 training patients; CPU;
official test never read). No model is fitted here.

Problem patients: jury Dice < 0.1 with cause 'dropped_by_jury' (a candidate touched the tumour, none was kept).
Reference patients: >= 2 candidates, a tumour candidate kept, jury Dice >= 0.5 (the jury chose correctly).
For each patient the pair compared is
    tumour blob  = the candidate with the largest overlap with the expert mask
    rival blob   = problem: the highest-scoring KEPT false blob | reference: the highest-scoring DROPPED false blob
Outputs (<out>)
    groups_median.csv   median of every jury clue for tumour-kept / tumour-dropped / false-kept / false-dropped blobs
    pair_flips.csv      per clue: share of pairs where the tumour's value is higher than the rival's, in problem vs
                        reference pairs; a large change marks a clue that points the wrong way in the problem cases
    trigger.csv         candidate triggers for a safer rule / QC alarm: is the tumour the best-scoring dropped blob?
                        best dropped score, dropped-the-largest flag - problem vs reference
    summary.json
Usage (server, cids env, after s11a)
    python -u scripts/s11b_jury_diagnosis.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINDER = ["rank", "n_cand", "log_seg_ml", "rel_size", "is_largest", "seg_prob_mean", "seg_prob_max"]
RAD = ["rad_elongation", "rad_flatness", "rad_sphericity", "rad_solidity", "rad_surf_to_vol", "rad_ring_cnr",
       "rad_ring_ratio", "rad_rim_minus_core", "rad_local_z_sub", "rad_rel_enh", "rad_sub_entropy", "rad_sub_iqr",
       "rad_sub_skew", "rad_edge_sharpness", "rad_dist_to_dom_mm"]
REL = ["rel_seg_prob", "rel_ring_cnr"]
CLUES = FINDER + RAD + REL


def auc(pos, neg):
    """P(score of a positive > score of a negative), ties 1/2."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def pick_pair(c, problem):
    """c: one patient's candidates with columns k, on_tumour, inter_vox, score, kept. Returns (tumour, rival) rows."""
    t = c[c.on_tumour > 0]
    f = c[c.on_tumour == 0]
    if t.empty or f.empty:
        return None
    tum = t.sort_values("inter_vox", ascending=False).iloc[0]
    pool = f[f.kept] if problem else f[~f.kept]
    if pool.empty:
        return None
    return tum, pool.sort_values("score", ascending=False).iloc[0]


def triggers(c):
    """Patient-level signals a safer rule / QC could use (no reference information)."""
    d = c[~c.kept]
    best_drop = d.sort_values("score", ascending=False).iloc[0] if len(d) else None
    tum_k = set(c.loc[c.on_tumour > 0, "k"])
    return dict(best_dropped_score=float(best_drop.score) if best_drop is not None else 0.0,
                best_dropped_is_tumour=int(best_drop is not None and best_drop.k in tum_k),
                dropped_largest=int(bool(((c["rank"] == 0) & ~c.kept).any())),
                n_cand=int(len(c)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(ROOT / "outputs" / "s3n_qc"))
    ap.add_argument("--s11a", default=str(ROOT / "outputs" / "s11a_failure_audit"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11b_jury_diagnosis"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    tab = pd.read_csv(Path(a.s3k) / "train_oof_table.csv")
    tab = tab[tab.k >= 0]                     # k = -1: placeholder row of a patient with no candidate at all
    miss = [c for c in CLUES if c not in tab.columns]
    if miss:
        raise SystemExit(f"clues missing from the candidate table: {miss}")
    pp = pd.read_csv(Path(a.s3k) / "per_patient.csv")
    pp = pp[pp.split == "train_oof"].set_index("cache_id")
    js = pd.read_csv(Path(a.s3n) / "jury_scores.csv")
    js = js[js.split == "train_oof"][["cache_id", "k", "score", "kept"]]
    fa = pd.read_csv(Path(a.s11a) / "failures.csv")
    cand = tab.merge(js, on=["cache_id", "k"], how="left", validate="one_to_one")
    if cand.score.isna().any():
        raise SystemExit(f"{int(cand.score.isna().sum())} candidates have no jury score")
    cand["kept"] = cand.kept.astype(bool)

    problem = set(fa.loc[fa.cause == "dropped_by_jury", "cache_id"])
    harmed = set(fa.loc[(fa.cause == "dropped_by_jury") & (fa.state == "harmed"), "cache_id"])
    g = dict(list(cand.groupby("cache_id")))
    reference = {cid for cid, c in g.items() if cid not in problem and len(c) >= 2
                 and ((c.on_tumour > 0) & c.kept).any() and pp.loc[cid, "B0_rad_dice"] >= 0.5}

    # 1. medians of every clue for the four blob groups (all patients)
    grp = np.select([(cand.on_tumour > 0) & cand.kept, (cand.on_tumour > 0) & ~cand.kept,
                     (cand.on_tumour == 0) & cand.kept], ["tumour_kept", "tumour_dropped", "false_kept"],
                    "false_dropped")
    cand["group"] = grp
    med = cand.groupby("group")[CLUES + ["score"]].median().T
    med.to_csv(out / "groups_median.csv")

    # 2. pairwise flips: tumour vs rival, problem vs reference
    pairs = {"problem": [], "reference": []}
    for name, ids in (("problem", problem), ("reference", reference)):
        for cid in sorted(ids):
            pr = pick_pair(g[cid], problem=(name == "problem"))
            if pr is not None:
                pairs[name].append(pr)
    rows = []
    for clue in CLUES + ["score"]:
        r = dict(clue=clue)
        for name, pl in pairs.items():
            t = np.array([p[0][clue] for p in pl], float); v = np.array([p[1][clue] for p in pl], float)
            ok = ~np.isnan(t) & ~np.isnan(v)
            r[f"{name}_n"] = int(ok.sum())
            r[f"{name}_tumour_higher"] = float((t[ok] > v[ok]).mean()) if ok.any() else np.nan
            r[f"{name}_median_diff"] = float(np.median(t[ok] - v[ok])) if ok.any() else np.nan
        r["flip"] = r["reference_tumour_higher"] - r["problem_tumour_higher"]
        rows.append(r)
    fl = pd.DataFrame(rows).sort_values("flip", key=lambda s: s.abs(), ascending=False)
    fl.to_csv(out / "pair_flips.csv", index=False)

    # 3. triggers for a safer rule / QC alarm (patient level; no reference information used)
    trows = []
    for cid, c in g.items():
        if cid in problem or cid in reference:
            trows.append(dict(cache_id=cid, group="problem" if cid in problem else "reference",
                              harmed=int(cid in harmed), **triggers(c)))
    tr = pd.DataFrame(trows)
    tr.to_csv(out / "trigger.csv", index=False)
    P, R = tr[tr.group == "problem"], tr[tr.group == "reference"]
    summ = dict(
        note="descriptive; SegResNet train_oof; test not read",
        n_problem=len(problem), n_problem_harmed=len(harmed), n_reference=len(reference),
        n_pairs=dict(problem=len(pairs["problem"]), reference=len(pairs["reference"])),
        tumour_is_best_dropped=dict(problem=float(P.best_dropped_is_tumour.mean()) if len(P) else None,
                                    reference_second_best_is_false=float(1 - R.best_dropped_is_tumour.mean())
                                    if len(R) else None),
        best_dropped_score_median=dict(problem=float(P.best_dropped_score.median()) if len(P) else None,
                                       reference=float(R.best_dropped_score.median()) if len(R) else None),
        best_dropped_score_auc_problem_vs_reference=auc(P.best_dropped_score, R.best_dropped_score),
        dropped_largest=dict(problem=float(P.dropped_largest.mean()) if len(P) else None,
                             reference=float(R.dropped_largest.mean()) if len(R) else None),
        top_flipped_clues=fl.head(8)[["clue", "problem_tumour_higher", "reference_tumour_higher",
                                      "flip"]].to_dict("records"))
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))

    pd.set_option("display.width", 160)
    print(f"problem patients (dropped by jury): {len(problem)} (harmed {len(harmed)}) | reference: {len(reference)}")
    print("\nclues that point the wrong way (share of pairs where the tumour's value is higher than the rival's):")
    print(fl.head(12)[["clue", "problem_tumour_higher", "reference_tumour_higher", "flip",
                       "problem_median_diff", "reference_median_diff"]].round(3).to_string(index=False))
    print("\nmedians by blob group:\n" + med.round(3).to_string())
    print("\ntriggers:")
    for k in ("tumour_is_best_dropped", "best_dropped_score_median", "best_dropped_score_auc_problem_vs_reference",
              "dropped_largest"):
        print(f"  {k}: {summ[k]}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
