"""S11C: give the jury's best rejected blob a second chance (safer selection rule; no retraining).

Finding behind it (S11b): in 27 of the 36 patients where the jury dropped the tumour, the tumour was the
highest-scoring REJECTED candidate (median score 0.31 vs 0.07 in correctly handled patients).
Rule tested: keep the jury's blobs as now, and ALSO keep the best rejected candidate when its out-of-fold jury score
is >= tau2. tau2 grid: 0.10, 0.15, 0.20, 0.25, 0.30, 0.35 (+ 'none' = current jury).
Fair choice of tau2 (cross-fitted): for each outer fold, tau2 is chosen on the OTHER four folds' patients by the
pre-specified objective 'fewest Dice < 0.1, subject to mean Dice >= that subset's current-jury mean - 0.005'
ties -> higher mean Dice, then the larger tau2; 'none' if no tau2 qualifies, then applied to the held-out fold. The full curve is reported as description only.
Pre-registered rule on the cross-fitted result (written to decision_rule.json before any metric is computed):
    PASS if  Dice < 0.1 count <= 45   (current 60, >= 25% fewer)
        and  mean Dice >= current - 0.005
        and  Dice < 0.5 count <= 151  (current 137, at most +10%)
Data: SegResNet out-of-fold, 1,080 training patients (S3g masks, S3k candidates, S3n out-of-fold jury scores);
official test never read. Metrics as S8a (Dice, Jaccard, HD95, NSD 2 mm, empty) + added false volume.
Outputs (<out>): decision_rule.json, per_patient.csv, curve.csv, crossfit.csv, verdict.json
Usage (server, cids env)
    python -u scripts/s11c_recovery.py --cache_root ~/data --workers 16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
RULE = dict(max_fail01=45, max_mean_drop=0.005, max_fail05=151, inner_max_mean_drop=0.005,
            bootstrap=5000, seed=0, note="pre-registered 24 Dec 2026 before any S11C metric was computed")


def ids(v):
    return set() if pd.isna(v) or str(v) == "" else {int(float(x)) for x in str(v).split("+")}


def best_rejected(scores, kept):
    """scores: DataFrame (k, score) of one patient; kept: set. Returns (k, score) of the best rejected or (None, nan)."""
    r = scores[~scores.k.isin(kept) & (scores.k >= 0)]
    if r.empty:
        return None, float("nan")
    b = r.sort_values("score", ascending=False).iloc[0]
    return int(b.k), float(b.score)


def _job(job):
    from cids.data.cache import load_case
    from s8a_mask_metrics import metrics
    cid, cache_path, case_path, kept, bk = job
    _, gt = load_case(cache_path); gt = gt > 0
    lab = np.load(case_path)["lab"]
    if lab.shape != gt.shape:
        raise SystemExit(f"{cid}: case {lab.shape} vs cache {gt.shape}")
    base = np.isin(lab, sorted(kept)) if kept else np.zeros_like(gt)
    row = dict(cache_id=cid, **{f"base_{k}": v for k, v in metrics(base, gt).items()})
    if bk is not None:
        add = lab == bk
        rec = base | add
        row.update({f"rec_{k}": v for k, v in metrics(rec, gt).items()})
        row.update(added_ml=float(add.sum() / 1000), added_on_tumour=int((add & gt).any()))
    return row


def apply(pp, tau):
    """Per-patient metrics when the best rejected blob is kept for score >= tau (tau None = current jury)."""
    use = pp.best_rej_score.notna() & (pp.best_rej_score >= tau) if tau is not None else pd.Series(False, pp.index)
    out = pd.DataFrame(index=pp.index)
    for m in ("dice", "jaccard", "hd95", "nsd", "empty"):
        out[m] = np.where(use, pp[f"rec_{m}"], pp[f"base_{m}"])
    out["recovered"] = use.astype(int)
    out["recovered_true"] = (use & (pp.added_on_tumour == 1)).astype(int)
    out["added_false_ml"] = np.where(use & (pp.added_on_tumour == 0), pp.added_ml, 0.0)
    return out


def summary(d):
    h = d.hd95.dropna()
    return dict(n=len(d), dice=float(d.dice.mean()), jaccard=float(d.jaccard.mean()), hd95_mean=float(h.mean()),
                hd95_median=float(h.median()), nsd=float(d.nsd.mean()), fail01=int((d.dice < 0.1).sum()),
                fail05=int((d.dice < 0.5).sum()), recovered=int(d.recovered.sum()),
                recovered_true=int(d.recovered_true.sum()), added_false_ml_total=float(d.added_false_ml.sum()))


def choose_tau(pp):
    """Pre-specified objective on a patient subset: fewest Dice < 0.1 with mean Dice >= current - drop;
    ties -> higher mean Dice, then the larger (more conservative) tau. None if no tau lowers the failures."""
    ref = apply(pp, None)
    floor, f_ref = ref.dice.mean() - RULE["inner_max_mean_drop"], int((ref.dice < 0.1).sum())
    cands = []
    for t in GRID:
        d = apply(pp, t)
        f = int((d.dice < 0.1).sum())
        if d.dice.mean() >= floor and f < f_ref:
            cands.append((f, -d.dice.mean(), -t))
    return -min(cands)[2] if cands else None


def boot(x, y, B, seed):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main(argv=None):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(ROOT / "outputs" / "s3n_qc"))
    ap.add_argument("--s3g_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11c_recovery"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N patients (smoke test)")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(dict(rule=RULE, grid=GRID), indent=1))

    pp = pd.read_csv(Path(a.s3k) / "per_patient.csv", dtype={"B0_rad_subset": str})
    pp = pp[pp.split == "train_oof"].set_index("cache_id")
    js = pd.read_csv(Path(a.s3n) / "jury_scores.csv")
    js = js[js.split == "train_oof"]
    folds = js.groupby("cache_id").outer_fold.first()
    sg = dict(list(js.groupby("cache_id")))
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    cache = dict(require_cases(sp, Path(root), "train"))
    cdir = Path(a.s3g_cases).expanduser()
    cids = list(pp.index)[: a.limit] if a.limit else list(pp.index)
    jobs, meta = [], []
    for c in cids:
        kept = ids(pp.loc[c, "B0_rad_subset"])
        sc = sg.get(c, pd.DataFrame(columns=["k", "score"]))
        bk, bs = best_rejected(sc, kept)
        if not (cdir / f"{c}.npz").exists():
            raise SystemExit(f"missing case file {cdir / (c + '.npz')}")
        jobs.append((c, str(cache[c]), str(cdir / f"{c}.npz"), kept, bk))
        meta.append(dict(cache_id=c, outer_fold=int(folds.get(c, -1)), best_rej_k=bk, best_rej_score=bs,
                         stored_dice=float(pp.loc[c, "B0_rad_dice"])))
    t0 = time.time()
    print(f"S11C | {len(jobs)} patients on {a.workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_job, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(meta).merge(pd.DataFrame(rows), on="cache_id").set_index("cache_id")
    par = float((df.base_dice - df.stored_dice).abs().max())
    print(f"parity: current-jury Dice vs stored S3k Dice, max |diff| {par:.2e}" + ("  OK" if par < 1e-6 else ""))
    if par > 1e-6:
        raise SystemExit("parity failed: the rebuilt current-jury masks do not match S3k")
    df.to_csv(out / "per_patient.csv")

    ref = apply(df, None)
    curve = [dict(tau2="none", **summary(ref))] + [dict(tau2=t, **summary(apply(df, t))) for t in GRID]
    pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)

    parts, chosen = [], {}
    for f in sorted(df.outer_fold.unique()):
        t = choose_tau(df[df.outer_fold != f])
        chosen[int(f)] = t
        parts.append(apply(df[df.outer_fold == f], t))
    cf = pd.concat(parts).loc[df.index]
    cf.assign(outer_fold=df.outer_fold).to_csv(out / "crossfit.csv")
    s_ref, s_cf = summary(ref), summary(cf)
    md, lo, hi = boot(cf.dice, ref.dice, RULE["bootstrap"], RULE["seed"])
    full = len(df) == len(pp)
    passed = bool(full and s_cf["fail01"] <= RULE["max_fail01"]
                  and s_cf["dice"] >= s_ref["dice"] - RULE["max_mean_drop"] and s_cf["fail05"] <= RULE["max_fail05"])
    ver = dict(note="SegResNet train_oof; test not read", full_run=full, parity=par, chosen_tau2_by_fold=chosen,
               current=s_ref, crossfit=s_cf, dice_diff=md, dice_diff_ci95=[lo, hi],
               rescued_fail01=int(((ref.dice < 0.1) & (cf.dice >= 0.1)).sum()),
               new_fail01=int(((ref.dice >= 0.1) & (cf.dice < 0.1)).sum()),
               verdict=("PASS" if passed else "FAIL") if full else "SMOKE (no verdict)")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))

    pd.set_option("display.width", 160)
    print("\ncurve (description only; the verdict uses the cross-fitted choice):")
    print(pd.DataFrame(curve).round(4).to_string(index=False))
    print(f"\ncross-fitted tau2 per fold: {chosen}")
    print(f"current : Dice {s_ref['dice']:.4f} | <0.1 {s_ref['fail01']} | <0.5 {s_ref['fail05']}")
    print(f"S11C    : Dice {s_cf['dice']:.4f} | <0.1 {s_cf['fail01']} | <0.5 {s_cf['fail05']} | recovered "
          f"{s_cf['recovered']} (true {s_cf['recovered_true']}) | rescued {ver['rescued_fail01']}, "
          f"new failures {ver['new_fail01']}")
    print(f"Dice difference {md:+.4f} [{lo:+.4f}, {hi:+.4f}]  ->  {ver['verdict']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
