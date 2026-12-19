"""S8a (E9a): mask metrics for the committee - Dice, Jaccard, HD95, normalised surface Dice - for the main arms.

Backbones x splits (development patients only; official test never read)
    segresnet  train_oof (1,080): S3g out-of-fold cases (seg, lab) + S3k B0_rad jury subsets
               val (120):         S3f cases + S3k B0_rad jury subsets
    nnunet     train_oof (1,080): S6k out-of-fold cases + S6k 'transfer' jury subsets (SegResNet-trained jury)
               val (120):         S6a nnunet1000 cases + S6a B0_rad (= transfer) subsets
Arms
    raw      the segmenter's own mask (probability > 0.5, every component; = lab > 0)
    largest  keep only the largest connected component (standard post-processing)
    jury     the radiomics jury's kept blobs
Metrics per patient (1 mm grid, so mm = voxels): Dice, Jaccard, HD95 (mm; undefined when the mask or the expert mask
is empty -> counted as 'empty' and left out of the HD95 mean), NSD at 2 mm.
Check: the jury's Dice must reproduce the Dice stored by S3k / S6k / S6a (printed as a parity line).
Usage (server, vlm env)
    python -u scripts/s8a_mask_metrics.py --cache_root ~/data --workers 16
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

ARMS = ["raw", "largest", "jury"]


def ids(v):
    return [] if pd.isna(v) or str(v) == "" else [int(float(x)) for x in str(v).split("+")]


def arm_masks(lab, kept):
    raw = lab > 0                                           # every component of prob > 0.5 (lab labels them all)
    if lab.max() > 0:
        sizes = np.bincount(lab.ravel())[1:]
        largest = lab == (int(np.argmax(sizes)) + 1)
    else:
        largest = np.zeros_like(raw)
    jury = np.isin(lab, kept) if kept else np.zeros_like(raw)
    return dict(raw=raw, largest=largest, jury=jury)


def metrics(pred, gt):
    from cids.eval.metrics import dice, hd95, nsd
    d = dice(pred, gt)
    return dict(dice=d, jaccard=d / (2 - d), hd95=hd95(pred, gt), nsd=nsd(pred, gt, 2.0),
                empty=int(not pred.any()), pred_ml=float(pred.sum() / 1000))


def _job(job):
    from cids.data.cache import load_case
    backbone, split, cid, cache_path, case_path, kept = job
    _, gt = load_case(cache_path); gt = gt > 0
    c = np.load(case_path)
    if c["lab"].shape != gt.shape:
        raise SystemExit(f"{cid}: case {c['lab'].shape} vs cache {gt.shape}")
    rows = []
    for arm, m in arm_masks(c["lab"], kept).items():
        rows.append(dict(backbone=backbone, split=split, cache_id=cid, arm=arm, **metrics(m, gt)))
    return rows


def sources(a):
    s3k = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    s6k = pd.read_csv(Path(a.s6k).expanduser() / "per_patient.csv")
    s6a = pd.read_csv(Path(a.s6a).expanduser() / "per_patient_subsets.csv")
    s6a = s6a[s6a.backbone == "nnunet1000"]
    return [
        ("segresnet", "train_oof", s3k[s3k.split == "train_oof"], "B0_rad_subset", "B0_rad_dice", Path(a.s3g_cases)),
        ("segresnet", "val", s3k[s3k.split == "val"], "B0_rad_subset", "B0_rad_dice", Path(a.s3f_cases)),
        ("nnunet", "train_oof", s6k[s6k.split == "train_oof"], "transfer_subset", "transfer_dice",
         Path(a.s6k).expanduser() / "cases"),
        ("nnunet", "val", s6a, "B0_rad_subset", "B0_rad_dice", Path(a.s6a).expanduser() / "cases" / "nnunet1000"),
    ]


def summarise(df):
    rows = []
    for (b, s, arm), g in df.groupby(["backbone", "split", "arm"], sort=False):
        h = g.hd95.dropna()
        rows.append(dict(backbone=b, split=s, arm=arm, n=len(g), dice=g.dice.mean(), jaccard=g.jaccard.mean(),
                         hd95_mean=h.mean(), hd95_median=h.median(), hd95_n=len(h), empty=int(g["empty"].sum()),
                         nsd_2mm=g.nsd.mean(), dice_lt_0_1=int((g.dice < 0.1).sum())))
    return pd.DataFrame(rows)


def paired(df, B=5000, seed=0):
    out = []
    for (b, s), g in df.groupby(["backbone", "split"], sort=False):
        w = g.pivot(index="cache_id", columns="arm")
        for other in ("raw", "largest"):
            for m in ("dice", "jaccard", "hd95"):
                x, y = w[(m, "jury")], w[(m, other)]
                ok = x.notna() & y.notna()
                d = (x[ok] - y[ok]).to_numpy()
                idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
                bs = d[idx].mean(1)
                out.append(dict(backbone=b, split=s, comparison=f"jury vs {other}", metric=m, n=int(ok.sum()),
                                diff=float(d.mean()), ci_lo=float(np.percentile(bs, 2.5)),
                                ci_hi=float(np.percentile(bs, 97.5)), median_diff=float(np.median(d))))
    return pd.DataFrame(out)


def main(argv=None):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s6k", default=str(ROOT / "outputs" / "s6k_nnunet_oof_jury"))
    ap.add_argument("--s6a", default=str(ROOT / "outputs" / "s6a_jury_plugin"))
    ap.add_argument("--s3g_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--s3f_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s8a_mask_metrics"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="patients per source (tests / smoke)")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    cache = {}
    for split in ("train", "val"):
        cache.update(dict(require_cases(sp, Path(root), split)))        # never 'test'
    jobs, ref = [], {}
    pre = out / "per_patient.csv"
    for b, s, pp, col, dcol, cdir in sources(a):
        pp = pp.head(a.limit) if a.limit else pp
        miss = [c for c in pp.cache_id if not (cdir.expanduser() / f"{c}.npz").exists()]
        if miss:
            raise SystemExit(f"{b}/{s}: {len(miss)} case files missing in {cdir}, e.g. {miss[:3]}")
        for r in pp.itertuples(index=False):
            c = r.cache_id
            jobs.append((b, s, c, str(cache[c]), str(cdir.expanduser() / f"{c}.npz"), ids(getattr(r, col))))
            ref[(b, s, c)] = float(getattr(r, dcol))
    t0 = time.time()
    if pre.exists() and not a.recompute and len(pd.read_csv(pre)) == len(jobs) * len(ARMS):
        print(f"S8a | reusing {pre} ({len(jobs)} jobs already computed; --recompute to redo)", flush=True)
        df = pd.read_csv(pre)
    else:
        print(f"S8a | {len(jobs)} patient x backbone x split jobs on {a.workers} workers", flush=True)
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(_job, jobs, chunksize=4), 1):
                rows += r
                if i % 200 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
        df = pd.DataFrame(rows); df.to_csv(pre, index=False)
    j = df[df.arm == "jury"]
    par = max(abs(r.dice - ref[(r.backbone, r.split, r.cache_id)]) for r in j.itertuples())
    print(f"parity: jury Dice vs stored jury Dice, max |difference| {par:.2e}" + ("  OK" if par < 1e-6 else "  CHECK"))
    sm, cp = summarise(df), paired(df)
    sm.to_csv(out / "summary.csv", index=False); cp.to_csv(out / "comparisons.csv", index=False)
    (out / "parity.json").write_text(json.dumps(dict(max_abs_dice_diff=par), indent=1))
    pd.set_option("display.width", 220)
    print("\nmask metrics (HD95 in mm over patients with a non-empty mask; 'empty' = empty predicted masks):")
    print(sm.round(3).to_string(index=False))
    print("\njury minus other arm (paired bootstrap 95% CI; HD95: negative = better):")
    print(cp.round(3).to_string(index=False))
    print(f"-> {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
