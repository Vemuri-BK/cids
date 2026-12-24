"""S15a (descriptive): what does the jury keep instead of the tumour? Visual audit of the 'dropped by jury' failures.

For every S11a jury failure with cause dropped_by_jury (SegResNet found the tumour, the jury kept none of it; ~36
training out-of-fold patients) this draws, on the subtraction image (post1 - pre):
    panel 1  axial slice through the expert tumour: expert outline (green), tumour candidate(s) the jury dropped
             (yellow), blobs the jury kept (red)
    panel 2  axial slice through the largest kept (false) blob
    panel 3  maximum-intensity projection along the axial axis with all outlines projected
and writes per-patient hints to help label the kept false blob: volume, distance to the tumour, same / other breast
(midline of the body), elongation and sphericity (pyradiomics conventions: low elongation = tubular), SegResNet mean
probability and mean enhancement of kept blob vs dropped tumour, a suggested category (other breast / near the
tumour (< 15 mm, fragment or satellite) / tubular (vessel-like: elongation < 0.4) / other enhancing tissue). The
suggestion is a hint only: the category used in the paper is the one assigned by looking at the pictures.
Development data only; official test never read. No model is run.
Outputs (<out>): cases/<cid>.png, contact_sheet.png (MIPs of all cases), audit.csv (hints + empty 'category_visual')
Usage (server, cids env)
    python -u scripts/s15a_visual_audit.py --cache_root ~/data
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
AX = 2                                        # cache is canonical RAS at 1 mm: axis 2 = superior-inferior (axial)


def kept_ids(s):
    if s is None or (isinstance(s, float) and math.isnan(s)) or str(s).strip() in ("", "nan"):
        return []
    return [int(float(x)) for x in str(s).split("+")]


def centroid(m):
    idx = np.argwhere(m)
    return idx.mean(0) if len(idx) else np.full(3, np.nan)


def suggest(row):
    if row.kept_other_breast:
        return "other breast"
    if row.dist_kept_tumour_mm < 15:
        return "near the tumour"
    if row.kept_elongation < 0.4:
        return "tubular (vessel-like)"
    return "other enhancing tissue"


def window(img):
    lo, hi = np.percentile(img[img > 0], [1, 99.5]) if (img > 0).any() else (0, 1)
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def draw(ax, sub, gt, tum, kept, title):
    ax.imshow(window(sub).T, cmap="gray", origin="lower")
    for m, c in ((gt, "lime"), (tum, "yellow"), (kept, "red")):
        if m.any():
            ax.contour(m.T.astype(float), levels=[0.5], colors=c, linewidths=0.8)
    ax.set_title(title, fontsize=7); ax.axis("off")


def main(argv=None):
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s11a", default=str(O / "s11a_failure_audit" / "failures.csv"))
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--cases", default=str(O / "s3g_oof_masks" / "cases"))
    ap.add_argument("--features", default=str(O / "s3g_oof_masks" / "train_features.csv"))
    ap.add_argument("--s5a", default=str(O / "s5a_answers"))
    ap.add_argument("--out", default=str(O / "s15a_visual_audit"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); (out / "cases").mkdir(parents=True, exist_ok=True)
    fa = pd.read_csv(Path(a.s11a).expanduser())
    ids = sorted(fa[fa.cause == "dropped_by_jury"].cache_id)
    s3k = Path(a.s3k).expanduser()
    pp = pd.read_csv(s3k / "per_patient.csv")
    pp = pp[pp.split == "train_oof"].set_index("cache_id")
    feat = pd.read_csv(Path(a.features).expanduser())[["cache_id", "k", "size_vox", "inter_vox", "seg_prob_mean"]]
    rad = pd.read_csv(s3k / "train_radiomics.csv")[["cache_id", "k", "rad_elongation", "rad_sphericity"]]
    tab = feat.merge(rad, on=["cache_id", "k"], how="left")
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    paths = dict(require_cases(pd.read_csv(a.splits), Path(root), "train"))
    cdir = Path(a.cases).expanduser()
    cdir = cdir if any(cdir.glob("*.npz")) else next(cdir.rglob("*.npz")).parent
    print(f"S15a visual audit | {len(ids)} dropped-by-jury patients", flush=True)
    rows, mips = [], []
    for cid in ids:
        img, gt = load_case(paths[cid]); gt = gt > 0
        sub = img[1] - img[0]
        lab = np.load(cdir / f"{cid}.npz")["lab"]
        kept = kept_ids(pp.loc[cid, "B0_rad_subset"])
        t = tab[(tab.cache_id == cid) & (tab.k >= 0)].set_index("k")
        tum_k = [int(k) for k in t.index if t.loc[k, "inter_vox"] > 0]
        K = np.isin(lab, kept) if kept else np.zeros(lab.shape, bool)
        T = np.isin(lab, tum_k) if tum_k else np.zeros(lab.shape, bool)
        big_k = max(kept, key=lambda k: t.loc[k, "size_vox"]) if kept else None
        cK, cT, cG = centroid(lab == big_k) if big_k is not None else np.full(3, np.nan), centroid(T), centroid(gt)
        body = img[1] > 0
        b = np.argwhere(body)[:, lr] if body.any() else np.array([0, lab.shape[lr] - 1])
        mid = (b.min() + b.max()) / 2.0
        r = dict(cache_id=cid, n_kept=len(kept), n_tumour_cands=len(tum_k),
                 kept_ml=float(K.sum()) / 1000, tumour_cand_ml=float(T.sum()) / 1000, expert_ml=float(gt.sum()) / 1000,
                 dist_kept_tumour_mm=float(np.linalg.norm(cK - cT)) if big_k is not None and tum_k else np.nan,
                 kept_other_breast=bool(big_k is not None and bool(tum_k) and np.sign(cK[lr] - mid) != np.sign(cT[lr] - mid)),
                 kept_elongation=float(t.loc[big_k, "rad_elongation"]) if big_k is not None and "rad_elongation" in t else np.nan,
                 kept_sphericity=float(t.loc[big_k, "rad_sphericity"]) if big_k is not None and "rad_sphericity" in t else np.nan,
                 kept_prob=float(t.loc[big_k, "seg_prob_mean"]) if big_k is not None else np.nan,
                 tumour_prob=float(t.loc[tum_k, "seg_prob_mean"].max()) if tum_k else np.nan,
                 kept_enh=float(sub[K].mean()) if K.any() else np.nan, tumour_enh=float(sub[T].mean()) if T.any() else np.nan,
                 collection=cid.split("_")[0].upper())
        r["suggested_category"] = suggest(pd.Series(r)) if big_k is not None else "no kept blob"
        r["category_visual"] = ""
        rows.append(r)
        zT = int(round(cG[AX])) if not np.isnan(cG[AX]) else lab.shape[AX] // 2
        zK = int(round(cK[AX])) if big_k is not None else zT
        fig, axs = plt.subplots(1, 3, figsize=(9, 3.3))
        draw(axs[0], sub[:, :, zT], gt[:, :, zT], T[:, :, zT], K[:, :, zT], f"tumour slice z={zT}")
        draw(axs[1], sub[:, :, zK], gt[:, :, zK], T[:, :, zK], K[:, :, zK], f"kept blob slice z={zK}")
        mip = sub.max(axis=AX)
        draw(axs[2], mip, gt.any(AX), T.any(AX), K.any(AX), "MIP (axial)")
        fig.suptitle(f"{cid} | kept {r['kept_ml']:.1f} ml, tumour cand {r['tumour_cand_ml']:.1f} ml, dist "
                     f"{r['dist_kept_tumour_mm']:.0f} mm | hint: {r['suggested_category']}", fontsize=8)
        fig.tight_layout(); fig.savefig(out / "cases" / f"{cid}.png", dpi=110); plt.close(fig)
        mips.append((cid, mip, gt.any(AX), T.any(AX), K.any(AX), r["suggested_category"]))
        print(f"  {cid}: {r['suggested_category']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "audit.csv", index=False)
    n = len(mips); cols = 6; rws = max(1, math.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(cols * 2.2, rws * 2.4))
    for ax in np.atleast_1d(axs).ravel():
        ax.axis("off")
    for ax, (cid, mip, g, tt, kk, cat) in zip(np.atleast_1d(axs).ravel(), mips):
        draw(ax, mip, g, tt, kk, f"{cid}\n{cat}")
    fig.suptitle("Dropped by jury: green expert, yellow dropped tumour candidate, red kept blob (axial MIP)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "contact_sheet.png", dpi=120); plt.close(fig)
    pd.set_option("display.width", 200)
    print("\nsuggested categories (hints, to be checked visually):")
    print(df.suggested_category.value_counts().to_string())
    print("\nby collection:")
    print(pd.crosstab(df.collection, df.suggested_category).to_string())
    cols_ = ["kept_ml", "tumour_cand_ml", "dist_kept_tumour_mm", "kept_elongation", "kept_prob", "tumour_prob",
             "kept_enh", "tumour_enh"]
    print("\nmedians:\n" + df[cols_].median().round(3).to_string())
    print(f"-> {out}  (open contact_sheet.png first, then cases/*.png)")


if __name__ == "__main__":
    main()
