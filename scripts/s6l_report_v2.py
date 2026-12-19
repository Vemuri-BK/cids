"""S6l (E6a v2): the synoptic report, version 2 - a clinical report a reader can check, and a SEPARATE research audit.

Built on S6d (report_graded.csv = automatic + expert fields, QC tier, flags, per-field correctness). Every number is
deterministic (no language model). Development data only (train OOF + val); the test split is never read.

Changes from v1
    two outputs        reports_clinical/<cid>.txt holds nothing derived from the expert mask (no reference values,
                       no Dice, no correctness); audit.jsonl holds everything for the study (expert values, Dice, ok_*)
    empty mask         'TARGET NOT SEGMENTED - review required': no size or size-based category is printed, tier REVIEW
    wording            'segmented components' (not lesions / focality); 'size-based category' (T1 / T2 / T3 by diameter
                       only, convention stated); QC = risk score + rank + tier, explicitly not a probability of error
    inspectable        axial diameter with its slice and both endpoint voxels; total extent across components when >= 2
    new sections       review status, change history, provenance, measurement conventions, not assessed
    figures            examples only: three axial slices with the automatic outline and the axial-diameter line
Steps (vlm env)
    python -u scripts/s6l_report_v2.py --step extras --cache_root ~/data --workers 16
    python -u scripts/s6l_report_v2.py --step render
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

SIDE = {1: "right", -1: "left", 0: "not determined"}      # cache is RAS+ (as S6d)
AXIAL = 2
CONVENTIONS = [
    "Grid: resampled to 1 mm isotropic voxels (RAS orientation), so voxel distances are millimetres",
    "Components: connected parts (26-neighbourhood) of the automatic mask of at least 0.1 ml",
    "Index component: the largest component",
    "3D diameter: longest distance between two voxels of the index component, +1 mm (edge to edge)",
    "Axial diameter: longest in-plane distance on the axial slice where it is largest, +1 mm",
    "Size-based category: T1 <= 20 mm, T2 <= 50 mm, T3 > 50 mm (diameter only; not a clinical stage)",
    "Volume: voxel count x 1 mm^3",
]


def endpoints_2d(pix):
    """Two pixels (row, col) at the longest distance in a 2D region, and that distance + 1 (as S6b feret_2d)."""
    pts = np.argwhere(pix)
    if len(pts) == 0:
        return None, None, 0.0
    if len(pts) == 1:
        return pts[0], pts[0], 1.0
    cand = pts.astype(float)
    if len(pts) >= 4:
        try:
            from scipy.spatial import ConvexHull
            cand = cand[ConvexHull(cand).vertices]
        except Exception:
            pass
    d = np.sqrt(((cand[:, None, :] - cand[None, :, :]) ** 2).sum(-1))
    i, j = np.unravel_index(int(np.argmax(d)), d.shape)
    return cand[i].astype(int), cand[j].astype(int), float(d[i, j]) + 1.0


def _extras(job):
    import s5a_answers as A
    from cids.data.cache import load_case
    cid, split, cache_path, lab_path, kept, axial_slice, fig_path = job
    img, _ = load_case(cache_path)
    lab = np.load(lab_path)["lab"]
    auto = np.isin(lab, kept) if kept else np.zeros(lab.shape, bool)
    comps = A.components(auto)
    r = dict(split=split, cache_id=cid, n_comp=len(comps))
    if comps:
        big = comps[0]
        s = int(axial_slice)
        p, q, d = endpoints_2d(np.take(big, s, axis=AXIAL))
        r.update(axial_slice=s, ax_p0=f"{p[0]},{p[1]},{s}" if p is not None else "",
                 ax_p1=f"{q[0]},{q[1]},{s}" if q is not None else "", axial_check_mm=d)
        allm = np.any(comps, axis=0) if len(comps) >= 2 else None
        r["total_extent_mm"] = A.feret_diameter(allm) if allm is not None else np.nan
    if fig_path:
        figure(img[1], auto, comps, r, Path(fig_path))
    return r


def figure(post, auto, comps, r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if comps:
        s = r["axial_slice"]
        idx = np.argwhere(comps[0])
        lo = np.maximum(idx.min(0) - 40, 0); hi = np.minimum(idx.max(0) + 41, auto.shape)
    else:
        s = post.shape[AXIAL] // 2
        lo, hi = np.zeros(3, int), np.array(auto.shape)
    slices = [max(s - 6, 0), s, min(s + 6, post.shape[AXIAL] - 1)]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, z in zip(axs, slices):
        im = post[lo[0]:hi[0], lo[1]:hi[1], z]
        ax.imshow(im.T, cmap="gray", origin="lower", vmin=0, vmax=1)
        m = auto[lo[0]:hi[0], lo[1]:hi[1], z]
        if m.any():
            ax.contour(m.T.astype(float), levels=[0.5], colors="#00e5ff", linewidths=1.2, origin="lower")
        if comps and z == s and r.get("ax_p0"):
            p = [int(v) for v in r["ax_p0"].split(",")[:2]]; q = [int(v) for v in r["ax_p1"].split(",")[:2]]
            ax.plot([p[0] - lo[0], q[0] - lo[0]], [p[1] - lo[1], q[1] - lo[1]], color="#ffd400", lw=1.5)
        ax.set_title(f"axial slice {z}" + ("  (axial diameter)" if comps and z == s else ""), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{r['cache_id']}: automatic outline (cyan), axial diameter (yellow)"
                 if comps else f"{r['cache_id']}: target not segmented", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def clinical_text(r, n_split, provenance):
    """Reader-facing report: nothing derived from the expert mask."""
    empty = (r.auto_volume_ml <= 0) or int(r.n_comp) == 0
    split = "train (out-of-fold)" if r.split == "train_oof" else "validation"
    tier = "REVIEW REQUIRED (no target segmented)" if empty else (
        f"{r.qc_tier} RISK" + ("  -> one-click review recommended" if r.qc_tier == "HIGH" else ""))
    L = ["BREAST DCE-MRI TARGET SEGMENTATION AND MEASUREMENT REPORT",
         "(automatic; research use only, not for diagnosis)",
         f"Case: {r.cache_id}    Set: {split}", "",
         "QUALITY CONTROL",
         f"  Risk score {r.qc_risk:.3f} (rank {int(r.qc_rank)} of {n_split}; higher = more likely to need review)",
         f"  Tier: {tier}",
         "  Note: the risk score ranks cases for review; it is not a probability of error.", ""]
    if empty:
        L += ["TARGET", "  TARGET NOT SEGMENTED - review required.",
              "  No size, volume or size-based category is reported. This does NOT indicate absence of disease.", ""]
    else:
        L += ["TARGET",
              f"  Side: {SIDE.get(int(r.auto_side), 'not determined')}",
              f"  Segmented components (>= 0.1 ml): {int(r.n_comp)}", "",
              "INDEX COMPONENT (largest)",
              f"  3D diameter:     {r.auto_diameter_mm:6.1f} mm",
              f"  Axial diameter:  {r.auto_axial_mm:6.1f} mm   on axial slice {int(r.axial_slice)}",
              f"                     endpoints (voxel x,y,z): ({r.ax_p0}) - ({r.ax_p1})",
              f"  Volume:          {r.auto_index_ml:6.1f} ml (index)   {r.auto_volume_ml:.1f} ml (all components)"]
        if int(r.n_comp) >= 2 and np.isfinite(r.total_extent_mm):
            L.append(f"  Total extent across all components: {r.total_extent_mm:.1f} mm")
        L += ["",
              "SIZE-BASED CATEGORY (diameter only; not a clinical stage)",
              f"  By 3D diameter: {r.auto_t_stage}    By axial diameter: {r.auto_t_stage_axial}    "
              + ("conventions DISAGREE - state which convention is used" if r.conventions_disagree else
                 "conventions agree"),
              f"  Diameter near a category cut-off (within 25%): "
              + ("YES - manual measurement advised" if r.near_cutoff else "no"), ""]
    L += ["REVIEW STATUS", "  Automatic - no clinician edit.", "",
          "CHANGE HISTORY", "  None (no correction applied).", "",
          "PROVENANCE"] + [f"  {p}" for p in provenance] + ["",
          "MEASUREMENT CONVENTIONS"] + [f"  - {c}" for c in CONVENTIONS] + ["",
          "NOT ASSESSED BY THE SYSTEM",
          "  Chest-wall / skin invasion (T4), axillary lymph nodes, enhancement pattern, lesions outside the",
          "  annotated target. To be assessed by a radiologist."]
    return "\n".join(L) + "\n"


def provenance_for(split, a):
    seg = ("SegResNet out-of-fold model (3 folds; this case was held out of its fold's training)" if split == "train_oof"
           else f"SegResNet ({Path(a.val_ckpt).name})")
    return [f"Segmenter: {seg}",
            "Candidate selection: radiomics jury (24 clues, gradient-boosted trees; S3k recipe)",
            "Quality control: QC risk model (S3n)",
            "Preprocessing: pre- and first post-contrast images, each scaled to its 1st-99th percentile; "
            "the segmenter also sees their difference (post - pre)",
            "Report generator: deterministic rules (s6l_report_v2.py); no language model"]


def pick_examples(df, extra):
    ex = [c for c in extra.split(",") if c]
    for split in sorted(df.split.unique()):
        d = df[df.split == split].sort_values("qc_rank")
        ex.append(d.cache_id.iloc[0])                                      # highest QC risk
        for sel in (d.auto_volume_ml <= 0, d.near_cutoff.astype(bool), d.n_comp >= 2,
                    d.conventions_disagree.astype(bool)):
            if sel.any():
                ex.append(d[sel].cache_id.iloc[0])
        low = d[(d.qc_tier == "LOW") & (d.auto_volume_ml > 0)]
        if len(low):
            ex.append(low.cache_id.iloc[len(low) // 2])                    # a median-risk LOW case
    return list(dict.fromkeys(ex))


def step_extras(a, out):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    g = pd.read_csv(Path(a.s6d).expanduser() / "report_graded.csv")
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv").set_index(["split", "cache_id"])
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    paths = {}
    for s in ("train", "val"):
        paths.update(dict(require_cases(sp, Path(root), s)))
    cdirs = {"train_oof": Path(a.train_cases).expanduser(), "val": Path(a.val_cases).expanduser()}
    ex = set(pick_examples(g.assign(n_comp=g.auto_n_lesions), a.examples))
    (out / "figures").mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in g.itertuples(index=False):
        s = pp.loc[(r.split, r.cache_id), "B0_rad_subset"]
        kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
        lab = cdirs[r.split] / f"{r.cache_id}.npz"
        if not lab.exists():
            raise SystemExit(f"{lab} missing (use --train_cases / --val_cases)")
        fig = str(out / "figures" / f"{r.cache_id}.png") if r.cache_id in ex else ""
        jobs.append((r.cache_id, r.split, str(paths[r.cache_id]), str(lab), kept, r.auto_axial_slice, fig))
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex_:
        for i, r in enumerate(ex_.map(_extras, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    e = pd.DataFrame(rows)
    m = g.merge(e, on=["split", "cache_id"], validate="one_to_one")
    chk = (m.axial_check_mm - m.auto_axial_mm).abs().max()
    print(f"axial diameter recomputed from the endpoints vs S6d: max |difference| {chk:.3f} mm")
    if chk > 0.01:
        raise SystemExit("endpoints do not reproduce the S6d axial diameter: stop")
    e.to_csv(out / "extras.csv", index=False)
    print(f"-> {out / 'extras.csv'} | figures for {len(ex)} examples")


def step_render(a, out):
    g = pd.read_csv(Path(a.s6d).expanduser() / "report_graded.csv")
    e = pd.read_csv(out / "extras.csv")
    df = g.merge(e, on=["split", "cache_id"], validate="one_to_one")
    n_split = df.split.value_counts().to_dict()
    cdir = out / "reports_clinical"; cdir.mkdir(exist_ok=True)
    for r in df.itertuples(index=False):
        (cdir / f"{r.cache_id}.txt").write_text(clinical_text(r, n_split[r.split], provenance_for(r.split, a)))
    forbidden = ("expert", "dice", "ok_")
    leak = [p.name for p in cdir.glob("*.txt") if any(w in p.read_text().lower() for w in ("expert", "dice"))]
    if leak:
        raise SystemExit(f"clinical reports mention expert / Dice: {leak[:3]}")
    with open(out / "audit.jsonl", "w") as f:                     # research audit: everything, kept separate
        for r in df.itertuples(index=False):
            f.write(json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in r._asdict().items()}) + "\n")
    ex = pick_examples(df, a.examples)
    empty = df[(df.auto_volume_ml <= 0) | (df.n_comp == 0)]
    print(f"clinical reports: {len(df)} -> {cdir} | audit -> {out / 'audit.jsonl'} | examples: {', '.join(ex)}")
    print(f"empty masks reported as 'target not segmented': {len(empty)} ({', '.join(empty.cache_id[:5])})")
    print(f"clinical reports contain no {forbidden[:2]} terms: checked")
    if ex:
        print("\n" + (cdir / f"{ex[0]}.txt").read_text())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["extras", "render"], required=True)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s6d", default=str(ROOT / "outputs" / "s6d_synoptic_report"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases" / "cases"))
    ap.add_argument("--val_ckpt", default=str(ROOT / "checkpoints" / "segresnet_img_e100_best.pt"))
    ap.add_argument("--examples", default="duke_123")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6l_report_v2"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(extras=step_extras, render=step_render)[a.step](a, out)


if __name__ == "__main__":
    main()
