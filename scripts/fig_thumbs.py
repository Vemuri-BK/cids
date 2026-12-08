"""Figure thumbnails for the architecture figures (Fig. 1 Version 1 cascade, Fig. 2 masks -> answers). CPU only.

Picks three TRAINING patients (out-of-fold results; never val or test) from existing result files and renders small
PNG panels into --out. Nothing is trained or scored. Images stay in outputs/ (git-ignored), never in the repo.
    G  good automatic case: >= 2 candidates, the jury keeps the tumour and drops the rest (auto Dice >= 0.85)
    R  rescue case: automatic mask misses (Dice < 0.1), one click -> nearest SegResNet blob fixes it (Dice >= 0.8)
    C  caliper case: right tumour, automatic diameter just under 50 mm (T2), expert > 50 mm (T3)
Also writes check_axes.png (MIPs along each axis) so the axial view can be confirmed before use.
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

GREEN, RED, YELLOW, CYAN = (0.20, 0.85, 0.35), (0.95, 0.25, 0.25), (1.0, 0.85, 0.1), (0.2, 0.85, 1.0)


def norm(x, lo=1, hi=99.5):
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0, 1)


def view(vol, axis, k=None):
    """2D view: slice k along `axis`, or the MIP if k is None; rotated so rows go top-down."""
    v = vol.max(axis) if k is None else np.take(vol, k, axis)
    return np.rot90(v)


def crop_box(mask2d, pad, shape):
    ys, xs = np.nonzero(mask2d)
    if not len(ys):
        return 0, shape[0], 0, shape[1]
    cy, cx = int(ys.mean()), int(xs.mean())
    return max(cy - pad, 0), min(cy + pad, shape[0]), max(cx - pad, 0), min(cx + pad, shape[1])


def save(path, gray, overlays=(), box=None, points=(), lines=(), size=2.2, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if box:
        y0, y1, x0, x1 = box
        gray = gray[y0:y1, x0:x1]
        overlays = [(m[y0:y1, x0:x1], c, s) for m, c, s in overlays]
        points = [((y - y0, x - x0), c) for (y, x), c in points]
        lines = [((p[0] - y0, p[1] - x0), (q[0] - y0, q[1] - x0), c, t) for p, q, c, t in lines]
    fig = plt.figure(figsize=(size, size * gray.shape[0] / gray.shape[1]), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    for m, c, style in overlays:
        if style == "heat":
            hm = np.ma.masked_where(m < 0.1, m)
            ax.imshow(hm, cmap="jet", alpha=0.55, vmin=0, vmax=1)
        elif m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=[c], linewidths=1.4,
                       linestyles="--" if style == "dash" else "-")
    for (y, x), c in points:
        ax.plot([x], [y], marker="+", ms=11, mew=2.2, color=c)
    for p, q, c, txt in lines:
        if tuple(p) != tuple(q):
            ax.plot([p[1], q[1]], [p[0], q[0]], color=c, lw=1.6)
            ax.plot([p[1], q[1]], [p[0], q[0]], "o", color=c, ms=3)
        if txt:
            ax.text(3, gray.shape[0] - 3, txt, color=c, fontsize=8, fontweight="bold", va="bottom",
                    bbox=dict(facecolor="black", alpha=0.6, pad=1.5, lw=0))
    if title:
        ax.text(3, 3, title, color="white", fontsize=7, va="top", bbox=dict(facecolor="black", alpha=0.55, pad=1, lw=0))
    fig.savefig(path, dpi=200); plt.close(fig)


def feret_points(comp):
    pts = np.argwhere(comp).astype(float)
    try:
        from scipy.spatial import ConvexHull
        pts = pts[ConvexHull(pts).vertices]
    except Exception:
        pass
    d = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(int(d.argmax()), d.shape)
    return pts[i], pts[j], float(np.sqrt(d[i, j])) + 1.0


def pick(m5a, mres, pp):
    """Deterministic choice of the three training cases from existing results."""
    w = {k: g.set_index("cache_id") for k, g in m5a[m5a.split == "train_oof"].groupby("mask")}
    e, au = w["expert"], w["auto"].reindex(w["expert"].index)
    q = pp[pp.split == "train_oof"].set_index("cache_id")
    ncand = q.reindex(e.index).get("n_cand", pd.Series(np.nan, index=e.index))
    g = e[(au.dice >= 0.85) & (au.n_lesions == 1) & (e.diameter_mm.between(18, 40)) & (ncand.fillna(3) >= 3)]
    g = g.assign(d=au.dice.reindex(g.index)).sort_values("d", ascending=False)
    r = mres[(mres.split == "train_oof") & (mres["mask"] == "v1_rescue")].set_index("cache_id")
    r = r[(r.tool2 != "S") & (r.dice >= 0.8)]
    r = r[au.reindex(r.index).dice < 0.1].sort_values("dice", ascending=False)
    c = e[(e.t_stage == "T3") & (au.t_stage == "T2") & (au.diameter_mm.between(42, 50)) & (e.diameter_mm.between(51, 62))
          & (au.dice >= 0.7)]
    c = c.assign(gap=(c.diameter_mm - au.diameter_mm.reindex(c.index)).abs()).sort_values("gap")
    if not len(g) or not len(r) or not len(c):
        raise SystemExit(f"no case found: good {len(g)}, rescue {len(r)}, caliper {len(c)}")
    return list(g.index), list(r.index), list(c.index)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--axial", type=int, default=2, help="array axis that is the axial (slice) direction")
    ap.add_argument("--cases", default="", help="override: G,R,C cache ids")
    a = ap.parse_args(argv)
    from cids.data.cache import load_case
    from cids.provenance import require_cases
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    if a.cases:
        G, R, C = ([x] for x in a.cases.split(","))
    else:
        G, R, C = pick(m5a, mres, pp)
    paths = dict(require_cases(pd.read_csv(a.splits), Path(a.cache_root).expanduser(), "train"))
    cd = Path(a.train_cases).expanduser()
    cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
    q = pp[pp.split == "train_oof"].set_index("cache_id")
    ax = a.axial

    def load(cid):
        img, gt = load_case(paths[cid])
        z = np.load(cd / f"{cid}.npz")
        s = q.loc[cid, "B0_rad_subset"]
        kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
        return img, gt > 0, z["seg"].astype(np.float32) / 255.0, z["lab"], kept

    info = {}
    # ---- G: inputs, SegResNet probability, candidates (kept vs dropped), final mask
    for G in G[:50]:                                                   # first good case with >= 3 candidates
        img, gt, prob, lab, kept = load(G)
        if len(np.unique(lab)) - 1 >= 3 or a.cases:
            break
    auto = np.isin(lab, kept)
    k = int(np.argwhere(gt)[:, ax].mean())
    chans = dict(pre=img[0], post1=img[1], sub=img[2] if img.shape[0] > 2 else img[1] - img[0])
    for n, v in chans.items():
        save(out / f"G_{n}.png", norm(view(v, ax, k)))
    sub = norm(view(img[-1], ax, k))
    save(out / "G_prob.png", sub, [(view(prob, ax, k), None, "heat")])
    mip = norm(view(img[-1], ax))
    ov = [(view(lab == j, ax) , GREEN if j in kept else RED, "solid") for j in np.unique(lab) if j > 0]
    save(out / "G_candidates.png", mip, ov)
    save(out / "G_final.png", sub, [(view(gt, ax, k), YELLOW, "dash"), (view(auto, ax, k), GREEN, "solid")],
         box=crop_box(view(gt, ax, k), 45, sub.shape))
    info["G"] = dict(cache_id=G, n_candidates=int(len(np.unique(lab)) - 1), kept=kept, dice=A.dice(auto, gt))
    # check orientation: MIP of the subtraction along each axis
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(9, 3), dpi=100)
    for i in range(3):
        axs[i].imshow(np.rot90(img[-1].max(i)), cmap="gray"); axs[i].set_title(f"MIP along axis {i}"); axs[i].axis("off")
    fig.savefig(out / "check_axes.png"); plt.close(fig)
    # ---- R: automatic miss -> click -> nearest blob
    R = R[0]
    img, gt, prob, lab, kept = load(R)
    auto = np.isin(lab, kept)
    p = A.deepest_point(gt)
    rescue = A.nearest_blob(lab, p)
    mip = norm(view(img[-1], ax))
    save(out / "R_auto.png", mip, [(view(auto, ax), RED, "solid"), (view(gt, ax), YELLOW, "dash")])
    k = p[ax]
    sub = norm(view(img[-1], ax, k))
    pr = np.rot90(np.zeros(img.shape[1:], bool).max(ax)).shape    # shape of the rotated view
    p2 = [p[i] for i in range(3) if i != ax]                         # (row, col) before rotation
    pt = (pr[0] - 1 - p2[1], p2[0])                                  # np.rot90: (r, c) -> (W-1-c, r)
    box = crop_box(view(gt, ax, k), 45, sub.shape)
    save(out / "R_click.png", sub, [(view(gt, ax, k), YELLOW, "dash")], box=box, points=[(pt, CYAN)])
    save(out / "R_rescue.png", sub, [(view(gt, ax, k), YELLOW, "dash"), (view(rescue, ax, k), GREEN, "solid")], box=box,
         points=[(pt, CYAN)])
    info["R"] = dict(cache_id=R, auto_dice=A.dice(auto, gt), rescue_dice=A.dice(rescue, gt), click=list(p))
    # ---- C: diameter near the 50 mm cut-off (automatic T2, expert T3)
    C = C[0]
    img, gt, prob, lab, kept = load(C)
    auto = np.isin(lab, kept)
    big_a, big_e = A.components(auto)[0], A.components(gt)[0]
    mip = norm(view(img[-1], ax))
    box = crop_box(view(big_e, ax), 55, mip.shape)
    W = mip.shape[0]

    def proj(pnt):
        r, c = [pnt[i] for i in range(3) if i != ax]
        return (W - 1 - c, r)
    for tag, comp, col in (("auto", big_a, RED), ("caliper", big_e, GREEN)):
        p1, p2_, d = feret_points(comp)
        st = A.t_stage(d)
        save(out / f"C_{tag}.png", mip, [(view(comp, ax), col, "solid")], box=box,
             lines=[(proj(p1), proj(p1), col, f"{d:.0f} mm -> {st}")])    # label only: the 3D diameter is not in-plane
        info["C"] = {**info.get("C", {}), "cache_id": C, f"{tag}_diameter_mm": d, f"{tag}_stage": st}
    (out / "cases.json").write_text(json.dumps(info, indent=1, default=float))
    print(json.dumps(info, indent=1, default=float))
    print(f"-> {out}  (check check_axes.png: the axial view should show both breasts side by side)")


if __name__ == "__main__":
    main()
