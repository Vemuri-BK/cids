"""S5a: from masks to answers -- clinical measurements from expert / automatic / one-click-repaired masks, and how
much a review budget buys in ANSWER accuracy (not only Dice). Development data only (train OOF + val). Test refused.

Masks per patient (1 mm cache grid)
    expert     the reference annotation (answer key; never a tool)
    auto       Version 1 automatic mask: union of the candidate blobs kept by the radiomics jury (B0_rad, S3k)
    click      one simulated click at the deepest point of the expert tumour (largest component, distance-transform
               maximum) -> the candidate blob under / nearest to the click (S3u/S3v 'Cn' rule). This is the
               "one-click repair" WITHOUT SAM; the SAM / F_max repair is added in a later step (needs the GPU).

Answers (computed identically from any mask)
    volume_ml        total mask volume
    diameter_mm      longest 3D diameter of the largest component (convex-hull Feret diameter)
    t_stage          AJCC size rule on diameter_mm: T1 <= 20, T2 <= 50, T3 > 50 (T0 if the mask is empty);
                     imaging-based, size-only (no T4: skin / chest-wall invasion is not visible in a mask)
    n_lesions        connected components >= 0.1 ml (same minimum size as the candidate finder)
    multifocal       n_lesions >= 2
    side             sign of the largest component's centroid relative to the body midline on the left-right axis
                     (axis found on train expert masks; scored as agreement with the expert side)

Review policies (budget b = fraction of patients the clinician clicks)
    qc         the b riskiest patients by the QC model (S3n risk_baseline; empty masks first) get the click repair
    random     b patients at random (2,000 draws) -- control: does QC ranking matter?
    all-click  everyone clicked (b = 100%)        expert = upper bound (perfect answers by definition)

Frozen claims (decision_rule.json written before any measurement; train OOF, 1,080 patients)
    C1  at b = 10% QC review, T-stage accuracy > automatic: paired bootstrap CI lower bound > 0
    C2  at b = 10%, QC review > random review in T-stage accuracy (random: mean over draws; CI from patient bootstrap)
    reported: every answer x every budget, train OOF and val; volume CCC; diameter MAE; Dice for context.

Steps
    --step measure   CPU (parallel): per patient answers for expert / auto / click -> measures.csv
    --step analyse   CPU: budget curves, tables, claims -> curves.csv, summary.csv, claims.json

Usage (server, cids env)
    OMP_NUM_THREADS=1 python -u scripts/s5a_answers.py --step measure --out ~/CIDS/outputs/s5a_answers \\
        --cache_root ~/data --workers 8
    python -u scripts/s5a_answers.py --step analyse --out ~/CIDS/outputs/s5a_answers
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

MIN_ML = 0.1                      # lesion = connected component >= 100 voxels (1 mm grid), as the candidate finder
T_CUTS = (20.0, 50.0)             # AJCC size rule (mm)
BUDGETS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]
STRUCT = np.ones((3, 3, 3), bool)
RULE = dict(C1="at b=10% QC review, T-stage accuracy > automatic (paired bootstrap 95% CI lower bound > 0)",
            C2="at b=10%, QC-ranked review > random review in T-stage accuracy (CI lower bound > 0)",
            data="train OOF (1,080) decides; val reported", bootstrap=dict(n=5000, seed=0), random_draws=2000,
            click="deepest point of the expert tumour (largest component); repair = candidate blob under / nearest "
                  "to the click (Cn)", t_stage="T1<=20 mm, T2<=50 mm, T3>50 mm on the largest component; T0 = empty")


# ----------------------------------------------------------------------------------------------
# measurements (pure functions, unit-tested)
# ----------------------------------------------------------------------------------------------
def components(mask, min_vox=int(MIN_ML * 1000)):
    """List of boolean component masks >= min_vox, largest first."""
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=STRUCT)
    if n == 0:
        return []
    size = ndimage.sum(mask, lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(-size) if size[i] >= min_vox]
    return [lab == k for k in keep]


def feret_diameter(comp):
    """Longest distance (mm, 1 mm voxels) between two voxels of a component, via its convex hull."""
    pts = np.argwhere(comp).astype(float)
    if len(pts) < 2:
        return float(len(pts) > 0)
    try:
        from scipy.spatial import ConvexHull
        pts = pts[ConvexHull(pts).vertices] if len(pts) >= 5 else pts
    except Exception:                                    # flat / degenerate component: use all points (capped)
        if len(pts) > 3000:
            pts = pts[np.random.default_rng(0).choice(len(pts), 3000, replace=False)]
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    return float(d.max()) + 1.0                          # +1: voxel extent (centre-to-centre -> edge-to-edge)


def t_stage(diameter_mm, empty=False):
    if empty:
        return "T0"
    return "T1" if diameter_mm <= T_CUTS[0] else ("T2" if diameter_mm <= T_CUTS[1] else "T3")


def answers(mask, body, lr_axis):
    """All answers from one mask. body: foreground of the scan (for the midline)."""
    mask = mask.astype(bool)
    comps = components(mask)
    vol = float(mask.sum()) / 1000.0
    if not comps:
        return dict(volume_ml=vol, diameter_mm=0.0, t_stage="T0", n_lesions=0, multifocal=False, side=0)
    big = comps[0]
    diam = feret_diameter(big)
    c = np.argwhere(big)[:, lr_axis].mean()
    b = np.argwhere(body)[:, lr_axis] if body.any() else np.array([0, mask.shape[lr_axis] - 1])
    mid = (b.min() + b.max()) / 2.0
    return dict(volume_ml=vol, diameter_mm=diam, t_stage=t_stage(diam), n_lesions=len(comps),
                multifocal=len(comps) >= 2, side=int(np.sign(c - mid)) or 1)


def deepest_point(gt):
    """Click: maximum of the distance transform inside the largest expert component."""
    from scipy import ndimage
    comps = components(gt, min_vox=1)
    if not comps:
        return None
    dt = ndimage.distance_transform_edt(comps[0])
    return tuple(int(v) for v in np.unravel_index(int(dt.argmax()), dt.shape))


def nearest_blob(lab, p):
    """S3u rule: the candidate under the click, else the candidate nearest to it."""
    k = int(lab[tuple(p)])
    if k > 0:
        return lab == k
    idx = np.argwhere(lab > 0)
    if not len(idx):
        return np.zeros(lab.shape, bool)
    j = int(np.argmin(((idx - np.asarray(p)) ** 2).sum(1)))
    return lab == lab[tuple(idx[j])]


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


# ----------------------------------------------------------------------------------------------
# step: measure
# ----------------------------------------------------------------------------------------------
def _one(job):
    cid, split, img_path, lab_path, kept, lr_axis = job
    from cids.data.cache import load_case
    img, gt = load_case(img_path)
    gt = gt.astype(bool)
    body = img[1] > 0
    lab = np.load(lab_path)["lab"]
    auto = np.isin(lab, kept) if kept else np.zeros(lab.shape, bool)
    p = deepest_point(gt)
    click = nearest_blob(lab, p) if p is not None else auto
    rows = []
    for name, m in (("expert", gt), ("auto", auto), ("click", click)):
        r = answers(m, body, lr_axis)
        rows.append(dict(split=split, cache_id=cid, mask=name, dice=dice(m, gt), **r))
    return rows


def lr_axis_from_train(jobs, n=150):
    """Left-right axis = the axis on which expert tumour centroids lie farthest from the body midline
    (tumours sit inside one breast). Uses train expert masks only; reported."""
    from cids.data.cache import load_case
    off = {0: [], 1: [], 2: []}
    for cid, split, img_path, *_ in [j for j in jobs if j[1] == "train_oof"][:n]:
        img, gt = load_case(img_path)
        gt = gt.astype(bool); body = img[1] > 0
        if not gt.any() or not body.any():
            continue
        for ax in range(3):
            b = np.argwhere(body)[:, ax]
            half = (b.max() - b.min()) / 2.0 or 1.0
            off[ax].append(abs(np.argwhere(gt)[:, ax].mean() - (b.min() + b.max()) / 2.0) / half)
    med = {ax: float(np.median(v)) if v else 0.0 for ax, v in off.items()}
    return max(med, key=med.get), med


def step_measure(a, out):
    from concurrent.futures import ProcessPoolExecutor
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    sp = pd.read_csv(a.splits)
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    jobs = []
    for split, cache_split, cdir in (("train_oof", "train", a.train_cases), ("val", "val", a.val_cases)):
        cd = Path(cdir).expanduser()
        cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
        q = pp[pp.split == split].set_index("cache_id")
        for cid, path in require_cases(sp, root, cache_split):
            s = q.loc[cid, "B0_rad_subset"] if cid in q.index else ""
            kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
            jobs.append((cid, split, path, cd / f"{cid}.npz", kept, 0))
    if a.limit:
        jobs = [j for s in ("train_oof", "val") for j in [j for j in jobs if j[1] == s][:a.limit]]
    ax, med = lr_axis_from_train(jobs)
    print(f"S5a measure | {len(jobs)} patients | left-right axis = {ax} (median |offset| by axis: "
          f"{ {k: round(v, 3) for k, v in med.items()} })", flush=True)
    jobs = [j[:5] + (ax,) for j in jobs]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_one, jobs, chunksize=4)):
            rows += r
            if (i + 1) % 100 == 0:
                print(f"measured {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "measures.csv", index=False)
    (out / "geometry.json").write_text(json.dumps(dict(lr_axis=ax, median_offset_by_axis=med), indent=1))
    # parity: automatic Dice must reproduce S3k's B0_rad Dice (counts-based) closely
    au = df[df["mask"] == "auto"].set_index(["split", "cache_id"]).dice
    ref = pp.set_index(["split", "cache_id"]).B0_rad_dice.reindex(au.index)
    diff = (au - ref).abs()
    print(f"parity auto Dice vs S3k B0_rad: max |diff| {diff.max():.2e}, mean {diff.mean():.2e} over {len(diff)}")
    print(f"-> {out / 'measures.csv'}")


# ----------------------------------------------------------------------------------------------
# step: analyse
# ----------------------------------------------------------------------------------------------
def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my, vx, vy = x.mean(), y.mean(), x.var(), y.var()
    return float(2 * np.mean((x - mx) * (y - my)) / (vx + vy + (mx - my) ** 2)) if len(x) else np.nan


def correct_table(m):
    """Per patient: correctness of each answer for auto and click masks vs expert. m = measures of one split."""
    w = {k: g.set_index("cache_id") for k, g in m.groupby("mask")}
    e = w["expert"]
    out = {}
    for k in ("auto", "click"):
        x = w[k].reindex(e.index)
        out[k] = pd.DataFrame(dict(
            t_ok=(x.t_stage == e.t_stage), side_ok=(x.side == e.side), multi_ok=(x.multifocal == e.multifocal),
            nles_ok=(x.n_lesions == e.n_lesions), vol=x.volume_ml, diam=x.diameter_mm, dice=x.dice), index=e.index)
    return out, e


def policy(ct, e, reviewed):
    """Answers when the patients in `reviewed` (bool Series) get the click repair, others automatic."""
    a, c = ct["auto"], ct["click"]
    r = reviewed.reindex(a.index).fillna(False).to_numpy()[:, None]
    p = pd.DataFrame(np.where(r, c.to_numpy(), a.to_numpy()), index=a.index, columns=a.columns)
    for col in ("t_ok", "side_ok", "multi_ok", "nles_ok"):
        p[col] = p[col].astype(bool)
    return p


def summarise(p, e):
    return dict(t_stage_acc=p.t_ok.mean(), side_acc=p.side_ok.mean(), multifocal_acc=p.multi_ok.mean(),
                n_lesions_acc=p.nles_ok.mean(), volume_ccc=ccc(p.vol, e.volume_ml),
                diameter_mae_mm=float(np.mean(np.abs(p.diam.astype(float) - e.diameter_mm))),
                mean_dice=float(p.dice.astype(float).mean()))


def qc_order(qc_csv, ids):
    r = pd.read_csv(Path(qc_csv).expanduser()).set_index("cache_id")
    rk = r.risk_baseline.reindex(ids).astype(float)
    rk[r.is_empty.reindex(ids) == 1] = np.inf
    return rk.sort_values(ascending=False, kind="mergesort").index


def analyse(m, qc_csv, split, B):
    ct, e = correct_table(m)
    ids = e.index
    order = qc_order(qc_csv, ids)
    rng = np.random.default_rng(B["seed"])
    curves, rand_acc = [], {}
    for b in BUDGETS:
        n = int(np.ceil(b * len(ids)))
        rev = pd.Series(False, index=ids); rev[order[:n]] = True
        p = policy(ct, e, rev)
        curves.append(dict(split=split, policy="qc", budget=b, n_reviewed=n, **summarise(p, e)))
        accs = []
        for _ in range(RULE["random_draws"] if 0 < b < 1 else 1):
            rr = pd.Series(False, index=ids); rr[rng.choice(ids, n, replace=False)] = True
            accs.append(policy(ct, e, rr).t_ok.mean())
        rand_acc[b] = float(np.mean(accs))
        curves.append(dict(split=split, policy="random", budget=b, n_reviewed=n, t_stage_acc=rand_acc[b]))
    exp = dict(split=split, policy="expert", budget=np.nan, n_reviewed=len(ids), t_stage_acc=1.0, side_acc=1.0,
               multifocal_acc=1.0, n_lesions_acc=1.0, volume_ccc=1.0, diameter_mae_mm=0.0, mean_dice=1.0)
    curves.append(exp)
    # claims at 10%
    n10 = int(np.ceil(0.10 * len(ids)))
    rev = pd.Series(False, index=ids); rev[order[:n10]] = True
    q10 = policy(ct, e, rev).t_ok.astype(float).to_numpy()
    a0 = ct["auto"].t_ok.astype(float).to_numpy()
    idx = rng.integers(0, len(ids), (B["n"], len(ids)))
    d1 = (q10 - a0)[idx].mean(1)
    # QC vs random: per bootstrap resample, QC accuracy minus the random-review expectation on that resample
    gain = (ct["click"].t_ok.astype(float) - ct["auto"].t_ok.astype(float)).to_numpy()
    exp_rand = a0 + (n10 / len(ids)) * gain                  # expected accuracy per patient under random review
    d2 = (q10 - exp_rand)[idx].mean(1)
    claims = dict(split=split,
                  C1=dict(diff=float((q10 - a0).mean()), ci95=[float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))]),
                  C2=dict(diff=float((q10 - exp_rand).mean()), ci95=[float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]))
    claims["C1"]["holds"] = claims["C1"]["ci95"][0] > 0
    claims["C2"]["holds"] = claims["C2"]["ci95"][0] > 0
    # error audit: why T-stage is wrong automatically
    aud = pd.crosstab(e.t_stage, m[m["mask"] == "auto"].set_index("cache_id").t_stage.reindex(e.index),
                      rownames=["expert"], colnames=["auto"])
    return curves, claims, aud


def step_analyse(a, out):
    m = pd.read_csv(out / "measures.csv")
    B = RULE["bootstrap"]
    allc, allcl = [], {}
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        ms = m[m.split == split]
        if not len(ms):
            continue
        c, cl, aud = analyse(ms, qc, split, B)
        allc += c; allcl[split] = cl
        aud.to_csv(out / f"tstage_confusion_{split}.csv")
        print(f"\n{split}: T-stage (expert rows x automatic columns)\n{aud}")
    cur = pd.DataFrame(allc)
    cur.to_csv(out / "curves.csv", index=False)
    (out / "claims.json").write_text(json.dumps(allcl, indent=1, default=bool))
    pd.set_option("display.width", 220)
    cols = ["split", "policy", "budget", "n_reviewed", "t_stage_acc", "side_acc", "multifocal_acc", "volume_ccc",
            "diameter_mae_mm", "mean_dice"]
    print("\n" + cur[cols].round(3).to_string(index=False))
    print("\nclaims:", json.dumps(allcl, indent=1, default=bool))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["measure", "analyse"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke run: first N patients per split")
    a = ap.parse_args(argv)
    for p in (a.train_cases, a.val_cases, a.s3k):
        if "test" in Path(p).name.lower():
            raise SystemExit("refusing to read test data")
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(measure=step_measure, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()
