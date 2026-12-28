"""S23A: build the offline reader-study package (pre-set case rule, de-identified images, no answers inside).

CASE RULE (fixed before any reader answer; development data = SegResNet training out-of-fold, Tree Jury + Self-Check
10% queue and the simulated choices of S15E):
    wrong_blob      9   flagged, the best option is a rejected blob (S15E pick B or C)
    finder_missed   5   flagged, no option fits (pick 'none'); first those where every option has Dice < 0.1
    false_alarm     6   flagged, the AI's own outline A is right (pick A)
    unflagged       5   not flagged by the Self-Check (any outcome)
    practice        1   one more false_alarm patient, shown first, not analysed
Within each group the patients are drawn at random (seed 2027) after removing the --exclude patients (cases shown in
the slides). The 25 study cases are shown in one fixed random order (seed 2027). The reader never sees the group,
the patient ID or any expert outline: cases are renamed case01..case25; the key stays on the server (key.csv).
What the reader sees per case: axial post-contrast (post1) slices with the pre-contrast slice beside it, every --step mm, and up to three
outlines from the system's own candidates: A = Tree Jury mask (kept blobs), B / C = best / second-best rejected blob.
Clicks come back as voxel indices in the 1 mm cache space (x, y, z), so they can be fed to the 5 mm click rule.
Outputs (<out>): key.csv (server only), selection.json, Breast_MRI_reading_study/ (index.html, How_to_take_part.pdf,
    data/, img/), reader_package.zip (that folder, ready to send; slides can be added with --extra)
Usage (server, cids env):
    python -u scripts/s23a_reader_export.py --exclude duke_001,ispy2_100 [--step 2]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
GROUPS = (("wrong_blob", 9), ("finder_missed", 5), ("false_alarm", 6), ("unflagged", 5))
SEED = 2027
OPT = ("A", "B", "C")
PKG = "Breast_MRI_reading_study"                  # folder name the reader sees after unzipping


# ------------------------------------------------------------------------------------------ pure functions
def kept_ids(s):
    if s is None or (isinstance(s, float) and math.isnan(s)) or str(s).strip() in ("", "nan"):
        return []
    return [int(float(x)) for x in str(s).split("+")]


def as_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1")
    return bool(v) if v == v else False                    # NaN -> False


def dice_from(rows, G):
    s = float(rows.size_vox.astype(float).sum()) + float(G)
    return 0.0 if s == 0 else 2.0 * float(rows.inter_vox.astype(float).sum()) / s


def group_of(row):
    if not row.queued:
        return "unflagged"
    if row.pick in ("B", "C"):
        return "wrong_blob"
    if row.pick == "A":
        return "false_alarm"
    return "finder_missed"


def select(per, exclude=(), seed=SEED, groups=GROUPS):
    """per: S15E per_patient (index cache_id; queued, pick, opt_A/B/C). Returns the chosen table with group, role, order."""
    p = per.copy()
    p["queued"] = p.queued.astype(str).str.lower().isin(["true", "1"])
    p = p[~p.index.isin(set(exclude))]
    p["group"] = [group_of(r) for r in p.itertuples()]
    p["max_opt"] = p[[f"opt_{k}" for k in OPT]].max(axis=1)
    rng = np.random.default_rng(seed)
    out = []
    for g, n in groups:
        pool = p[p.group == g].sort_index()
        if g == "finder_missed":                       # truly missed first (every option Dice < 0.1)
            a, b = pool[pool.max_opt < 0.1], pool[pool.max_opt >= 0.1]
            ia = list(rng.permutation(a.index)); ib = list(rng.permutation(b.index))
            ids = (ia + ib)[:n]
        else:
            ids = list(rng.permutation(pool.index))[:n]
        if len(ids) < n:
            raise SystemExit(f"group {g}: only {len(ids)} patients, need {n}")
        out += [dict(cache_id=c, group=g, role="study") for c in ids]
    used = {r["cache_id"] for r in out}
    prac = [c for c in rng.permutation(p[p.group == "false_alarm"].sort_index().index) if c not in used]
    if not prac:
        raise SystemExit("no patient left for the practice case")
    sel = pd.DataFrame(out)
    sel = sel.iloc[rng.permutation(len(sel))].reset_index(drop=True)
    sel["label"] = [f"case{i + 1:02d}" for i in range(len(sel))]
    prac_row = pd.DataFrame([dict(cache_id=prac[0], group="false_alarm", role="practice", label="practice")])
    sel = pd.concat([prac_row, sel], ignore_index=True)
    return sel.merge(p[["queued", "pick", "opt_A", "opt_B", "opt_C", "before", "click_after"]],
                     left_on="cache_id", right_index=True, how="left")


def option_masks(lab, kept, rejected_sorted):
    """A = union of kept labels; B, C = the two best rejected labels (already sorted by jury score)."""
    m = {"A": np.isin(lab, kept) if kept else np.zeros(lab.shape, bool)}
    for name, k in zip(("B", "C"), rejected_sorted[:2]):
        m[name] = lab == k
    return {k: v for k, v in m.items() if v.any()}


def crop_box(body, margin=8):
    """In-plane (axes 0, 1) and axial (axis 2) extent of the body, with a margin."""
    idx = np.argwhere(body)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, body.shape)
    return lo, hi


def to_display(plane):
    """Plane = vol[x0:x1, y0:y1, z] -> image rows top-to-bottom (same view as the S15A pictures: y up)."""
    return plane.T[::-1, :]


def display_to_voxel(col, row, z, x0, y1):
    return int(x0 + col), int(y1 - 1 - row), int(z)


def rle(mask2d):
    """Row-major runs [start, length, start, length, ...] of a 2D bool image."""
    f = np.concatenate([[0], mask2d.ravel().astype(np.int8), [0]])
    d = np.flatnonzero(np.diff(f))
    starts, ends = d[0::2], d[1::2]
    return np.column_stack([starts, ends - starts]).ravel().tolist()


def unrle(runs, shape):
    f = np.zeros(int(np.prod(shape)), bool)
    for s, n in zip(runs[0::2], runs[1::2]):
        f[s:s + n] = True
    return f.reshape(shape)


def window_u8(vol, body, floor0=False):
    """Body percentiles 1 - 99.5 -> 0-255. floor0 (subtraction): values below 0 (washout / no enhancement) are black."""
    v = vol[body] if body.any() else vol.ravel()
    if floor0:
        v = v[v > 0] if (v > 0).any() else v
        lo, hi = 0.0, float(np.percentile(v, 99.5))
        return (np.clip(vol / max(hi, 1e-6), 0, 1) * 255).astype(np.uint8)
    lo, hi = np.percentile(v, [1, 99.5])
    return (np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------ export one case
def export_case(label, img, lab, kept, rejected, out_pkg, step=2, quality=85):
    from PIL import Image
    body = img[1] > 0
    lo, hi = crop_box(body)
    x0, y0, z0 = lo; x1, y1, z1 = hi
    masks = option_masks(lab, kept, rejected)
    zs = list(range(int(z0), int(z1), step))
    for m in masks.values():                              # make sure every option shows on >= 1 slice
        zz = np.flatnonzero(m.any((0, 1)))
        if len(zz) and not any(z in zs for z in zz):
            zs.append(int(zz[len(zz) // 2]))
    zs = sorted(set(zs))
    series = {"post": window_u8(img[1], body), "pre": window_u8(img[0], body)}
    # shown side by side, each with its own window. No subtraction: the cache scales pre and post separately, so
    # post - pre is not a true subtraction (enhancement cancels in some scans)
    d = out_pkg / "img" / label
    d.mkdir(parents=True, exist_ok=True)
    for i, z in enumerate(zs):
        for s, v in series.items():
            Image.fromarray(np.ascontiguousarray(to_display(v[x0:x1, y0:y1, z]))).save(
                d / f"{s}_{i:03d}.jpg", quality=quality)
    outl = {}
    for k, m in masks.items():
        outl[k] = {str(i): rle(to_display(m[x0:x1, y0:y1, z])) for i, z in enumerate(zs)
                   if m[x0:x1, y0:y1, z].any()}
    a = masks.get("A")
    start = 0
    if a is not None:
        areas = [a[:, :, z].sum() for z in zs]
        start = int(np.argmax(areas))
    else:
        start = len(zs) // 2
    w, h = int(x1 - x0), int(y1 - y0)
    case = dict(label=label, n=len(zs), w=w, h=h, z=zs, x0=int(x0), y1=int(y1), start=start,
                options=[k for k in OPT if k in masks], outlines=outl)
    (out_pkg / "data" / f"{label}.js").write_text("window.CASES=window.CASES||{};window.CASES[" + json.dumps(label) +
                                                   "]=" + json.dumps(case, separators=(",", ":")) + ";\n")
    return case


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s15e", default=str(O / "s15e_blob_prompt" / "per_patient.csv"))
    ap.add_argument("--scores", default=str(O / "s3n_qc" / "jury_scores.csv"))
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--cases", default=str(O / "s3g_oof_masks" / "cases"))
    ap.add_argument("--tool", default=str(ROOT / "docs" / "reader_study" / "index.html"))
    ap.add_argument("--sheet", default=str(ROOT / "docs" / "reader_study" / "How_to_take_part.pdf"))
    ap.add_argument("--extra", default="", help="comma-separated extra files for the package (e.g. the slides PDF)")
    ap.add_argument("--exclude", default="", help="comma-separated cache_ids shown in the slides")
    ap.add_argument("--no_exclude", action="store_true", help="confirm that no patient needs excluding")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--out", default=str(O / "s23a_reader_study"))
    a = ap.parse_args(argv)
    exclude = [s.strip() for s in a.exclude.split(",") if s.strip()]
    if not exclude and not a.no_exclude:
        raise SystemExit("give --exclude <ids of the patients shown in the slides> (or --no_exclude)")
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    pkg = out / PKG
    if pkg.exists():
        shutil.rmtree(pkg)
    (pkg / "data").mkdir(parents=True)
    per = pd.read_csv(Path(a.s15e).expanduser(), index_col=0)
    unknown = [c for c in exclude if c not in per.index]
    if unknown:
        raise SystemExit(f"--exclude ids not found among the 1,080 patients: {unknown}")
    sel = select(per, exclude)
    js = pd.read_csv(Path(a.scores).expanduser())
    js = js[js.split == "train_oof"]
    s3k = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    s3k = s3k[s3k.split == "train_oof"].set_index("cache_id")
    tab = pd.read_csv(Path(a.s3k).expanduser() / "train_oof_table.csv")
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    paths = dict(require_cases(pd.read_csv(a.splits), Path(root), "train"))
    cdir = Path(a.cases).expanduser()
    cdir = cdir if any(cdir.glob("*.npz")) else next(cdir.rglob("*.npz")).parent
    print(f"S23A reader package | {len(sel) - 1} study cases + 1 practice | excluded {len(exclude)}", flush=True)
    rows = []
    cand = tab[tab.k >= 0][["cache_id", "k", "inter_vox", "size_vox", "gt_vox"]].merge(
        js[["cache_id", "k", "score", "kept"]], on=["cache_id", "k"], how="left", validate="one_to_one")
    cand["kept"] = cand.kept.map(as_bool)
    cand["score"] = cand.score.fillna(-1.0)
    for r in sel.itertuples():
        img, _ = load_case(paths[r.cache_id])                 # expert mask is NOT used or exported
        lab = np.load(cdir / f"{r.cache_id}.npz")["lab"]
        c_ = cand[cand.cache_id == r.cache_id]
        kept = [int(k) for k in c_[c_.kept].k]
        if sorted(kept) != sorted(kept_ids(s3k.loc[r.cache_id, "B0_rad_subset"])):
            raise SystemExit(f"PARITY FAILED {r.cache_id}: kept blobs differ between S3n and S3k")
        rejd = c_[~c_.kept].sort_values(["score", "k"], ascending=[False, True])
        rej = [int(k) for k in rejd.k]
        G = float(c_.gt_vox.iloc[0]) if len(c_) else 0.0
        chk = {"A": dice_from(c_[c_.kept], G)}
        for name, (_, row) in zip(("B", "C"), rejd.iterrows()):
            chk[name] = dice_from(row.to_frame().T, G)
        for k_, v in chk.items():                              # same options as the S15E simulation
            if abs(v - float(getattr(r, f"opt_{k_}"))) > 1e-6:
                raise SystemExit(f"PARITY FAILED {r.cache_id}: option {k_} Dice {v:.4f} vs S15E")
        for k in kept + rej[:2]:
            if int((lab == k).sum()) != int(c_.set_index("k").loc[k, "size_vox"]):
                raise SystemExit(f"PARITY FAILED {r.cache_id}: label {k} size differs from the table")
        c = export_case(r.label, img, lab, kept, rej, pkg, a.step)
        rows.append(dict(label=r.label, role=r.role, cache_id=r.cache_id, group=r.group, s15e_pick=r.pick,
                         opt_A=r.opt_A, opt_B=r.opt_B, opt_C=r.opt_C, jury_dice=r.before, click_dice=r.click_after,
                         options_shown="".join(c["options"]), n_slices=c["n"], x0=c["x0"], y1=c["y1"],
                         z_list=json.dumps(c["z"])))
        print(f"  {r.label}: {r.group:13s} options {''.join(c['options'])} slices {c['n']}", flush=True)
    key = pd.DataFrame(rows)
    key.to_csv(out / "key.csv", index=False)
    order = [l for l in key.label if l != "practice"]
    (pkg / "data" / "manifest.js").write_text("window.STUDY=" + json.dumps(dict(
        study="CIDS reader study v3", practice="practice", cases=order, step_mm=a.step, series=["post", "pre"])) + ";\n")
    tool = Path(a.tool).expanduser()
    shutil.copy(tool, pkg / "index.html")
    for f in [a.sheet] + [s.strip() for s in a.extra.split(",") if s.strip()]:
        shutil.copy(Path(f).expanduser(), pkg / Path(f).name)
    (out / "selection.json").write_text(json.dumps(dict(seed=SEED, groups=dict(GROUPS), excluded=exclude,
                                                        counts=key.group.value_counts().to_dict()), indent=1))
    leak = [f.name for f in pkg.rglob("*") if f.is_file() and f.suffix in (".js", ".html")
            and any(c in f.read_text(errors="ignore") for c in key.cache_id)]
    if leak:
        raise SystemExit(f"patient IDs found inside the package: {leak}")
    z = shutil.make_archive(str(out / "reader_package"), "zip", root_dir=out, base_dir=PKG)
    mb = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
    print("\ngroups:", key[key.role == "study"].group.value_counts().to_dict())
    print(f"package {mb:.1f} MB -> {z}\nkey (server only, never send) -> {out / 'key.csv'}")


if __name__ == "__main__":
    main()
