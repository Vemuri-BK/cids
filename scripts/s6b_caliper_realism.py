"""S6b (E7): is question-aware help still right with a REALISTIC caliper, and at every budget? CPU, development only.

Until now (S5e/S5h) the simulated caliper returned the expert mask's 3D longest diameter (+ Gaussian error). A
radiologist's caliper is a 2D line on ONE axial slice. Here:
    caliper   = longest in-plane diameter of the expert tumour (largest 26-connected component) on its best AXIAL
                slice, + reader error N(0, SD^2), SD in {0, 2, 3, 5} mm, 200 repeats (expected correctness per patient)
    reference R3D  expert 3D longest diameter / T-stage (as in every earlier experiment)
              R2D  expert best-axial-slice diameter / T-stage (closer to how size is measured clinically)
    the system's own answers (automatic, after a click) stay as they are (3D, from the mask)
Who gets help: Version 1 QC order (S3n, empty masks first), as S5e. Which help: none / all_click / all_caliper /
routed (S5e router, TAU 0.25) / random_click (random order instead of QC, mean of 200 orders).
Budgets 0-50% of patients in 5% steps, plus 100%. Clinician time: click 5 s, caliper 30 s.
Outcomes per patient: T-stage correct; All-Fields-Correct report (side, lesions, size within 5 mm, volume within
20%, stage). A caliper replaces size and stage only; the other fields stay automatic.

Frozen claims (caliper_rule.json written before anything is scored; train OOF 1,080 decides, val reported;
paired patient bootstrap n 5000, seed 0)
    K1  R3D, 2D caliper SD 3 mm: all_caliper at 10% > all_click at 100% in T-stage accuracy (CI lower bound > 0)
    K2  R3D, 2D caliper SD 3 mm: routed at 10% > all_click at 10% (CI lower bound > 0)
    K3  R2D, 2D caliper SD 3 mm: all_caliper at 10% > all_click at 100% (CI lower bound > 0)
    K4  descriptive: budget curves (T-stage, All-Fields-Correct), 2D vs 3D diameter agreement
Steps
    --step measure   (needs the cache) expert 2D axial / coronal / sagittal and 3D diameters -> diameters.csv
    --step analyse   curves, claims
Usage (server, vlm env)
    python -u scripts/s6b_caliper_realism.py --step measure --cache_root ~/data
    python -u scripts/s6b_caliper_realism.py --step analyse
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
import s5a_answers as A  # noqa: E402
import s5e_routing as R  # noqa: E402

AXIAL_AXIS = 2                       # cache is canonical RAS at 1 mm: axis 2 = superior-inferior
CLICK_S, CALIPER_S = 5.0, 30.0
SDS = [0.0, 2.0, 3.0, 5.0]
N_REPEATS = 200
SIZE_TOL_MM, VOL_TOL = 5.0, 0.20
BUDGETS = [round(0.05 * i, 2) for i in range(11)] + [1.0]
POLICIES = ["none", "random_click", "all_click", "all_caliper", "routed"]
N_RANDOM = 200
FIELDS = ["side", "lesions", "size", "volume", "stage"]
RULE = dict(
    caliper=f"longest in-plane diameter of the expert tumour (largest component) on its best axial slice (axis "
            f"{AXIAL_AXIS}) + N(0, SD^2), SD in {SDS} mm, {N_REPEATS} repeats",
    references="R3D = expert 3D longest diameter / stage; R2D = expert best-axial-slice diameter / stage",
    system_answers="unchanged (3D, from the automatic / clicked mask)",
    who="Version 1 QC order (S3n risk_baseline, empty first); random_click = mean over 200 random orders",
    budgets=BUDGETS, cost_seconds=dict(click=CLICK_S, caliper=CALIPER_S),
    K1="R3D, SD 3 mm: all_caliper b=10% > all_click b=100% in T-stage accuracy (CI lower bound > 0)",
    K2="R3D, SD 3 mm: routed b=10% > all_click b=10% (CI lower bound > 0)",
    K3="R2D, SD 3 mm: all_caliper b=10% > all_click b=100% (CI lower bound > 0)",
    K4="descriptive: budget curves for T-stage and All-Fields-Correct; 2D vs 3D agreement",
    decides="train_oof (1,080); val reported", bootstrap=dict(n=5000, seed=0))


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def feret_2d(pix):
    """Longest distance (mm, 1 mm pixels) between two pixels of a 2D region, +1 (edge to edge, as S5a)."""
    pts = np.argwhere(pix).astype(float)
    if len(pts) < 2:
        return float(len(pts) > 0)
    if len(pts) >= 4:
        try:
            from scipy.spatial import ConvexHull
            pts = pts[ConvexHull(pts).vertices]
        except Exception:                                 # collinear pixels: keep the extremes of the line
            pass
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    return float(d.max()) + 1.0


def plane_diameters(comp, axis):
    """Best in-plane diameter over all slices perpendicular to `axis`; returns (diameter, slice index)."""
    best, at = 0.0, -1
    for i in np.unique(np.argwhere(comp)[:, axis]):
        d = feret_2d(np.take(comp, i, axis=axis))
        if d > best:
            best, at = d, int(i)
    return best, at


def _measure(job):
    from cids.data.cache import load_case
    cid, split, path = job
    _, gt = load_case(path)
    comps = A.components(gt > 0)
    if not comps:
        return dict(cache_id=cid, split=split, d3d=0.0, d_axial=0.0, axial_slice=-1, d_coronal=0.0, d_sagittal=0.0)
    big = comps[0]
    ax, s = plane_diameters(big, AXIAL_AXIS)
    others = [plane_diameters(big, k)[0] for k in range(3) if k != AXIAL_AXIS]
    return dict(cache_id=cid, split=split, d3d=A.feret_diameter(big), d_axial=ax, axial_slice=s,
                d_coronal=others[0], d_sagittal=others[1])


def step_measure(a, out):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    sp = pd.read_csv(a.splits)
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    want = {s: set(m5a[(m5a.split == s) & (m5a["mask"] == "expert")].cache_id) for s in ("train_oof", "val")}
    jobs = []
    for split, cs in (("train_oof", "train"), ("val", "val")):          # development only: test never read
        jobs += [(c, split, p) for c, p in require_cases(sp, root, cs) if c in want[split]]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"S6b measure | {len(jobs)} development patients", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_measure, jobs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    e = m5a[m5a["mask"] == "expert"].set_index(["split", "cache_id"]).diameter_mm
    diff = (df.set_index(["split", "cache_id"]).d3d - e.reindex(df.set_index(["split", "cache_id"]).index)).abs()
    print(f"parity 3D diameter vs S5a expert: max |diff| {diff.max():.3f} mm")
    if diff.max() > 0.01:
        raise SystemExit("3D diameter does not reproduce S5a: stop")
    df.to_csv(out / "diameters.csv", index=False)
    print(f"-> {out / 'diameters.csv'}")


# ----------------------------------------------------------------------------------------------
# per-patient outcomes
# ----------------------------------------------------------------------------------------------
def stage_of(d):
    return np.array(["T1", "T2", "T3"], dtype=object)[np.searchsorted(np.asarray(A.T_CUTS), np.asarray(d, float),
                                                                       side="left")]


def fields_ok(m, e, ref_d, ref_t):
    """Per patient, per field: is the answer in `m` acceptable against the reference?"""
    vol = (np.abs(m.volume_ml - e.volume_ml) / np.maximum(e.volume_ml, 1e-6)) <= VOL_TOL
    return pd.DataFrame(dict(side=m.side == e.side, lesions=m.n_lesions == e.n_lesions,
                             size=(m.diameter_mm - ref_d).abs() <= SIZE_TOL_MM, volume=vol,
                             stage=m.t_stage == ref_t), index=e.index).astype(float)


def outcome_table(m5a, mres, dia, ref):
    """Per patient: stage / all-fields correctness without help, after a click, after a caliper (per SD)."""
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id")
    au = m5a[m5a["mask"] == "auto"].set_index("cache_id").reindex(e.index)
    v1 = mres[mres["mask"] == "v1_rescue"].set_index("cache_id").reindex(e.index)
    miss = v1.t_stage.isna()                                                 # patients without a rescue: as auto
    v1 = v1.copy()
    for col in v1.columns.intersection(au.columns):
        v1.loc[miss, col] = au.loc[miss, col]
    d = dia.set_index("cache_id").reindex(e.index)
    if d.d_axial.isna().any():
        raise SystemExit("diameters.csv does not cover every patient: run --step measure")
    ref_d = (e.diameter_mm if ref == "R3D" else d.d_axial).astype(float)
    ref_t = pd.Series(stage_of(ref_d), index=e.index)
    if ref == "R3D":
        ref_t = e.t_stage
    fa, fc = fields_ok(au, e, ref_d, ref_t), fields_ok(v1, e, ref_d, ref_t)
    t = pd.DataFrame(dict(st_auto=fa.stage, st_click=fc.stage, all_auto=fa.min(axis=1), all_click=fc.min(axis=1),
                          diam_auto=au.diameter_mm, empty=(au.volume_ml <= 0)), index=e.index)
    t["route"] = R.route(t.diam_auto, t.empty)
    rest = fa[["side", "lesions", "volume"]].min(axis=1).to_numpy()          # fields a caliper does not touch
    for sd in SDS:
        st = np.zeros(len(t)); al = np.zeros(len(t))
        reps = 1 if sd == 0 else N_REPEATS
        for s in range(reps):
            err = np.random.default_rng(s).normal(0.0, sd, len(t)) if sd > 0 else np.zeros(len(t))
            dc = d.d_axial.to_numpy(float) + err
            ok_t = stage_of(dc) == ref_t.to_numpy()
            ok_s = np.abs(dc - ref_d.to_numpy()) <= SIZE_TOL_MM
            st += ok_t; al += ok_t * ok_s * rest
        t[f"st_cal{int(sd)}"], t[f"all_cal{int(sd)}"] = st / reps, al / reps
    return t


def run_policy(t, order, n, pol, sd, rng=None):
    """Per-patient (stage_ok, all_ok, seconds) when the first n patients of `order` get help."""
    if pol == "random_click":
        acc = [run_policy(t, list(np.random.default_rng(s).permutation(t.index)), n, "all_click", sd)
               for s in range(N_RANDOM)]
        return tuple(np.mean([x[k] for x in acc], axis=0) for k in range(3))
    act = np.full(len(t), "none", dtype=object)
    rev = np.zeros(len(t), bool)
    rev[pd.Index(t.index).get_indexer(order[:n])] = True
    if pol == "all_click":
        act[rev] = "click"
    elif pol == "all_caliper":
        act[rev] = "caliper"
    elif pol == "routed":
        act[rev] = t.route.to_numpy()[rev]
    s = int(sd)
    st = np.where(act == "click", t.st_click, np.where(act == "caliper", t[f"st_cal{s}"], t.st_auto)).astype(float)
    al = np.where(act == "click", t.all_click, np.where(act == "caliper", t[f"all_cal{s}"], t.all_auto)).astype(float)
    sec = np.where(act == "click", CLICK_S, np.where(act == "caliper", CALIPER_S, 0.0))
    return st, al, sec


def paired(x, y, idx):
    d = np.asarray(x, float) - np.asarray(y, float)
    bs = d[idx].mean(1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return dict(a=float(np.mean(x)), b=float(np.mean(y)), diff=float(d.mean()), ci95=[lo, hi], holds=bool(lo > 0))


def analyse(m5a, mres, dia, qc_csv, split):
    B = RULE["bootstrap"]
    rows, claims, tabs = [], {}, {}
    for ref in ("R3D", "R2D"):
        t = outcome_table(m5a, mres, dia, ref)
        tabs[ref] = t
        order = list(A.qc_order(qc_csv, t.index))
        N = len(t)
        idx = np.random.default_rng(B["seed"]).integers(0, N, (B["n"], N))
        for sd in SDS:
            for b in BUDGETS:
                n = int(np.ceil(b * N))
                for pol in POLICIES:
                    if pol == "random_click" and b not in (0.10, 1.0):
                        continue                                              # costly; two budgets suffice
                    st, al, sec = run_policy(t, order, n, pol, sd)
                    rows.append(dict(split=split, reference=ref, caliper_sd=sd, budget=b, policy=pol, n_helped=n,
                                     t_stage_acc=st.mean(), all_fields=al.mean(), clinician_min=sec.sum() / 60))
        n10 = int(np.ceil(0.10 * N))
        cal10 = run_policy(t, order, n10, "all_caliper", 3.0)[0]
        clk100 = run_policy(t, order, N, "all_click", 3.0)[0]
        if ref == "R3D":
            claims["K1"] = paired(cal10, clk100, idx)
            claims["K2"] = paired(run_policy(t, order, n10, "routed", 3.0)[0],
                                  run_policy(t, order, n10, "all_click", 3.0)[0], idx)
        else:
            claims["K3"] = paired(cal10, clk100, idx)
    d = dia.set_index("cache_id").reindex(tabs["R3D"].index)
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id").reindex(d.index)
    agree = dict(split=split, n=len(d), mean_3d_minus_axial_mm=float((d.d3d - d.d_axial).mean()),
                 median_3d_minus_axial_mm=float((d.d3d - d.d_axial).median()),
                 axial_is_largest_plane=float((d.d_axial >= np.maximum(d.d_coronal, d.d_sagittal)).mean()),
                 stage_changes_3d_vs_axial=float((stage_of(d.d3d) != stage_of(d.d_axial)).mean()),
                 expert_stage_3d=e.t_stage.value_counts().to_dict(),
                 expert_stage_axial=pd.Series(stage_of(d.d_axial)).value_counts().to_dict())
    return rows, claims, agree


def step_analyse(a, out):
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    m5a, mres = m5a[m5a.split != "test"], mres[mres.split != "test"]          # development data only
    dia = pd.read_csv(out / "diameters.csv")
    rows, allc, agree = [], {}, []
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        ms, mr, dd = m5a[m5a.split == split], mres[mres.split == split], dia[dia.split == split]
        if not len(ms):
            continue
        r, c, g = analyse(ms, mr, dd, qc, split)
        rows += r; allc[split] = c; agree.append(g)
    cur = pd.DataFrame(rows)
    cur.to_csv(out / "curves.csv", index=False)
    (out / "caliper_claims.json").write_text(json.dumps(allc, indent=1))
    (out / "diameter_agreement.json").write_text(json.dumps(agree, indent=1, default=float))
    pd.set_option("display.width", 200)
    for split in allc:
        c = cur[cur.split == split]
        for ref in ("R3D", "R2D"):
            x = c[(c.reference == ref) & (c.budget.isin([0.0, 0.10, 1.0]))]
            print(f"\n[{split} | reference {ref}] T-stage accuracy at budget 0 / 10% / 100% (rows policy x caliper SD)")
            print(x.pivot_table(index=["policy", "caliper_sd"], columns="budget", values="t_stage_acc").round(3)
                  .to_string())
        x = c[(c.reference == "R3D") & (c.caliper_sd == 3.0) & (c.policy != "random_click")]
        print(f"\n[{split} | R3D | caliper SD 3 mm] budget curve: T-stage accuracy")
        print(x.pivot_table(index="budget", columns="policy", values="t_stage_acc").round(3).to_string())
        print(f"[{split} | R3D | caliper SD 3 mm] budget curve: All-Fields-Correct")
        print(x.pivot_table(index="budget", columns="policy", values="all_fields").round(3).to_string())
    print("\n2D vs 3D diameters:", json.dumps(agree, indent=1, default=float))
    print("\nclaims:", json.dumps(allc, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["measure", "analyse"], required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6b_caliper_realism"))
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "caliper_rule.json").exists():
        (out / "caliper_rule.json").write_text(json.dumps(RULE, indent=1))         # frozen before scoring
    dict(measure=step_measure, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()
