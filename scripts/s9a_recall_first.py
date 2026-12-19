"""S9a (Test 1, 'find generously, choose wisely'): do LOOSER candidates + the radiomics jury beat the standard 0.5
candidates? No network is retrained - only the candidate threshold and the number of candidates change, and the
jury is re-fitted (cross-fitted, S3k recipe) on each candidate set.

Data: SegResNet OUT-OF-FOLD probability maps of the 1,080 training patients (S3g cases: seg = prob x 255). The
official test set and the validation set are not used (this is a pilot on cross-fitted training patients).
Configurations (written before any result)
    reference   tau 0.5, K 5 (the standard candidates; must reproduce S3k B0_rad - parity printed)
    hysteresis  candidates = connected components (26-connected, >= 100 voxels) of prob > tau, the K largest;
                each candidate's voxels = its prob > 0.5 part if it has one, else its prob > tau part
                ('detect low, delineate at 0.5'); tau in 0.4 / 0.3 / 0.2, K in 5 / 8  -> 6 configurations
    loose       tau 0.3, K 5, candidate voxels = the whole prob > 0.3 component (descriptive)
    Voxels of components that are not candidates, and the prob in (tau, 0.5] rim of hysteresis candidates, are
    excluded from the radiomics background (as all non-candidate SegResNet voxels are in S3k).
Jury: S3k recipe (24 clues, HGB grid, inner-fold threshold), S3k outer folds, seed = config seed + 101 (f + 1).
Measures per patient: pipeline Dice (jury), tumour coverage of the candidates, perfect-choice ceiling, Dice < 0.1,
Dice < 0.5, kept blobs.
Frozen rule (recall_first_rule.json)
    T1  at least one of the 6 hysteresis configurations beats the reference: mean pipeline Dice difference,
        one-sided paired bootstrap p (5000, seed 0), Holm over the 6 at 0.05; OR >= 20% fewer Dice < 0.1 and mean
        Dice >= reference - 0.005. Descriptive: loose, coverage, ceiling, per hospital.
Usage (server, vlm env)
    python -u scripts/s9a_recall_first.py --step candidates --cache_root ~/data --workers 16
    python -u scripts/s9a_recall_first.py --step jury --workers 7
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

CONFIGS = {"ref_t50_k5": (0.5, 5, "hyst")}
for _t in (0.4, 0.3, 0.2):
    for _k in (5, 8):
        CONFIGS[f"hyst_t{int(_t * 100)}_k{_k}"] = (_t, _k, "hyst")
CONFIGS["loose_t30_k5"] = (0.3, 5, "loose")
HYST = [c for c in CONFIGS if c.startswith("hyst")]
RULE = dict(
    T1="at least one of the 6 hysteresis configurations (tau 0.4 / 0.3 / 0.2 x K 5 / 8) beats the reference "
       "(tau 0.5, K 5): mean pipeline Dice difference, one-sided paired bootstrap p (5000, seed 0), Holm over 6 at "
       "0.05; OR >= 20% fewer patients with Dice < 0.1 and mean Dice >= reference - 0.005",
    candidates="components (26-connected, >= 100 voxels) of prob > tau, K largest; hysteresis voxels = prob > 0.5 "
               "part if any, else prob > tau part; loose (tau 0.3, K 5) = whole component (descriptive)",
    jury="S3k recipe, S3k outer folds, seed = config seed + 101 (f + 1); reference must reproduce S3k B0_rad",
    data="1,080 training patients, SegResNet out-of-fold maps (S3g); validation and test not used")


def build_case(prob, tau, K, mode, min_vox=100):
    """-> (lab2, [(k, size)]): lab2 labels candidate k on its final voxels; every other voxel of prob > tau carries
    a label > all candidate labels (excluded from the radiomics background, never a candidate)."""
    from scipy import ndimage
    det = prob > tau
    lab, n = ndimage.label(det, structure=np.ones((3, 3, 3)))
    if n == 0:
        return lab.astype(np.int32), []
    size = ndimage.sum(det, lab, range(1, n + 1))
    order = [int(i) + 1 for i in np.argsort(-size, kind="stable") if size[i] >= min_vox][:K]
    if not order:
        order = [int(np.argmax(size)) + 1]
    lab2 = np.where(lab > 0, lab + n, 0).astype(np.int32)          # non-candidates: labels n+1 .. 2n
    core = prob > 0.5
    cands = []
    for k in order:
        comp = lab == k
        fin = comp & core if (mode == "hyst" and (comp & core).any()) else comp
        lab2[fin] = k
        cands.append((k, int(fin.sum())))
    cands.sort(key=lambda x: -x[1])
    return lab2, cands


def _case(job):
    import s5p_loho_pipeline as P
    from cids.data.cache import load_case
    from cids.radiomics import case_features
    cid, cache_path, seg_path, configs = job
    img, gt = load_case(cache_path); gt = gt > 0
    prob = np.load(seg_path)["seg"].astype(np.float32) / 255.0
    if prob.shape != gt.shape:
        raise SystemExit(f"{cid}: map {prob.shape} vs cache {gt.shape}")
    out = {}
    for name, (tau, K, mode) in configs.items():
        lab2, cands = build_case(prob, tau, K, mode)
        if not cands:
            out[name] = ([dict(cache_id=cid, k=-1, size_vox=0, inter_vox=0, gt_vox=int(gt.sum()), on_tumour=0)], [])
            continue
        lab_c = np.where(np.isin(lab2, [k for k, _ in cands]), lab2, 0)
        rows = P.finder_rows(cid, prob, lab_c, [(k, float(s)) for k, s in cands], gt)
        rad = case_features(cid, img, lab2, [k for k, _ in cands])
        out[name] = (rows, rad)
    return cid, out


def step_candidates(a, out):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    import s5p_loho_pipeline as P
    todo = {n: c for n, c in CONFIGS.items() if not (out / f"{n}_table.csv").exists()}
    if not todo:
        print("all candidate tables exist"); return
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    cases = require_cases(sp, Path(root), "train")                       # train only
    cdir = Path(a.s3g_cases).expanduser()
    miss = [c for c, _ in cases if not (cdir / f"{c}.npz").exists()]
    if miss:
        raise SystemExit(f"{len(miss)} out-of-fold maps missing in {cdir}, e.g. {miss[:3]}")
    jobs = [(c, str(p), str(cdir / f"{c}.npz"), todo) for c, p in cases][: a.limit or None]
    acc = {n: ([], []) for n in todo}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (cid, res) in enumerate(ex.map(_case, jobs, chunksize=2), 1):
            for n, (r, q) in res.items():
                acc[n][0].extend(r); acc[n][1].extend(q)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    for n, (r, q) in acc.items():
        P.assemble(r, q).to_csv(out / f"{n}_table.csv", index=False)
        print(f"  -> {n}_table.csv", flush=True)


def _init(n):
    os.environ["OMP_NUM_THREADS"] = str(n)
    from threadpoolctl import threadpool_limits
    threadpool_limits(n)


def _fit_config(job):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    name, table, folds, C = job
    _, FB, _ = L.arms_features(C)
    pats = J.load_patients(table, FB, C["forbidden_features"])
    rows = []
    for f in range(C["outer_folds"]):
        tr = [p for p in pats if folds[p["cid"]] != f]; te = [p for p in pats if folds[p["cid"]] == f]
        arm, model, t, _ = K.fit_arm(name, FB, tr, C, C["seed"] + 101 * (f + 1))
        for p in te:
            m = J.decide_threshold(arm, model, p, t)
            G = p["tgt"]["G"]
            rows.append(dict(config=name, cache_id=p["cid"], hospital=S.collection_of(p["cid"]), K=p["K"],
                             dice=S.dice_counts(p["tgt"], m),
                             perfect=S.dice_counts(p["tgt"], L.simple_rules(p)["perfect"]),
                             coverage=float(p["tgt"]["I"].sum() / G) if G > 0 else np.nan, kept=int(m.sum())))
    return rows


def step_jury(a, out):
    import s7a_newhospital_jury as N7
    C = json.loads(Path(a.config).expanduser().read_text())
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    jobs = [(n, str(out / f"{n}_table.csv"), folds, C) for n in CONFIGS]
    miss = [j[1] for j in jobs if not Path(j[1]).exists()]
    if miss:
        raise SystemExit(f"missing tables, run --step candidates: {miss[:2]}")
    import multiprocessing as mp
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(max(1, (os.cpu_count() or 2) // a.workers),)) as ex:
        for r in ex.map(_fit_config, jobs):
            rows += r
            print(f"  {r[0]['config']} done | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / "per_patient.csv", index=False)
    ref = df[df.config == "ref_t50_k5"].set_index("cache_id")
    s3k = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    s3k = s3k[s3k.split == "train_oof"].set_index("cache_id").B0_rad_dice
    par = float((ref.dice - s3k.reindex(ref.index)).abs().max())
    print(f"parity: reference vs S3k B0_rad, max |dDice| {par:.2e}" + ("  OK" if par < 1e-6 else
          "  (differs - the reference row of this run is the comparison baseline)"))
    summ = df.groupby("config").agg(dice=("dice", "mean"), perfect=("perfect", "mean"), coverage=("coverage", "mean"),
                                    fail01=("dice", lambda x: int((x < 0.1).sum())),
                                    fail05=("dice", lambda x: int((x < 0.5).sum())),
                                    kept=("kept", "mean"), cands=("K", "mean")).reindex(list(CONFIGS))
    byh = df.pivot_table(index="config", columns="hospital", values="dice", aggfunc="mean").reindex(list(CONFIGS))
    tests = []
    for n in HYST:
        x = df[df.config == n].set_index("cache_id").dice.reindex(ref.index)
        diff, ci, p = N7.paired_p(x.to_numpy(), ref.dice.to_numpy())
        f_, fr = int((x < 0.1).sum()), int((ref.dice < 0.1).sum())
        tests.append(dict(config=n, diff=diff, ci95=ci, p_one_sided=p, fail01=f_, fail01_ref=fr,
                          route2=bool(f_ <= 0.8 * fr and diff >= -0.005)))
    ok = N7.holm(np.array([t["p_one_sided"] for t in tests]))
    for t, o in zip(tests, ok):
        t["route1_holm"] = bool(o); t["passes"] = bool(o or t["route2"])
    lo = df[df.config == "loose_t30_k5"].set_index("cache_id").dice.reindex(ref.index)
    claims = dict(T1=dict(tests=tests, holds=any(t["passes"] for t in tests)), parity_max_abs=par,
                  loose_descriptive=dict(zip(["diff", "ci95", "p"], N7.paired_p(lo.to_numpy(), ref.dice.to_numpy()))))
    (out / "claims.json").write_text(json.dumps(claims, indent=1))
    summ.to_csv(out / "summary.csv"); byh.to_csv(out / "by_hospital.csv")
    pd.set_option("display.width", 200)
    print("\n1,080 training patients (out-of-fold maps, cross-fitted jury):")
    print(summ.round(4).to_string())
    print("\nmean pipeline Dice by hospital:")
    print(byh.round(4).to_string())
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["candidates", "jury"], required=True)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3g_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s9a_recall_first"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "recall_first_rule.json").exists():
        (out / "recall_first_rule.json").write_text(json.dumps(RULE, indent=1))     # frozen before any result
    dict(candidates=step_candidates, jury=step_jury)[a.step](a, out)


if __name__ == "__main__":
    main()
