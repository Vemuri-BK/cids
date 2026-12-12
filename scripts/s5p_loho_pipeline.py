"""S5p (Level 2): the whole automatic pipeline on a hospital it has NEVER seen.

For every held-out hospital H, SegResNet was retrained without H (run_lohodev.sh: development data only, official
test never read). Its probability maps of H's development patients go through the Version 1 automatic pipeline:
    candidates   P > 0.5, 26-connected, >= 100 voxels (0.1 ml), top 5 by size  (= s3a.components)
    clues        7 finder clues (= s3d.candidate_rows) + 15 radiomics + 2 relative (= S3k: cids.radiomics,
                 add_position, add_rel2)
    jury         HistGradientBoosting refitted without H on the other hospitals' S3k tables (the S5o fit:
                 same recipe and seed, so the same jury as Level 1)
    answers      size, volume, T-stage, lesions, side (= S5a), acceptability (= S5f thresholds)
CPU only. The in-hospital pipeline on the same patients (S5k measures: SegResNet and jury trained with H) is the
reference. QC and the one-click rescue are not part of this test.

Frozen claims (loho_pipeline_rule.json written before any candidate is built; pooled over held-out hospitals)
    L2a  Dice(jury with radiomics) - Dice(rel20 size rule), paired patient bootstrap 95% CI lower bound > 0
    L2b  Dice(jury with radiomics) - Dice(jury without radiomics), CI lower bound > 0
Reported: SegResNet's own mask (S1 heldout_metrics), every selection rule, failures, drop vs in-hospital pipeline,
answer acceptability per question.

Steps (re-run --step jury / answers whenever another hospital finishes; candidates skips finished hospitals)
    --step parity       rebuilds 30 val patients from S3f's probability maps; must equal S3k's val table
    --step candidates   per finished hospital: candidate tables + component maps (parallel)
    --step jury         decisions per patient, Dice summary, claims
    --step answers      clinical answers of every rule, acceptability, comparison with the in-hospital pipeline
Usage (server, vlm env)
    python -u scripts/s5p_loho_pipeline.py --step parity --cache_root ~/data      (must print 'parity OK')
    python -u scripts/s5p_loho_pipeline.py --step candidates --cache_root ~/data
    python -u scripts/s5p_loho_pipeline.py --step jury
    python -u scripts/s5p_loho_pipeline.py --step answers --cache_root ~/data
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

HOSPITALS = ["DUKE", "ISPY1", "ISPY2", "NACT"]
ARMS = ["keep_all", "largest", "rel20", "loho_B0", "loho_B0_rad", "perfect"]
QUESTIONS = ["mask", "stage", "size", "volume", "lesions", "side"]
CLAIM_Q = ["stage", "size", "volume", "lesions"]
RULE = dict(L2a="pooled over held-out hospitals: mean Dice(loho_B0_rad) - mean Dice(rel20) on the held-out "
                "SegResNet's candidates, paired patient bootstrap (n 5000, seed 0) 95% CI lower bound > 0",
            L2b="pooled: mean Dice(loho_B0_rad) - mean Dice(loho_B0), CI lower bound > 0",
            pipeline="components(P>0.5, min 100 vox, top 5) -> 7 finder + 15 radiomics + 2 relative clues -> "
                     "S5o jury refit without the hospital (S3k recipe, seed = config seed + 1000 + hospital index)",
            data="development patients only; official test never read")


# ----------------------------------------------------------------------------------------------
# candidates (= s3a.components + s3d.candidate_rows without the SAM columns)
# ----------------------------------------------------------------------------------------------
def components(mask, min_vox=100, top_k=5):
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return lab, []
    size = ndimage.sum(mask, lab, range(1, n + 1))
    order = [int(i) + 1 for i in np.argsort(-size) if size[i] >= min_vox][:top_k]
    if not order:                                   # keep the largest even if tiny (as s3a)
        order = [int(np.argmax(size)) + 1]
    return lab, [(k, float(size[k - 1])) for k in order]


def finder_rows(cid, sprob, lab, cands, gt):
    largest = max(s for _, s in cands)
    rows = []
    for rank, (k, size) in enumerate(cands):
        comp = lab == k
        seg_ml = size / 1000
        rows.append(dict(cache_id=cid, k=k, rank=rank, n_cand=len(cands), seg_ml=seg_ml, size_vox=int(size),
                         inter_vox=int((comp & gt).sum()), gt_vox=int(gt.sum()), log_seg_ml=np.log(seg_ml),
                         rel_size=size / largest, is_largest=int(rank == 0),
                         seg_prob_mean=float(sprob[comp].mean()), seg_prob_max=float(sprob[comp].max())))
    for r in rows:
        r["on_tumour"] = int(r["inter_vox"] > 0)
    return rows


def _case(job):
    """One patient: probability map -> candidates, finder clues, radiomics; writes the component map."""
    from cids.data.cache import load_case
    from cids.radiomics import case_features
    cid, cache_path, pred_path, case_out = job
    img, gt = load_case(cache_path); gt = gt > 0
    d = np.load(pred_path)
    if "prob" not in d:
        raise SystemExit(f"{pred_path} has no 'prob' (s1 must run with --save_prob)")
    sprob = d["prob"].astype(np.float32) / 255.0
    if sprob.shape != gt.shape:
        raise SystemExit(f"{cid}: probability map {sprob.shape} != cache {gt.shape}")
    lab, cands = components(sprob > 0.5)
    lab = lab.astype(np.int32)
    np.savez_compressed(case_out, seg=d["prob"], lab=lab)
    if not cands:
        return [dict(cache_id=cid, k=-1, size_vox=0, inter_vox=0, gt_vox=int(gt.sum()), on_tumour=0)], []
    return finder_rows(cid, sprob, lab, cands, gt), case_features(cid, img, lab, [k for k, _ in cands])


def assemble(rows, rad):
    import s3k_radiomics_matched as K
    from cids.radiomics import RAD_EXTRACTED, add_position
    df = pd.DataFrame(rows)
    rad = pd.DataFrame(rad, columns=["cache_id", "k"] + RAD_EXTRACTED)
    m = df.merge(rad, on=["cache_id", "k"], how="left", validate="one_to_one")
    if m[m.k >= 0][["cx", "cy", "cz"]].isna().all(axis=1).any():
        raise SystemExit("some candidates have no radiomics row")
    return K.add_rel2(add_position(m))


def finished(a):
    base = Path(a.lohodev).expanduser()
    hs = [h for h in HOSPITALS if (base / f"seg_{h}" / "heldout_summary.json").exists()]
    if a.hospitals:
        hs = [h for h in hs if h in a.hospitals.split(",")]
    return hs, base


def dev_patients(a, h):
    """[(cid, split, cache_path)] for the development patients of hospital h."""
    from cids.data.cache import find_cache_root
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    col = sp[f"lohodev_{h}"]
    if ((sp.split == "test") & (col != "excluded")).any():
        raise SystemExit("split file puts official test patients into use: refused")
    out = []
    for cid, off, s in sp[col == "heldout"][["cache_id", "official", "split"]].itertuples(index=False):
        p = root / ("train" if off == "train" else "val") / f"{cid}.npz"
        if not p.exists():
            raise SystemExit(f"missing cache file {p}")
        out.append((cid, "train_oof" if s == "train" else "val", p))
    return out


def step_candidates(a, out):
    hs, base = finished(a)
    print(f"S5p candidates | finished hospitals: {hs}", flush=True)
    for h in hs:
        f = out / f"{h}_table.csv"
        if f.exists():
            print(f"  {h}: {f.name} exists, skipping", flush=True); continue
        cdir = out / "cases" / h; cdir.mkdir(parents=True, exist_ok=True)
        pdir = base / f"seg_{h}" / "heldout_pred"
        jobs = [(cid, str(p), str(pdir / f"{cid}.npz"), str(cdir / f"{cid}.npz")) for cid, _, p in dev_patients(a, h)]
        miss = [j[2] for j in jobs if not Path(j[2]).exists()]
        if miss:
            raise SystemExit(f"{h}: {len(miss)} probability maps missing, e.g. {miss[:2]}")
        rows, rad, t0 = [], [], time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (r, q) in enumerate(ex.map(_case, jobs, chunksize=4)):
                rows += r; rad += q
                if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                    print(f"  {h}: {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
        assemble(rows, rad).to_csv(f, index=False)
        print(f"  -> {f}", flush=True)


def step_parity(a, out):
    """The candidate + clue code above must reproduce S3k's val table from S3f's val probability maps."""
    from cids.data.cache import find_cache_root
    import tempfile
    vt = pd.read_csv(Path(a.s3k).expanduser() / "val_table.csv")
    vdir = Path(a.val_cases).expanduser()
    vdir = vdir if any(vdir.glob("*.npz")) else next(vdir.rglob("*.npz")).parent
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    ids = sorted(vt.cache_id.unique())[: a.n_parity]
    official = dict(pd.read_csv(a.splits)[["cache_id", "official"]].values)   # our val = official train split
    tmp = Path(tempfile.mkdtemp())
    jobs = []
    for cid in ids:
        z = np.load(vdir / f"{cid}.npz")
        np.savez(tmp / f"{cid}_p.npz", prob=z["seg"])
        sub = "train" if official.get(cid, "train") == "train" else "val"
        jobs.append((cid, str(root / sub / f"{cid}.npz"), str(tmp / f"{cid}_p.npz"), str(tmp / f"{cid}.npz")))
    rows, rad = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for r, q in ex.map(_case, jobs):
            rows += r; rad += q
    new = assemble(rows, rad).set_index(["cache_id", "k"]).sort_index()
    old = vt[vt.cache_id.isin(ids)].set_index(["cache_id", "k"]).sort_index()
    cols = [c for c in ("rank", "n_cand", "size_vox", "inter_vox", "gt_vox", "log_seg_ml", "rel_size", "is_largest",
                        "seg_prob_mean", "seg_prob_max", "rad_sphericity", "rad_ring_cnr", "rad_sub_entropy",
                        "rad_dist_to_dom_mm", "rel_seg_prob", "rel_ring_cnr") if c in old and c in new]
    # S3f computed val clues from the float probability; its saved map (and every Level 2 map) is rounded to
    # 1/255, so probability clues may differ by ~0.002 and a voxel at exactly 0.5 may flip.
    same_pat = [c for c in ids if new.loc[c].index.equals(old.loc[c].index)]
    print(f"S5p parity on {len(ids)} val patients | identical candidate sets: {len(same_pat)}")
    idx = old.loc[same_pat].index
    diff = (new.loc[idx, cols] - old.loc[idx, cols]).abs().max()
    print(diff.to_string())
    # tolerances: a few boundary voxels may flip (map rounded to 1/255 at the 0.5 cut-off) -> sizes within 5 voxels,
    # every derived clue within 0.01; anything larger means different code
    tol = {c: (5.0 if c in ("size_vox", "inter_vox") else 0.0 if c in ("rank", "n_cand", "gt_vox", "is_largest")
               else 0.01) for c in cols}
    bad = [c for c in cols if diff[c] > tol[c]]
    if len(same_pat) < 0.9 * len(ids) or bad:
        raise SystemExit(f"parity failed (identical patients {len(same_pat)}/{len(ids)}, columns {bad}): stop")
    print("parity OK: the Level 2 pipeline reproduces S3k")


# ----------------------------------------------------------------------------------------------
# jury
# ----------------------------------------------------------------------------------------------
def paired(x, y, B=5000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def step_jury(a, out):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    C = json.loads(Path(a.config).read_text())
    FA, FB, _ = L.arms_features(C)
    s3k = Path(a.s3k).expanduser()
    dev = [p for s in ("train_oof", "val") for p in J.load_patients(s3k / f"{s}_table.csv", FB, C["forbidden_features"])]
    hs, base = finished(a)
    hs = [h for h in hs if (out / f"{h}_table.csv").exists()]
    if not hs:
        raise SystemExit("no candidate tables yet: run --step candidates")
    rows = []
    for h in hs:
        i = HOSPITALS.index(h)
        tr = [p for p in dev if S.collection_of(p["cid"]) != h]
        pats = J.load_patients(out / f"{h}_table.csv", FB, C["forbidden_features"])
        split = {c: s for c, s, _ in dev_patients(a, h)}
        raw = pd.read_csv(base / f"seg_{h}" / "heldout_metrics.csv").set_index("cache_id").dice
        dec = {}
        for n, cols in (("loho_B0", FA), ("loho_B0_rad", FB)):
            arm, model, t, _ = K.fit_arm(n, cols, tr, C, C["seed"] + 1000 + i)
            dec[n] = {p["cid"]: J.decide_threshold(arm, model, p, t) for p in pats}
        for p in pats:
            r = dict(hospital=h, split=split[p["cid"]], cache_id=p["cid"], K=p["K"],
                     segresnet_raw_dice=float(raw[p["cid"]]))
            masks = {n: dec[n][p["cid"]] for n in dec}
            masks.update(L.simple_rules(p))
            for n, m in masks.items():
                r[f"{n}_dice"], r[f"{n}_subset"] = S.dice_counts(p["tgt"], m), S.mask_str(p, m)
            rows.append(r)
        print(f"  {h}: jury trained on {len(tr)} patients of the other hospitals, applied to {len(pats)}", flush=True)
    df = pd.DataFrame(rows)
    ref = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv").set_index(["split", "cache_id"])
    df["inhospital_B0_rad_dice"] = [float(ref.loc[(s, c), "B0_rad_dice"]) for s, c in zip(df.split, df.cache_id)]
    df.to_csv(out / "per_patient_subsets.csv", index=False)

    names = ["segresnet_raw", "keep_all", "largest", "rel20", "loho_B0", "loho_B0_rad", "perfect", "inhospital_B0_rad"]
    summ, comp = [], []
    for h in hs + ["ALL"]:
        d = df if h == "ALL" else df[df.hospital == h]
        for n in names:
            x = d[f"{n}_dice"]
            summ.append(dict(hospital=h, arm=n, n=len(d), dice=x.mean(), lt_0_1=int((x < 0.1).sum()),
                             lt_0_5=int((x < 0.5).sum())))
        for name, x, y in (("L2a jury vs size rule", "loho_B0_rad", "rel20"),
                           ("L2b radiomics", "loho_B0_rad", "loho_B0"),
                           ("jury vs SegResNet's own mask", "loho_B0_rad", "segresnet_raw"),
                           ("unseen vs in-hospital pipeline", "loho_B0_rad", "inhospital_B0_rad")):
            dd, ci = paired(d[f"{x}_dice"], d[f"{y}_dice"])
            comp.append(dict(hospital=h, comparison=name, n=len(d), diff=dd, ci_lo=ci[0], ci_hi=ci[1]))
    sm, cp = pd.DataFrame(summ), pd.DataFrame(comp)
    sm.to_csv(out / "dice_summary.csv", index=False); cp.to_csv(out / "comparisons.csv", index=False)
    al = cp[cp.hospital == "ALL"].set_index("comparison")
    claims = dict(hospitals=hs, complete=(len(hs) == len(HOSPITALS)), **{
        k: dict(diff=float(al.loc[c, "diff"]), ci95=[float(al.loc[c, "ci_lo"]), float(al.loc[c, "ci_hi"])],
                holds=bool(al.loc[c, "ci_lo"] > 0))
        for k, c in (("L2a_jury_vs_size_rule", "L2a jury vs size rule"), ("L2b_radiomics", "L2b radiomics"))})
    (out / "claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 200)
    cols = hs + ["ALL"]
    print("\nmean Dice on the unseen hospital (columns):")
    print(sm.pivot(index="arm", columns="hospital", values="dice").reindex(names)[cols].round(3).to_string())
    print("\nfailures Dice < 0.1:")
    print(sm.pivot(index="arm", columns="hospital", values="lt_0_1").reindex(names)[cols].to_string())
    print("\npaired comparisons:")
    print(cp.round(4).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))


# ----------------------------------------------------------------------------------------------
# answers
# ----------------------------------------------------------------------------------------------
def _ids(v):
    return [] if pd.isna(v) or str(v) == "" else [int(float(x)) for x in str(v).split("+")]


def _answers(job):
    import s5a_answers as A
    from cids.data.cache import load_case
    cid, h, cache_path, case_path, kept, lr = job
    img, gt = load_case(cache_path); gt = gt > 0; body = img[1] > 0
    lab = np.load(case_path)["lab"]
    rows, seen = [dict(hospital=h, cache_id=cid, arm="expert", dice=1.0, **A.answers(gt, body, lr))], {}
    for arm, ids in kept.items():
        key = tuple(sorted(ids))
        if key not in seen:
            m = np.isin(lab, ids) if ids else np.zeros(lab.shape, bool)
            seen[key] = dict(dice=A.dice(m, gt), **A.answers(m, body, lr))
        rows.append(dict(hospital=h, cache_id=cid, arm=arm, **seen[key]))
    return rows


def step_answers(a, out):
    from s5j_baseline_answers import acceptable
    sub = pd.read_csv(out / "per_patient_subsets.csv")
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    f = out / "measures.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["hospital", "cache_id"])
    done = set(old.hospital) if len(old) else set()
    jobs = []
    for h in sorted(set(sub.hospital) - done):
        paths = {c: p for c, _, p in dev_patients(a, h)}
        for r in sub[sub.hospital == h].itertuples(index=False):
            kept = {n: _ids(getattr(r, f"{n}_subset")) for n in ARMS}
            jobs.append((r.cache_id, h, str(paths[r.cache_id]), str(out / "cases" / h / f"{r.cache_id}.npz"), kept, lr))
    print(f"S5p answers | {len(jobs)} new patients | lr_axis {lr}", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_answers, jobs, chunksize=4)):
            rows += r
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    df.to_csv(f, index=False)
    # in-hospital pipeline on the same patients (S5k: B0_rad on the usual SegResNet's candidates)
    s5k = pd.read_csv(Path(a.s5k).expanduser() / "measures.csv")
    s5k = s5k[s5k.arm == "B0_rad"].assign(arm="inhospital_B0_rad")
    hosp = sub.set_index("cache_id").hospital
    s5k = s5k[s5k.cache_id.isin(hosp.index)].assign(hospital=lambda x: x.cache_id.map(hosp))
    allm = pd.concat([df, s5k[df.columns.intersection(s5k.columns)]], ignore_index=True)
    res, comp = [], []
    for h in sorted(set(df.hospital)) + ["ALL"]:
        d = allm if h == "ALL" else allm[allm.hospital == h]
        e = d[d.arm == "expert"].set_index("cache_id")
        ok = {n: acceptable(d[d.arm == n].set_index("cache_id"), e) for n in ARMS + ["inhospital_B0_rad"]}
        for n, o in ok.items():
            res.append(dict(hospital=h, arm=n, n=len(e), **{q: o[q].mean() for q in QUESTIONS},
                            mean_4=o[CLAIM_Q].mean(axis=1).mean()))
        for n in ("rel20", "loho_B0", "inhospital_B0_rad"):
            dd, ci = paired(ok["loho_B0_rad"][CLAIM_Q].mean(axis=1), ok[n][CLAIM_Q].mean(axis=1))
            comp.append(dict(hospital=h, versus=n, mean4_diff=dd, ci_lo=ci[0], ci_hi=ci[1]))
    R, Cp = pd.DataFrame(res), pd.DataFrame(comp)
    R.to_csv(out / "answers_summary.csv", index=False); Cp.to_csv(out / "answers_comparisons.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nshare of acceptable answers on the unseen hospital (mean_4 = stage, size, volume, lesions):")
    print(R.round(3).to_string(index=False))
    print("\nloho_B0_rad minus each, mean_4 (paired bootstrap):")
    print(Cp.round(4).to_string(index=False))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["parity", "candidates", "jury", "answers"], required=True)
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--n_parity", type=int, default=30)
    ap.add_argument("--lohodev", default=str(ROOT / "outputs" / "lohodev"))
    ap.add_argument("--hospitals", default="")
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits_lohodev.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5k", default=str(ROOT / "outputs" / "s5k_selection_answers"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s5p_loho_pipeline"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "loho_pipeline_rule.json").exists():
        (out / "loho_pipeline_rule.json").write_text(json.dumps(RULE, indent=1))     # frozen before any result
    dict(parity=step_parity, candidates=step_candidates, jury=step_jury, answers=step_answers)[a.step](a, out)


if __name__ == "__main__":
    main()
