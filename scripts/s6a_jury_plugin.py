"""S6a (E3a): the radiomics jury as a PLUG-IN on other segmenters (nnU-Net, ResEnc). CPU, validation only.

Question (novelty claim C2, model-agnostic selection): the jury was trained only on SegResNet's candidates. Applied
UNCHANGED to the blobs of another segmenter, does it remove that segmenter's false blobs and improve its masks
and answers?

Pipeline for each backbone (no retraining of anything)
    probability  tumour channel of nnU-Net's validation softmax (<cid>.npz, saved with --npz), put on the cache
                 grid (axes checked against the backbone's own <cid>.nii.gz mask: must agree on >= 99% of voxels)
    candidates   P > 0.5, 26-connected, >= 100 voxels, top 5 by size        (= s5p / s3a, same code)
    clues        7 finder + 15 radiomics + 2 relative                         (= s5p / S3k, same code)
    jury         the S3k validation jury: fitted on the 1,080 train-OOF SegResNet candidate tables with the config
                 seed, threshold from its inner folds (refitted here; --step jury first checks that the refit
                 reproduces S3k's validation decisions exactly)
Arms: raw (the backbone's own mask), keep_all, largest, rel20, B0 (jury without radiomics), B0_rad (ours),
perfect (oracle). Reference: our SegResNet pipeline on the same patients (S3k val B0_rad).

Frozen claims (plugin_rule.json written before any candidate is built; paired patient bootstrap n 5000, seed 0)
    M1  nnunet1000: mean Dice(B0_rad) - mean Dice(raw), 95% CI lower bound > 0
    M2  resenc1000: the same
    M3  each backbone: lesion-count acceptability (exact count) B0_rad - raw, CI lower bound > 0
    M4  descriptive: B0_rad vs rel20 / vs B0; Jaccard; failures; answers; All-Fields-Correct report rate
Test split: never read (only the 'val' rows of the split file are used).

Steps (vlm env)
    python -u scripts/s6a_jury_plugin.py --step candidates --name nnunet1000 --cache_root ~/data --pred_dir \\
        ~/nnunet/results/Dataset501_MAMAMIA3ch/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/validation
    python -u scripts/s6a_jury_plugin.py --step candidates --name resenc1000 --cache_root ~/data --pred_dir <ResEnc>/fold_0/validation
    python -u scripts/s6a_jury_plugin.py --step jury                       (prints 'jury parity OK' first)
    python -u scripts/s6a_jury_plugin.py --step answers --cache_root ~/data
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

import s5p_loho_pipeline as P  # noqa: E402

ARMS = ["keep_all", "largest", "rel20", "B0", "B0_rad", "perfect"]
QUESTIONS = ["mask", "stage", "size", "volume", "lesions", "side"]
CLAIM_Q = ["stage", "size", "volume", "lesions"]
REPORT_Q = ["side", "lesions", "size", "volume", "stage"]          # All-Fields-Correct report
PRIMARY = {"nnunet1000": "M1", "resenc1000": "M2"}
RULE = dict(
    question="radiomics jury trained on SegResNet candidates (S3k validation jury), applied unchanged to the blobs "
             "of another segmenter",
    data="validation split only (120 patients); test never read",
    pipeline="backbone tumour probability -> components(P>0.5, 26-connected, >=100 vox, top 5) -> 7 finder + 15 "
             "radiomics + 2 relative clues (s5p code) -> S3k validation jury (train OOF tables, config seed)",
    M1="nnunet1000: mean Dice(B0_rad) - mean Dice(raw backbone mask), paired patient bootstrap (5000, seed 0) "
       "95% CI lower bound > 0",
    M2="resenc1000: the same",
    M3="each backbone: lesion-count acceptability B0_rad - raw, CI lower bound > 0",
    M4="descriptive: B0_rad vs rel20 and vs B0; Jaccard; failures; answers; All-Fields-Correct report rate "
       "(side, lesions, size within 5 mm, volume within 20%, exact stage all acceptable)")


# ----------------------------------------------------------------------------------------------
# probability maps
# ----------------------------------------------------------------------------------------------
def load_nii(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).dataobj)


def orient(p, ref):
    """Put a backbone probability map on the cache grid. nnU-Net's SimpleITK reader reverses the axes of the
    NIfTI written from the cache, so try both orders and keep the one that matches the backbone's own mask."""
    opts = []
    for name, q in (("as_is", p), ("reversed", np.transpose(p, (2, 1, 0)))):
        if q.shape == ref.shape:
            m = q > 0.5
            dis = float((m != ref).sum() / max(int((m | ref).sum()), 1))
            opts.append((dis, name, q))
    if not opts:
        raise SystemExit(f"probability map {p.shape} fits neither order of the mask {ref.shape}")
    dis, name, q = min(opts, key=lambda x: x[0])
    if dis > 0.01:
        raise SystemExit(f"probability map disagrees with the backbone mask on {dis:.1%} of foreground voxels")
    return np.ascontiguousarray(q, dtype=np.float32), name, dis


def tumour_prob(npz_path):
    d = np.load(npz_path)
    key = "probabilities" if "probabilities" in d.files else ("softmax" if "softmax" in d.files else None)
    if key is None:
        raise SystemExit(f"{npz_path}: no 'probabilities' array (train/predict nnU-Net with --npz)")
    pr = d[key]
    return pr[1] if pr.ndim == 4 else pr


def _prep(job):
    import s5a_answers as A
    from cids.data.cache import load_case
    cid, cache_path, pred_dir, cdir = job
    _, gt = load_case(cache_path); gt = gt > 0
    nii = load_nii(Path(pred_dir) / f"{cid}.nii.gz") > 0
    if nii.shape != gt.shape:
        raise SystemExit(f"{cid}: backbone mask {nii.shape} vs cache {gt.shape}")
    p, how, dis = orient(tumour_prob(Path(pred_dir) / f"{cid}.npz"), nii)
    prob_path = Path(cdir) / f"{cid}_prob.npz"
    np.savez_compressed(prob_path, prob=np.round(np.clip(p, 0, 1) * 255).astype(np.uint8))
    rows, rad = P._case((cid, str(cache_path), str(prob_path), str(Path(cdir) / f"{cid}.npz")))
    raw = dict(cache_id=cid, raw_dice=P_dice(nii, gt), raw_vox=int(nii.sum()), orientation=how, disagreement=dis)
    return rows, rad, raw


def P_dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def val_paths(a):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    return dict(require_cases(sp, Path(root), "val"))            # only the 'val' rows: test never read


def step_candidates(a, out):
    if not a.name or not a.pred_dir:
        raise SystemExit("--name and --pred_dir are required for --step candidates")
    f = out / f"{a.name}_table.csv"
    if f.exists():
        print(f"{f.name} exists, skipping"); return
    pdir = Path(a.pred_dir).expanduser()
    paths = val_paths(a)
    miss = [c for c in paths if not ((pdir / f"{c}.npz").exists() and (pdir / f"{c}.nii.gz").exists())]
    if miss:
        raise SystemExit(f"{len(miss)} of {len(paths)} validation patients lack <cid>.npz / .nii.gz in {pdir}, "
                         f"e.g. {miss[:3]}")
    cdir = out / "cases" / a.name; cdir.mkdir(parents=True, exist_ok=True)
    jobs = [(c, str(p), str(pdir), str(cdir)) for c, p in sorted(paths.items())]
    rows, rad, raw, t0 = [], [], [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (r, q, w) in enumerate(ex.map(_prep, jobs, chunksize=2)):
            rows += r; rad += q; raw.append(w)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"  {a.name}: {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    raw = pd.DataFrame(raw)
    raw.to_csv(out / f"{a.name}_raw.csv", index=False)
    P.assemble(rows, rad).to_csv(f, index=False)
    print(f"  axes used: {raw.orientation.value_counts().to_dict()} | max disagreement {raw.disagreement.max():.4f}")
    print(f"  raw {a.name} mean Dice {raw.raw_dice.mean():.4f} | -> {f}")


# ----------------------------------------------------------------------------------------------
# jury
# ----------------------------------------------------------------------------------------------
def fit_val_jury(a):
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    C = json.loads(Path(a.config).read_text())
    FA, FB, _ = L.arms_features(C)
    s3k = Path(a.s3k).expanduser()
    train = J.load_patients(s3k / "train_oof_table.csv", FB, C["forbidden_features"])
    fitted = {}
    for n, cols in (("B0", FA), ("B0_rad", FB)):
        arm, model, t, _ = K.fit_arm(n, cols, train, C, C["seed"])
        fitted[n] = (arm, model, t)
    return C, FB, fitted


def check_parity(a, C, FB, fitted):
    """The refitted jury must reproduce S3k's validation decisions (same data, recipe and seed)."""
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    s3k = Path(a.s3k).expanduser()
    val = J.load_patients(s3k / "val_table.csv", FB, C["forbidden_features"])
    ref = pd.read_csv(s3k / "per_patient.csv")
    ref = ref[ref.split == "val"].set_index("cache_id")
    worst = 0.0
    for n, (arm, model, t) in fitted.items():
        d = np.array([S.dice_counts(p["tgt"], J.decide_threshold(arm, model, p, t)) for p in val])
        r = ref.loc[[p["cid"] for p in val], f"{n}_dice"].to_numpy(float)
        worst = max(worst, float(np.abs(d - r).max()))
    if worst > 1e-6:
        raise SystemExit(f"jury parity failed: refitted jury differs from S3k on validation (max |dDice| {worst})")
    print(f"jury parity OK: refitted jury reproduces S3k validation decisions ({len(val)} patients)")


def paired(x, y, B=5000, seed=0):
    return P.paired(x, y, B, seed)


def jaccard(d):
    d = np.asarray(d, float)
    return d / (2 - d)


def step_jury(a, out):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s5l_feature_groups as L
    C, FB, fitted = fit_val_jury(a)
    if not a.no_parity:
        check_parity(a, C, FB, fitted)
    names = sorted(f.name[: -len("_table.csv")] for f in out.glob("*_table.csv"))
    if not names:
        raise SystemExit("no candidate tables: run --step candidates first")
    ref = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    ref = ref[ref.split == "val"].set_index("cache_id").B0_rad_dice
    rows = []
    for name in names:
        pats = J.load_patients(out / f"{name}_table.csv", FB, C["forbidden_features"])
        raw = pd.read_csv(out / f"{name}_raw.csv").set_index("cache_id").raw_dice
        for p in pats:
            r = dict(backbone=name, cache_id=p["cid"], K=p["K"], raw_dice=float(raw[p["cid"]]),
                     segresnet_B0_rad_dice=float(ref[p["cid"]]) if p["cid"] in ref.index else np.nan)
            masks = {n: J.decide_threshold(*fitted[n][:2], p, fitted[n][2]) for n in fitted}
            masks.update(L.simple_rules(p))
            for n in ARMS:
                r[f"{n}_dice"], r[f"{n}_subset"] = S.dice_counts(p["tgt"], masks[n]), S.mask_str(p, masks[n])
            rows.append(r)
        print(f"  {name}: {len(pats)} patients", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_patient_subsets.csv", index=False)

    arms = ["raw"] + ARMS + ["segresnet_B0_rad"]
    summ, comp = [], []
    for name in names:
        d = df[df.backbone == name]
        for n in arms:
            x = d[f"{n}_dice"].dropna()
            summ.append(dict(backbone=name, arm=n, n=len(x), dice=x.mean(), median=x.median(),
                             jaccard=jaccard(x).mean(), lt_0_1=int((x < 0.1).sum()), lt_0_5=int((x < 0.5).sum())))
        for label, x, y in (("B0_rad vs raw", "B0_rad", "raw"), ("B0_rad vs rel20", "B0_rad", "rel20"),
                            ("B0_rad vs B0 (radiomics)", "B0_rad", "B0"), ("keep_all vs raw", "keep_all", "raw")):
            dd, ci = paired(d[f"{x}_dice"], d[f"{y}_dice"])
            comp.append(dict(backbone=name, comparison=label, n=len(d), diff=dd, ci_lo=ci[0], ci_hi=ci[1]))
    sm, cp = pd.DataFrame(summ), pd.DataFrame(comp)
    sm.to_csv(out / "dice_summary.csv", index=False); cp.to_csv(out / "comparisons.csv", index=False)
    claims = {}
    for name in names:
        c = cp[(cp.backbone == name) & (cp.comparison == "B0_rad vs raw")].iloc[0]
        claims[f"{PRIMARY.get(name, 'descriptive')}_{name}_dice"] = dict(
            diff=float(c["diff"]), ci95=[float(c.ci_lo), float(c.ci_hi)], holds=bool(c.ci_lo > 0))
    (out / "claims_dice.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 200)
    print("\nmean Dice on validation (rows = arm, columns = backbone):")
    print(sm.pivot(index="arm", columns="backbone", values="dice").reindex(arms).round(3).to_string())
    print("\nmean Jaccard:")
    print(sm.pivot(index="arm", columns="backbone", values="jaccard").reindex(arms).round(3).to_string())
    print("\nfailures Dice < 0.1 / < 0.5:")
    print(sm.pivot(index="arm", columns="backbone", values="lt_0_1").reindex(arms).to_string())
    print(sm.pivot(index="arm", columns="backbone", values="lt_0_5").reindex(arms).to_string())
    print("\npaired comparisons:")
    print(cp.round(4).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))


# ----------------------------------------------------------------------------------------------
# answers
# ----------------------------------------------------------------------------------------------
def _answers(job):
    import s5a_answers as A
    from cids.data.cache import load_case
    cid, name, cache_path, case_path, kept, lr, nii_path = job
    rows = P._answers((cid, name, cache_path, case_path, kept, lr))
    img, gt = load_case(cache_path)
    m = load_nii(nii_path) > 0
    rows.append(dict(hospital=name, cache_id=cid, arm="raw", dice=A.dice(m, gt > 0), **A.answers(m, img[1] > 0, lr)))
    return rows


def step_answers(a, out):
    from s5j_baseline_answers import acceptable
    sub = pd.read_csv(out / "per_patient_subsets.csv")
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    paths = val_paths(a)
    pdirs = json.loads((out / "pred_dirs.json").read_text())
    jobs = []
    for r in sub.itertuples(index=False):
        kept = {n: P._ids(getattr(r, f"{n}_subset")) for n in ARMS}
        jobs.append((r.cache_id, r.backbone, str(paths[r.cache_id]),
                     str(out / "cases" / r.backbone / f"{r.cache_id}.npz"), kept, lr,
                     str(Path(pdirs[r.backbone]) / f"{r.cache_id}.nii.gz")))
    print(f"S6a answers | {len(jobs)} patient-backbone pairs | lr_axis {lr}", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(_answers, jobs, chunksize=2):
            rows += r
    df = pd.DataFrame(rows).rename(columns={"hospital": "backbone"})
    df.to_csv(out / "measures.csv", index=False)

    # our SegResNet pipeline on the same validation patients (S5a 'auto' rows), as a reference
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    m5a = m5a[(m5a.split == "val") & (m5a["mask"] == "auto")].set_index("cache_id")
    res, comp = [], []
    for name in sorted(df.backbone.unique()):
        d = df[df.backbone == name]
        e = d[d.arm == "expert"].set_index("cache_id")
        ok = {n: acceptable(d[d.arm == n].set_index("cache_id"), e) for n in ["raw"] + ARMS}
        meas = {n: d[d.arm == n].set_index("cache_id").reindex(e.index) for n in ["raw"] + ARMS}
        if set(e.index) <= set(m5a.index):
            ok["segresnet_pipeline"] = acceptable(m5a, e)
            meas["segresnet_pipeline"] = m5a.reindex(e.index)
        for n, o in ok.items():
            m = meas[n]
            res.append(dict(backbone=name, arm=n, n=len(e), **{q: o[q].mean() for q in QUESTIONS},
                            mean_4=o[CLAIM_Q].mean(axis=1).mean(), all_fields=o[REPORT_Q].min(axis=1).mean(),
                            lesions_per_patient=m.n_lesions.mean(), expert_lesions_per_patient=e.n_lesions.mean(),
                            size_mae_mm=(m.diameter_mm - e.diameter_mm).abs().mean()))
        for label, f in (("lesions", lambda o: o["lesions"]), ("all_fields", lambda o: o[REPORT_Q].min(axis=1)),
                         ("mean_4", lambda o: o[CLAIM_Q].mean(axis=1))):
            for y in ("raw", "rel20"):
                dd, ci = paired(f(ok["B0_rad"]), f(ok[y]))
                comp.append(dict(backbone=name, measure=label, versus=y, diff=dd, ci_lo=ci[0], ci_hi=ci[1]))
    R, Cp = pd.DataFrame(res), pd.DataFrame(comp)
    R.to_csv(out / "answers_summary.csv", index=False); Cp.to_csv(out / "answers_comparisons.csv", index=False)
    claims = {}
    for name in sorted(df.backbone.unique()):
        c = Cp[(Cp.backbone == name) & (Cp.measure == "lesions") & (Cp.versus == "raw")].iloc[0]
        claims[f"M3_{name}_lesions"] = dict(diff=float(c["diff"]), ci95=[float(c.ci_lo), float(c.ci_hi)],
                                            holds=bool(c.ci_lo > 0))
    (out / "claims_answers.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 220)
    print("\nacceptable answers on validation (mean_4 = stage, size, volume, lesions; all_fields = report):")
    print(R.round(3).to_string(index=False))
    print("\nB0_rad minus each (paired bootstrap):")
    print(Cp.round(4).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["candidates", "jury", "answers"], required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--pred_dir", default="")
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6a_jury_plugin"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no_parity", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "plugin_rule.json").exists():
        (out / "plugin_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any result
    if a.step == "candidates" and a.name and a.pred_dir:
        f = out / "pred_dirs.json"
        pd_ = json.loads(f.read_text()) if f.exists() else {}
        pd_[a.name] = str(Path(a.pred_dir).expanduser()); f.write_text(json.dumps(pd_, indent=1))
    dict(candidates=step_candidates, jury=step_jury, answers=step_answers)[a.step](a, out)


if __name__ == "__main__":
    main()
