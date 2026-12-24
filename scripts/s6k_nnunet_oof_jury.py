"""S6k (E3b): the radiomics jury on nnU-Net's OUT-OF-FOLD blobs - transferred vs refitted, vs nnU-Net post-processing.

Questions
    1. Does the plug-in result (E3a, 120 validation patients) hold on the 1,080 training patients?
    2. Does the jury beat nnU-Net's standard post-processing (keep the largest component)?
    3. Does refitting the jury on nnU-Net's own blobs help beyond transferring the SegResNet-trained jury?

Data (CPU; development patients only, official test never read)
    train   nnU-Net out-of-fold softmax: nnU-Net fold k+1 held out S3k outer fold k (make_nnunet_oof_splits.py),
            250 epochs, --npz. Every training patient's probability map comes from the model that never saw it.
            Same candidate / clue code as S6a (orientation checked against nnU-Net's own mask, top 5 blobs,
            7 finder + 15 radiomics + 2 relative clues).
    val     S6a's nnunet1000 table (1000-epoch fold_0 model) - caveat: different training length than train blobs.
Arms on the same patients
    raw (nnU-Net's own mask), keep_all, largest (= nnU-Net 'keep largest component' post-processing on the
    candidate set), rel20, transfer (S3k recipe on SegResNet's out-of-fold blobs), refit (S3k recipe on nnU-Net's
    out-of-fold blobs), perfect (oracle).
    Cross-fitting on train: for S3k outer fold f, both juries are fitted on the OTHER folds' patients
    (seed = config seed + 101 (f + 1), the S3k convention) and applied to fold f. Val: both fitted on all 1,080
    (config seed); the transfer jury must reproduce S6a's validation decisions (parity).
Frozen rules (nnunet_oof_rule.json, written before any candidate is built; paired patient bootstrap 5000, seed 0,
train 1,080)
    R1  transfer vs raw: mean Dice difference, 95% CI lower bound > 0
    R2  transfer vs largest: mean Dice difference, 95% CI lower bound > 0
    R3  refit vs transfer: CI lower bound > 0, OR >= 20% fewer patients with Dice < 0.1 and mean Dice not lower
        than transfer - 0.005
    Descriptive: val arms, Jaccard, failures, components per patient, per hospital.
Usage (server, vlm env)
    python -u scripts/s6k_nnunet_oof_jury.py --step candidates --cache_root ~/data --workers 16
    python -u scripts/s6k_nnunet_oof_jury.py --step jury
B1 (ResEnc-M out-of-fold, 24 Dec): same script, other predictions, validation = S6a resenc1000
    python -u scripts/s6k_nnunet_oof_jury.py --step candidates --cache_root ~/data --workers 16 \
        --nnunet ~/nnunet/results/Dataset501_MAMAMIA3ch/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__3d_fullres \
        --out ~/CIDS/outputs/s6k_resenc_oof_jury
    python -u scripts/s6k_nnunet_oof_jury.py --step jury --val_name resenc1000 --out ~/CIDS/outputs/s6k_resenc_oof_jury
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
import s6a_jury_plugin as A6  # noqa: E402

NNU = "~/nnunet/results/Dataset501_MAMAMIA3ch/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres"
SIMPLE = ["keep_all", "largest", "rel20", "perfect"]
ARMS = ["raw", "keep_all", "largest", "rel20", "transfer", "refit", "perfect"]
RULE = dict(
    R1="train 1,080 (nnU-Net out-of-fold blobs): mean Dice(transfer jury) - mean Dice(raw nnU-Net mask), paired "
       "patient bootstrap (5000, seed 0) 95% CI lower bound > 0",
    R2="train 1,080: mean Dice(transfer) - mean Dice(largest component), CI lower bound > 0",
    R3="train 1,080: refit vs transfer: CI lower bound > 0, OR >= 20% fewer patients with Dice < 0.1 and mean Dice "
       ">= transfer - 0.005",
    cross_fitting="S3k outer folds; both juries fitted on the other folds (seed = config seed + 101 (f + 1)); val: "
                  "fitted on all train (config seed), transfer must reproduce S6a validation decisions",
    caveat="train blobs from 250-epoch out-of-fold nnU-Net models, val blobs from the 1000-epoch fold_0 model",
    data="development patients only; official test never read")


def paired(x, y, B=5000, seed=0):
    return P.paired(x, y, B, seed)


# ----------------------------------------------------------------------------------------------
def step_candidates(a, out):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    f = out / "nnunet_oof_train_table.csv"
    if f.exists():
        print(f"{f.name} exists, skipping"); return
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    paths = dict(require_cases(sp, Path(root), "train"))           # train rows only: test never read
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    if set(paths) != set(folds):
        raise SystemExit(f"folds.csv and the train split differ ({len(set(paths) ^ set(folds))} patients)")
    base = Path(a.nnunet).expanduser()
    jobs, miss = [], []
    for c, p in sorted(paths.items()):
        pdir = base / f"fold_{int(folds[c]) + 1}" / "validation"
        if not ((pdir / f"{c}.npz").exists() and (pdir / f"{c}.nii.gz").exists()):
            miss.append(c)
        jobs.append((c, str(p), str(pdir), str(out / "cases")))
    if miss:
        raise SystemExit(f"{len(miss)} training patients lack out-of-fold <cid>.npz / .nii.gz, e.g. {miss[:3]}")
    (out / "cases").mkdir(parents=True, exist_ok=True)
    rows, rad, raw, t0 = [], [], [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (r, q, w) in enumerate(ex.map(A6._prep, jobs, chunksize=2)):
            rows += r; rad += q; raw.append(w)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    raw = pd.DataFrame(raw); raw["outer_fold"] = raw.cache_id.map(folds)
    raw.to_csv(out / "nnunet_oof_train_raw.csv", index=False)
    P.assemble(rows, rad).to_csv(f, index=False)
    print(f"  axes used: {raw.orientation.value_counts().to_dict()} | max disagreement {raw.disagreement.max():.4f}")
    print(f"  raw nnU-Net out-of-fold mean Dice {raw.raw_dice.mean():.4f} | -> {f}")


# ----------------------------------------------------------------------------------------------
def step_jury(a, out):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    s3k = Path(a.s3k).expanduser(); s6a = Path(a.s6a).expanduser()
    seg = J.load_patients(s3k / "train_oof_table.csv", FB, C["forbidden_features"])
    nnu = J.load_patients(out / "nnunet_oof_train_table.csv", FB, C["forbidden_features"])
    raw_tr = pd.read_csv(out / "nnunet_oof_train_raw.csv").set_index("cache_id").raw_dice
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    rows = []

    def score(split, ps, fitted, raw):
        for p in ps:
            r = dict(split=split, cache_id=p["cid"], hospital=S.collection_of(p["cid"]), K=p["K"],
                     raw_dice=float(raw[p["cid"]]))
            masks = {n: J.decide_threshold(arm, model, p, t) for n, (arm, model, t) in fitted.items()}
            masks.update(L.simple_rules(p))
            for n in ARMS[1:]:
                r[f"{n}_dice"] = S.dice_counts(p["tgt"], masks[n])
                r[f"{n}_kept"] = int(masks[n].sum())
                r[f"{n}_subset"] = S.mask_str(p, masks[n])
            rows.append(r)

    t0 = time.time()
    for f in range(C["outer_folds"]):
        seed = C["seed"] + 101 * (f + 1)
        fitted = {}
        for name, pool in (("transfer", seg), ("refit", nnu)):
            arm, model, t, _ = K.fit_arm(name, FB, [p for p in pool if folds[p["cid"]] != f], C, seed)
            fitted[name] = (arm, model, t)
        score("train_oof", [p for p in nnu if folds[p["cid"]] == f], fitted, raw_tr)
        print(f"  outer fold {f} done | {(time.time() - t0) / 60:.1f} min", flush=True)
    # validation (120): both juries fitted on all training patients
    fitted = {}
    for name, pool in (("transfer", seg), ("refit", nnu)):
        arm, model, t, _ = K.fit_arm(name, FB, pool, C, C["seed"])
        fitted[name] = (arm, model, t)
    val = J.load_patients(s6a / f"{a.val_name}_table.csv", FB, C["forbidden_features"])
    raw_va = pd.read_csv(s6a / f"{a.val_name}_raw.csv").set_index("cache_id").raw_dice
    score("val", val, fitted, raw_va)
    df = pd.DataFrame(rows)
    if not a.no_parity:
        ref = pd.read_csv(s6a / "per_patient_subsets.csv")
        ref = ref[ref.backbone == a.val_name].set_index("cache_id").B0_rad_dice
        v = df[df.split == "val"].set_index("cache_id")
        worst = float((v.transfer_dice - ref.reindex(v.index)).abs().max())
        if not worst <= 1e-6:
            raise SystemExit(f"transfer jury does not reproduce S6a validation decisions (max |dDice| {worst})")
        print(f"parity OK: transfer jury = S6a plug-in jury on validation ({len(v)} patients)")
    df.to_csv(out / "per_patient.csv", index=False)

    summ, comp = [], []
    for split in ("train_oof", "val"):
        for h in ["ALL"] + sorted(df.hospital.unique()):
            d = df[df.split == split] if h == "ALL" else df[(df.split == split) & (df.hospital == h)]
            if d.empty:
                continue
            for n in ARMS:
                x = d[f"{n}_dice"]
                summ.append(dict(split=split, hospital=h, arm=n, n=len(d), dice=x.mean(), median=x.median(),
                                 jaccard=A6.jaccard(x).mean(), lt_0_1=int((x < 0.1).sum()), lt_0_5=int((x < 0.5).sum()),
                                 kept=float(d[f"{n}_kept"].mean()) if f"{n}_kept" in d else np.nan))
            for label, x, y in (("R1 transfer vs raw", "transfer", "raw"), ("R2 transfer vs largest", "transfer", "largest"),
                                ("R3 refit vs transfer", "refit", "transfer"), ("refit vs raw", "refit", "raw"),
                                ("refit vs largest", "refit", "largest")):
                dd, ci = paired(d[f"{x}_dice"], d[f"{y}_dice"])
                comp.append(dict(split=split, hospital=h, comparison=label, n=len(d), diff=dd, ci_lo=ci[0], ci_hi=ci[1]))
    sm, cp = pd.DataFrame(summ), pd.DataFrame(comp)
    sm.to_csv(out / "dice_summary.csv", index=False); cp.to_csv(out / "comparisons.csv", index=False)
    al = cp[(cp.split == "train_oof") & (cp.hospital == "ALL")].set_index("comparison")
    tr = df[df.split == "train_oof"]
    f_ref, f_tr = int((tr.refit_dice < 0.1).sum()), int((tr.transfer_dice < 0.1).sum())
    r3 = al.loc["R3 refit vs transfer"]
    claims = dict(
        R1=dict(diff=float(al.loc["R1 transfer vs raw", "diff"]), ci95=[float(al.loc["R1 transfer vs raw", "ci_lo"]),
                float(al.loc["R1 transfer vs raw", "ci_hi"])], holds=bool(al.loc["R1 transfer vs raw", "ci_lo"] > 0)),
        R2=dict(diff=float(al.loc["R2 transfer vs largest", "diff"]), ci95=[float(al.loc["R2 transfer vs largest", "ci_lo"]),
                float(al.loc["R2 transfer vs largest", "ci_hi"])], holds=bool(al.loc["R2 transfer vs largest", "ci_lo"] > 0)),
        R3=dict(diff=float(r3["diff"]), ci95=[float(r3.ci_lo), float(r3.ci_hi)], fail01_refit=f_ref, fail01_transfer=f_tr,
                route1=bool(r3.ci_lo > 0), route2=bool(f_ref <= 0.8 * f_tr and r3["diff"] >= -0.005)))
    claims["R3"]["holds"] = claims["R3"]["route1"] or claims["R3"]["route2"]
    (out / "claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 220)
    for split in ("train_oof", "val"):
        s = sm[sm.split == split]
        print(f"\n[{split}] mean Dice (rows = arm, columns = hospital):")
        print(s.pivot(index="arm", columns="hospital", values="dice").reindex(ARMS).round(3).to_string())
        print(f"[{split}] Dice < 0.1 / Dice < 0.5 / mean kept blobs (ALL):")
        print(s[s.hospital == "ALL"].set_index("arm")[["lt_0_1", "lt_0_5", "kept", "jaccard"]].reindex(ARMS).round(3).to_string())
    print("\npaired comparisons (ALL):")
    print(cp[cp.hospital == "ALL"].round(4).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["candidates", "jury"], required=True)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--nnunet", default=NNU)
    ap.add_argument("--val_name", default="nnunet1000",
                    help="S6a validation backbone table (nnunet1000; resenc1000 for the ResEnc out-of-fold run, B1)")
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s6a", default=str(ROOT / "outputs" / "s6a_jury_plugin"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6k_nnunet_oof_jury"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no_parity", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "nnunet_oof_rule.json").exists():
        (out / "nnunet_oof_rule.json").write_text(json.dumps(RULE, indent=1))      # frozen before any result
    dict(candidates=step_candidates, jury=step_jury)[a.step](a, out)


if __name__ == "__main__":
    main()
