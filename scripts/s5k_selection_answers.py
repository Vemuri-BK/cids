"""S5k: does better candidate selection give better clinical answers? CPU only. Development data.

For every patient, the SAME SegResNet candidate map; only the selection rule changes (arms from S5l:
keep_all, largest, rel20, B0, B0_rad, perfect, and the feature-group juries). Each kept set becomes a mask and goes
through the same answer layer (S5a) with the same acceptability thresholds (S5f): mask Dice >= 0.5, stage exact,
size within 5 mm, volume within 20%, lesion count exact, side exact.

Frozen claim (selection_rule.json written before anything is measured)
    E1  radiomics jury (B0_rad) vs jury without radiomics (B0): mean acceptability over stage, size, volume and
        lesions, train out-of-fold (1,080), paired patient bootstrap 95% CI lower bound > 0.
Everything else (other arms, feature groups, val) is reported as descriptive / exploratory. Test never read.

Steps
    measure   subsets + component maps + cache -> answers per arm and patient (parallel)
    grade     acceptability, continuous errors, paired comparisons vs B0_rad
Usage (server)
    python -u scripts/s5k_selection_answers.py --step measure --cache_root ~/data \\
        --subsets ~/CIDS/outputs/s5l_feature_groups/per_patient_subsets.csv
    python -u scripts/s5k_selection_answers.py --step grade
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

from s5j_baseline_answers import DICE_OK, SIZE_TOL_MM, VOL_TOL, acceptable, paired  # noqa: E402  (one definition)
QUESTIONS = ["mask", "stage", "size", "volume", "lesions", "side"]
CLAIM_Q = ["stage", "size", "volume", "lesions"]
MAIN_ARMS = ["keep_all", "largest", "rel20", "B0", "B0_rad", "perfect"]
RULE = dict(E1="B0_rad vs B0: mean acceptability over stage, size, volume, lesions; train OOF; paired patient "
                "bootstrap (n 5000, seed 0) 95% CI lower bound > 0",
            thresholds=dict(mask_dice=DICE_OK, size_mm=SIZE_TOL_MM, volume_rel=VOL_TOL),
            descriptive="other arms, feature-group juries and val are descriptive / exploratory")


def _ids(v):
    return [] if pd.isna(v) or str(v) == "" else [int(float(x)) for x in str(v).split("+")]


def _one(job):
    cid, split, img_path, lab_path, kept_by_arm, lr = job
    from cids.data.cache import load_case
    img, gt = load_case(img_path)
    gt = gt.astype(bool); body = img[1] > 0
    lab = np.load(lab_path)["lab"]
    rows = [dict(split=split, cache_id=cid, arm="expert", dice=1.0, **A.answers(gt, body, lr))]
    seen = {}                                          # many arms keep the same candidates: measure once
    for arm, ids in kept_by_arm.items():
        key = tuple(sorted(ids))
        if key not in seen:
            m = np.isin(lab, ids) if ids else np.zeros(lab.shape, bool)
            seen[key] = dict(dice=A.dice(m, gt), **A.answers(m, body, lr))
        rows.append(dict(split=split, cache_id=cid, arm=arm, **seen[key]))
    return rows


def step_measure(a):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "selection_rule.json").exists():
        (out / "selection_rule.json").write_text(json.dumps(RULE, indent=1))      # frozen before measuring
    sub = pd.read_csv(Path(a.subsets).expanduser())
    if (sub.split == "test").any():
        raise SystemExit("test rows found: refused")
    arms = [c[:-7] for c in sub.columns if c.endswith("_subset")]
    if a.arms:
        arms = [x for x in arms if x in set(a.arms.split(","))]
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    jobs = []
    for split, cache_split, cdir in (("train_oof", "train", a.train_cases), ("val", "val", a.val_cases)):
        cd = Path(cdir).expanduser()
        cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
        q = sub[sub.split == split].set_index("cache_id")
        for cid, path in require_cases(sp, root, cache_split):
            if cid not in q.index:
                continue
            jobs.append((cid, split, path, cd / f"{cid}.npz", {n: _ids(q.loc[cid, f"{n}_subset"]) for n in arms}, lr))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"S5k measure | {len(jobs)} patients x {len(arms)} arms | lr_axis {lr}", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_one, jobs, chunksize=4)):
            rows += r
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "measures.csv", index=False)
    # parity: the B0_rad arm must reproduce S5a's automatic measures
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    au = m5a[m5a["mask"] == "auto"].set_index(["split", "cache_id"])
    me = df[df.arm == "B0_rad"].set_index(["split", "cache_id"])
    common = me.index.intersection(au.index)
    dv = (me.loc[common, "volume_ml"] - au.loc[common, "volume_ml"]).abs().max() if len(common) else np.nan
    dd = (me.loc[common, "diameter_mm"] - au.loc[common, "diameter_mm"]).abs().max() if len(common) else np.nan
    print(f"  parity B0_rad vs S5a auto ({len(common)} patients): max |dvolume| {dv:.6f} ml, max |ddiameter| {dd:.6f} mm")
    print(f"-> {out / 'measures.csv'}")


def grade_split(df, split):
    d = df[df.split == split]
    e = d[d.arm == "expert"].set_index("cache_id")
    arms = [x for x in d.arm.unique() if x != "expert"]
    ok = {n: acceptable(d[d.arm == n].set_index("cache_id"), e) for n in arms}
    tab = pd.DataFrame({n: ok[n].mean() for n in arms}).T
    tab["mean_4"] = tab[CLAIM_Q].mean(axis=1)
    cont = []
    for n in arms:
        m = d[d.arm == n].set_index("cache_id").reindex(e.index)
        cont.append(dict(arm=n, dice=m.dice.mean(), size_mae_mm=(m.diameter_mm - e.diameter_mm).abs().mean(),
                         volume_median_rel_err=(np.abs(m.volume_ml - e.volume_ml) / e.volume_ml).median(),
                         lesions_mean=m.n_lesions.mean(), lesions_expert=e.n_lesions.mean()))
    comp = []
    ref = ok["B0_rad"][CLAIM_Q].mean(axis=1)
    for n in arms:
        if n == "B0_rad":
            continue
        diff, ci = paired(ref, ok[n][CLAIM_Q].mean(axis=1))
        comp.append(dict(split=split, versus=n, B0_rad_minus_arm=diff, ci_lo=ci[0], ci_hi=ci[1]))
    return tab, pd.DataFrame(cont), pd.DataFrame(comp)


def step_grade(a):
    out = Path(a.out).expanduser()
    df = pd.read_csv(out / "measures.csv")
    claims, allc = {}, []
    pd.set_option("display.width", 220)
    for split in ("train_oof", "val"):
        if not (df.split == split).any():
            continue
        tab, cont, comp = grade_split(df, split)
        tab.to_csv(out / f"answers_{split}.csv"); cont.to_csv(out / f"continuous_{split}.csv", index=False)
        allc.append(comp)
        order = [x for x in MAIN_ARMS if x in tab.index] + sorted(x for x in tab.index if x not in MAIN_ARMS)
        print(f"\n{split}: share of acceptable answers (mean_4 = mean of stage, size, volume, lesions)")
        print(tab.loc[order, QUESTIONS + ["mean_4"]].round(3).to_string())
        print("\ncontinuous errors")
        print(cont.set_index("arm").loc[order].round(3).to_string())
        print("\nB0_rad minus each arm, mean_4 (paired bootstrap):")
        print(comp.round(4).to_string(index=False))
        if split == "train_oof":
            r = comp[comp.versus == "B0"].iloc[0]
            claims["E1_B0_rad_vs_B0"] = dict(diff=float(r.B0_rad_minus_arm), ci95=[float(r.ci_lo), float(r.ci_hi)],
                                              holds=bool(r.ci_lo > 0))
    pd.concat(allc).to_csv(out / "comparisons.csv", index=False)
    (out / "claims.json").write_text(json.dumps(claims, indent=1))
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["measure", "grade"], required=True)
    ap.add_argument("--subsets", default=str(ROOT / "outputs" / "s5l_feature_groups" / "per_patient_subsets.csv"))
    ap.add_argument("--arms", default="")
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s5k_selection_answers"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    step_measure(a) if a.step == "measure" else step_grade(a)


if __name__ == "__main__":
    main()
