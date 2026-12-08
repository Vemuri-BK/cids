"""S5j: masks -> answers for a baseline segmenter (e.g. nnU-Net), compared with our automatic cascade. CPU only.

Gap #6: do the answer-level findings depend on our finder? Same answer layer (S5a), same acceptability
thresholds (S5f: mask Dice >= 0.5, stage exact, size within 5 mm, volume within 20%), same patients.
Development data only (val); --split test is refused here (the frozen test run is a separate, approved step).

Steps
  measure  baseline predictions (<cid>.nii.gz on the cache grid, as written by nnunet_baseline.py) -> answers
           (volume, diameter, T-stage, lesions, side, Dice) -> measures_<name>.csv
  grade    acceptability per question: baseline vs our automatic mask (S5a 'auto' rows), paired patient
           bootstrap (n 5000, seed 0), plus continuous errors (size MAE mm, volume median relative error)
           and the T-stage confusion table. DESCRIPTIVE (no pre-registered claim).

Usage (server)
  python scripts/s5j_baseline_answers.py --step measure --name nnunet1000 --cache_root ~/data \\
      --pred_dir ~/nnunet/results/Dataset501_MAMAMIA3ch/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/validation
  python scripts/s5j_baseline_answers.py --step grade --name nnunet1000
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

SIZE_TOL_MM, VOL_TOL, DICE_OK = 5.0, 0.20, 0.5          # identical to S5f
QUESTIONS = ["mask", "stage", "size", "volume", "lesions", "side"]


def load_nii(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).dataobj)


def acceptable(m, e):
    """Per-patient acceptability of measures `m` against expert measures `e` (both indexed by cache_id)."""
    m = m.reindex(e.index)
    vol_ok = (np.abs(m.volume_ml - e.volume_ml) / np.maximum(e.volume_ml, 1e-6)) <= VOL_TOL
    return pd.DataFrame(dict(
        mask=m.dice >= DICE_OK, stage=m.t_stage == e.t_stage,
        size=(m.diameter_mm - e.diameter_mm).abs() <= SIZE_TOL_MM, volume=vol_ok,
        lesions=m.n_lesions == e.n_lesions, side=m.side == e.side), index=e.index).astype(float)


def paired(x, y, B=5000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def step_measure(a):
    from cids.data.cache import load_case
    from cids.provenance import require_cases
    if a.split == "test":
        raise SystemExit("test refused: the frozen test run is a separate, approved step")
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    geo = json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())
    lr = int(geo["lr_axis"])
    sp = pd.read_csv(a.splits)
    paths = dict(require_cases(sp, Path(a.cache_root).expanduser(), a.split))
    pdir = Path(a.pred_dir).expanduser()
    rows = []
    for k, (cid, p) in enumerate(sorted(paths.items())):
        f = pdir / f"{cid}.nii.gz"
        if not f.exists():
            raise SystemExit(f"missing prediction {f}")
        img, gt = load_case(p)
        pred = load_nii(f) > 0
        if pred.shape != gt.shape:
            raise SystemExit(f"{cid}: prediction {pred.shape} vs cache {gt.shape}")
        rows.append(dict(split="val" if a.split == "val" else a.split, cache_id=cid, mask=a.name,
                         dice=A.dice(pred, gt > 0), **A.answers(pred, img[1] > 0, lr)))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(paths)}")
    df = pd.DataFrame(rows)
    df.to_csv(out / f"measures_{a.name}.csv", index=False)
    print(f"-> {out / f'measures_{a.name}.csv'} ({len(df)} patients, lr_axis {lr})")


def step_grade(a):
    out = Path(a.out).expanduser()
    base = pd.read_csv(out / f"measures_{a.name}.csv").set_index("cache_id")
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    m5a = m5a[m5a.split == "val"]
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id").reindex(base.index)
    au = m5a[m5a["mask"] == "auto"].set_index("cache_id").reindex(base.index)
    if e.volume_ml.isna().any() or au.volume_ml.isna().any():
        raise SystemExit("S5a val measures do not cover all baseline patients")
    ok_b, ok_a = acceptable(base, e), acceptable(au, e)
    rows = []
    for q in QUESTIONS:
        d, ci = paired(ok_b[q], ok_a[q])
        rows.append(dict(question=q, ours_auto=ok_a[q].mean(), **{a.name: ok_b[q].mean()}, diff=d, ci_lo=ci[0], ci_hi=ci[1]))
    tab = pd.DataFrame(rows)
    cont = pd.DataFrame(dict(
        mask=["ours_auto", a.name],
        dice_mean=[au.dice.mean(), base.dice.mean()],
        size_mae_mm=[(au.diameter_mm - e.diameter_mm).abs().mean(), (base.diameter_mm - e.diameter_mm).abs().mean()],
        volume_median_rel_err=[(np.abs(au.volume_ml - e.volume_ml) / e.volume_ml).median(),
                               (np.abs(base.volume_ml - e.volume_ml) / e.volume_ml).median()],
        lesions_mean=[au.n_lesions.mean(), base.n_lesions.mean()], lesions_expert_mean=[e.n_lesions.mean()] * 2))
    conf = {n: pd.crosstab(e.t_stage, m.t_stage, rownames=["expert"], colnames=[n])
            for n, m in (("ours_auto", au), (a.name, base))}
    tab.to_csv(out / f"answers_{a.name}_vs_ours.csv", index=False)
    cont.to_csv(out / f"continuous_{a.name}_vs_ours.csv", index=False)
    (out / f"summary_{a.name}.json").write_text(json.dumps(dict(
        status="DESCRIPTIVE (no pre-registered claim); val only", n=len(base),
        thresholds=dict(mask=DICE_OK, size_mm=SIZE_TOL_MM, volume_rel=VOL_TOL)), indent=1))
    pd.set_option("display.width", 200)
    print(f"val ({len(base)} patients): acceptable answers, {a.name} vs our automatic cascade (paired bootstrap)")
    print(tab.round(3).to_string(index=False))
    print("\ncontinuous errors"); print(cont.round(3).to_string(index=False))
    for n, c in conf.items():
        print(f"\nT-stage confusion, {n}:"); print(c.to_string())
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["measure", "grade"], required=True)
    ap.add_argument("--name", default="nnunet1000")
    ap.add_argument("--split", default="val")
    ap.add_argument("--pred_dir")
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s5j_baseline_answers"))
    a = ap.parse_args(argv)
    step_measure(a) if a.step == "measure" else step_grade(a)


if __name__ == "__main__":
    main()
