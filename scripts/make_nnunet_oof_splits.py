"""E3b step 1: out-of-fold nnU-Net folds on the 1,080 training patients, matching the jury's outer folds.

The jury is trained on OUT-OF-FOLD candidates (each training patient's blobs come from a model that never saw it).
To retrain the jury on nnU-Net blobs we need the same for nnU-Net: 5 extra nnU-Net folds whose held-out parts are
exactly the S3k outer folds (outputs/s3k_radiomics/folds.csv), so jury folds and nnU-Net folds never cross.

splits_final.json (nnUNet_preprocessed/Dataset501_MAMAMIA3ch/) keeps fold 0 unchanged (train 1,080 / val 120, used
by the existing 1000-epoch nnU-Net and ResEnc) and gets folds 1..5 appended:
    fold k+1   val = S3k outer fold k (about 216 training patients)   train = the other ~864 training patients
Our 120 validation patients and the 306 test patients are in NO training list of folds 1..5.
The original file is copied aside first (splits_final.json.before_oof_<time>), never overwritten without a copy.

Usage (server, nnunet env, after `source ~/nnunet/env.sh`)
    python scripts/make_nnunet_oof_splits.py --check        (prints what it would write)
    python scripts/make_nnunet_oof_splits.py --write
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def build(splits, folds, sp):
    f0 = splits[0]
    train = set(sp[sp.split == "train"].cache_id); val = set(sp[sp.split == "val"].cache_id)
    test = set(sp[sp.split == "test"].cache_id)
    if set(f0["train"]) != train or set(f0["val"]) != val:
        raise SystemExit("fold 0 of splits_final.json is not train 1,080 / val 120 of configs/splits.csv: refused")
    if set(folds.cache_id) != train:
        raise SystemExit("folds.csv does not cover exactly the training patients: refused")
    new = [f0]
    for k in sorted(folds.outer_fold.unique()):
        held = sorted(folds[folds.outer_fold == k].cache_id)
        rest = sorted(train - set(held))
        if (set(held) | set(rest)) & (val | test):
            raise SystemExit("validation or test patient in an out-of-fold split: refused")
        new.append(dict(train=rest, val=held))
    return new


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true"); g.add_argument("--write", action="store_true")
    ap.add_argument("--preprocessed", default=os.environ.get("nnUNet_preprocessed", ""))
    ap.add_argument("--dataset", default="Dataset501_MAMAMIA3ch")
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    a = ap.parse_args(argv)
    if not a.preprocessed:
        raise SystemExit("nnUNet_preprocessed is not set: source ~/nnunet/env.sh first")
    f = Path(a.preprocessed).expanduser() / a.dataset / "splits_final.json"
    splits = json.loads(f.read_text())
    folds = pd.read_csv(Path(a.folds).expanduser())
    new = build(splits, folds, pd.read_csv(a.splits))
    if len(splits) > 1:
        if splits == new:
            print(f"{f} already has the {len(new) - 1} out-of-fold splits: nothing to do"); return
        raise SystemExit(f"{f} already has {len(splits)} folds that differ from the planned ones: refused")
    for i, s in enumerate(new):
        print(f"fold {i}: train {len(s['train'])} | val {len(s['val'])}" + ("  (unchanged)" if i == 0 else ""))
    if a.write:
        bak = f.with_name(f"splits_final.json.before_oof_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(f, bak)
        tmp = f.with_name("splits_final.json.partial"); tmp.write_text(json.dumps(new, indent=1)); tmp.replace(f)
        print(f"written {f} (copy of the original: {bak.name})")


if __name__ == "__main__":
    main()
