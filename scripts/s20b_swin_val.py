"""S20B (DESCRIPTIVE, validation 120): SwinUNETR on the validation split as a 3-fold ensemble, plus both juries.

There is no SwinUNETR model trained on all 1,080 training patients, only the 3 out-of-fold models (B3). Here each fold
model predicts the 120 validation patients (s1 --eval_only, copies of the fold checkpoints, the fold folders are not
touched), the 3 probability maps are averaged (nnU-Net-style fold ensemble), and candidates + clues are built with the
same code as for every other segmenter. Juries fitted on all 1,080 training patients, as for the other validation
results (S6a / S19B): boosted jury on SegResNet candidates (transfer), boosted jury on SwinUNETR out-of-fold candidates
(refit), set transformer on SegResNet (ST, S19A recipe). Labelled 'SwinUNETR (3-fold ensemble)'. No rule.
Steps (server)
  1. GPU, once per fold F = 0, 1, 2 (venv cids):
     python -u scripts/s1_train_segresnet.py --arch swinunetr --cache_root ~/data --splits configs/splits.csv \\
         --split_col split --eval_split val --eval_only --save_prob --seed 42 \\
         --out outputs/swin_val/fold$F --resume_from outputs/swin_oof/fold$F/last.pt
  2. CPU:  python -u scripts/s20b_swin_val.py --step ensemble
           python -u scripts/s20b_swin_val.py --step candidates --workers 8
           python -u scripts/s20b_swin_val.py --step jury --threads 8
Outputs (<out>): ensemble/<cid>.npz, cases/, val_table.csv, val_raw.csv, per_patient.csv, summary.csv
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def average(maps):
    """maps: list of uint8 prob arrays (prob x 255). Returns (prob uint8, mask uint8)."""
    p = np.mean([m.astype(np.float32) / 255.0 for m in maps], axis=0)
    return np.round(p * 255).astype(np.uint8), (p > 0.5).astype(np.uint8)


def val_cases(a):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    return dict(require_cases(pd.read_csv(a.splits), Path(root), "val"))     # val rows only: test never read


def step_ensemble(a, out):
    cases = val_cases(a)
    src = Path(a.swin_val).expanduser()
    (out / "ensemble").mkdir(parents=True, exist_ok=True)
    miss = [(c, F) for c in cases for F in range(3) if not (src / f"fold{F}" / "val_pred" / f"{c}.npz").exists()]
    if miss:
        raise SystemExit(f"{len(miss)} fold predictions missing, e.g. {miss[:3]} (run step 1 for every fold)")
    for c in sorted(cases):
        maps = [np.load(src / f"fold{F}" / "val_pred" / f"{c}.npz")["prob"] for F in range(3)]
        prob, mask = average(maps)
        np.savez_compressed(out / "ensemble" / f"{c}.npz", prob=prob, mask=mask)
    print(f"ensemble of 3 fold models written for {len(cases)} validation patients -> {out / 'ensemble'}")


def step_candidates(a, out):
    import s5p_loho_pipeline as P
    import s20a_swin_oof_jury as W
    cases = val_cases(a)
    (out / "cases").mkdir(exist_ok=True)
    jobs = [(c, str(p), str(out / "ensemble" / f"{c}.npz"), str(out / "cases" / f"{c}.npz")) for c, p in sorted(cases.items())]
    rows, rad, raw = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for r, q, w in ex.map(W._job, jobs, chunksize=2):
            rows += r; rad += q; raw.append(w)
    raw = pd.DataFrame(raw); raw.to_csv(out / "val_raw.csv", index=False)
    P.assemble(rows, rad).to_csv(out / "val_table.csv", index=False)
    print(f"SwinUNETR (3-fold ensemble) raw validation mean Dice {raw.raw_dice.mean():.4f} | -> {out / 'val_table.csv'}")


def step_jury(a, out):
    import torch
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    import s19a_set_jury as Z
    torch.set_num_threads(a.threads)
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    fb = C["forbidden_features"]
    seg = J.load_patients(Path(a.s3k).expanduser() / "train_oof_table.csv", FB, fb)
    swn = J.load_patients(Path(a.swin_oof_jury).expanduser() / "nnunet_oof_train_table.csv", FB, fb)
    val = J.load_patients(out / "val_table.csv", FB, fb)
    raw = pd.read_csv(out / "val_raw.csv").set_index("cache_id").raw_dice
    fitted = {}
    for name, pool in (("transfer", seg), ("refit", swn)):
        arm, model, t, _ = K.fit_arm(name, FB, pool, C, C["seed"])
        fitted[name] = (arm, model, t)
    t_st = Z.choose_threshold(seg, FB, True, C["seed"], C, S)
    sc = Z.ensemble(seg, val, FB, True, C["seed"])
    rows = []
    for p in val:
        r = dict(cache_id=p["cid"], hospital=S.collection_of(p["cid"]), raw_dice=float(raw[p["cid"]]))
        masks = {n: J.decide_threshold(arm, model, p, t) for n, (arm, model, t) in fitted.items()}
        masks.update(L.simple_rules(p))
        masks["ST"] = Z.decide(p, sc.get(p["cid"]), t_st, S.keep_threshold)
        for n, m in masks.items():
            r[f"{n}_dice"] = S.dice_counts(p["tgt"], m)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_patient.csv", index=False)
    arms = ["raw", "keep_all", "largest", "rel20", "transfer", "refit", "ST", "perfect"]
    sm = pd.DataFrame([dict(arm=n, mean_dice=df[f"{n}_dice"].mean(), fail01=int((df[f"{n}_dice"] < 0.1).sum()),
                            fail05=int((df[f"{n}_dice"] < 0.5).sum())) for n in arms])
    sm.to_csv(out / "summary.csv", index=False)
    print(f"SwinUNETR (3-fold ensemble), validation {len(df)} patients | ST threshold {t_st}")
    print(sm.round(4).to_string(index=False))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--step", choices=["ensemble", "candidates", "jury"], required=True)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--swin_val", default=str(O / "swin_val"))
    ap.add_argument("--swin_oof_jury", default=str(O / "s20a_swin_oof_jury"))
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(O / "s20b_swin_val"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(ensemble=step_ensemble, candidates=step_candidates, jury=step_jury)[a.step](a, out)


if __name__ == "__main__":
    main()
