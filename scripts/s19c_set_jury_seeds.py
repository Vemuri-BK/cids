"""S19C (DESCRIPTIVE, development data): run-to-run variability of the relational jury (S19A set transformer).

J1 showed that the same S19A recipe, run with a different CPU thread count, changes the decision for 95 of 1,080
SegResNet patients (mean Dice equal, complete misses 51 vs 56). Here the S19A recipe is re-run N times with different
seed sets (run k uses seed + 1000 k; run 0 = the S19A seeds) and the SAME thread count, trained on SegResNet out-of-fold
candidates (cross-fitted, S3k folds, inner-CV threshold), and applied unchanged to the out-of-fold candidates of all
four segmenters (as S19B / B3). The boosted jury (HGB) is deterministic, so its single value is the reference.
No rule: reported as mean, SD, min and max over runs; run 0 vs S19A is printed as a reproducibility check.
Outputs (<out>): runs.csv (run x segmenter: mean Dice, Dice<0.1, Dice<0.5), per_patient.csv, summary.csv
Usage (server, cids env):  python -u scripts/s19c_set_jury_seeds.py --runs 5 --threads 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SEGS = ["segresnet", "nnunet", "resenc", "swin"]


def summarise(runs, ref):
    rows = []
    for s, g in runs.groupby("segmenter"):
        r = dict(segmenter=s, runs=len(g))
        for m in ("mean_dice", "fail01", "fail05"):
            r[f"{m}_mean"], r[f"{m}_sd"] = float(g[m].mean()), float(g[m].std(ddof=1)) if len(g) > 1 else 0.0
            r[f"{m}_min"], r[f"{m}_max"] = float(g[m].min()), float(g[m].max())
        r.update({f"HGB_{k}": v for k, v in ref.get(s, {}).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    import torch
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s5l_feature_groups as L
    import s19a_set_jury as Z
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--nnunet", default=str(O / "s6k_nnunet_oof_jury"))
    ap.add_argument("--resenc", default=str(O / "s6k_resenc_oof_jury"))
    ap.add_argument("--swin", default=str(O / "s20a_swin_oof_jury"))
    ap.add_argument("--s19a", default=str(O / "s19a_set_jury"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(O / "s19c_set_jury_seeds"))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    fb = C["forbidden_features"]
    s3k = Path(a.s3k).expanduser()
    tabs = dict(segresnet=s3k / "train_oof_table.csv", nnunet=Path(a.nnunet).expanduser() / "nnunet_oof_train_table.csv",
                resenc=Path(a.resenc).expanduser() / "nnunet_oof_train_table.csv",
                swin=Path(a.swin).expanduser() / "nnunet_oof_train_table.csv")
    pats = {s: J.load_patients(t, FB, fb) for s, t in tabs.items()}
    seg = pats["segresnet"]
    other = {s: [dict(p, cid=f"{s}|{p['cid']}") for p in pats[s]] for s in SEGS[1:]}
    folds = dict(pd.read_csv(s3k / "folds.csv")[["cache_id", "outer_fold"]].values)
    base = lambda c: c.split("|")[-1]
    # HGB reference (deterministic): S3k / s6k / B3 transfer Dice
    ref = {}
    pp3 = pd.read_csv(s3k / "per_patient.csv"); x = pp3[pp3.split == "train_oof"].B0_rad_dice
    ref["segresnet"] = dict(mean_dice=float(x.mean()), fail01=int((x < 0.1).sum()), fail05=int((x < 0.5).sum()))
    for s, d in (("nnunet", a.nnunet), ("resenc", a.resenc), ("swin", a.swin)):
        pp = pd.read_csv(Path(d).expanduser() / "per_patient.csv"); x = pp[pp.split == "train_oof"].transfer_dice
        ref[s] = dict(mean_dice=float(x.mean()), fail01=int((x < 0.1).sum()), fail05=int((x < 0.5).sum()))
    part = out / "parts"; part.mkdir(exist_ok=True)
    t0 = time.time()
    for k in range(a.runs):
        f_run = part / f"run{k}.csv"
        if f_run.exists():
            continue
        rows = []
        for f in range(C["outer_folds"]):
            seed = C["seed"] + 101 * (f + 1) + 1000 * k
            tr = [p for p in seg if folds[p["cid"]] != f]
            t = Z.choose_threshold(tr, FB, True, seed, C, S)
            tests = {"segresnet": [p for p in seg if folds[p["cid"]] == f],
                     **{s: [p for p in v if folds[base(p["cid"])] == f] for s, v in other.items()}}
            sc = Z.ensemble(tr, [p for v in tests.values() for p in v], FB, True, seed)
            for s, ps in tests.items():
                for p in ps:
                    m = Z.decide(p, sc.get(p["cid"]), t, S.keep_threshold)
                    rows.append(dict(run=k, segmenter=s, cache_id=base(p["cid"]), outer_fold=f, threshold=t,
                                     dice=S.dice_counts(p["tgt"], m)))
        pd.DataFrame(rows).to_csv(f_run, index=False)
        print(f"  run {k} done | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.concat([pd.read_csv(f) for f in sorted(part.glob("run*.csv"))], ignore_index=True)
    df.to_csv(out / "per_patient.csv", index=False)
    runs = df.groupby(["run", "segmenter"]).dice.agg(mean_dice="mean", fail01=lambda v: int((v < 0.1).sum()),
                                                     fail05=lambda v: int((v < 0.5).sum())).reset_index()
    runs.to_csv(out / "runs.csv", index=False)
    sm = summarise(runs, ref)
    sm.to_csv(out / "summary.csv", index=False)
    s19 = pd.read_csv(Path(a.s19a).expanduser() / "per_patient.csv")
    s19 = s19[s19.split == "train_oof"].set_index("cache_id").ST
    r0 = df[(df.run == 0) & (df.segmenter == "segresnet")].set_index("cache_id").dice
    diff = (r0 - s19.reindex(r0.index)).abs()
    flips = df[df.segmenter == "segresnet"].pivot(index="cache_id", columns="run", values="dice")
    unstable = int(((flips.max(1) - flips.min(1)) > 0.1).sum())
    pd.set_option("display.width", 220)
    print(f"\nrun 0 vs S19A (SegResNet): {int((diff > 1e-6).sum())} patients differ (max |dDice| {diff.max():.3f})")
    print(f"SegResNet patients whose Dice changes by > 0.1 across runs: {unstable} of {len(flips)}")
    print("\nper run:\n" + runs.pivot(index="run", columns="segmenter", values="mean_dice").round(4).to_string())
    print(runs.pivot(index="run", columns="segmenter", values="fail01").to_string())
    print("\nsummary (ST over runs vs deterministic HGB):\n" + sm.round(4).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
