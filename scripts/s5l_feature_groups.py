"""S5l: which selection rule, and which radiomics feature groups, does the jury need? CPU only. Development data.

Refits the binary jury (exactly the S3k recipe: HistGradientBoosting, config grid and threshold chosen in inner
folds, outer folds = S3k folds.csv, the same seeds) with different feature sets, and adds the simple selection
rules. Output: one table of kept candidates per arm and patient, for S5k (answers) and a Dice summary here.

Arms (all on the same S3k candidate tables)
    keep_all      every candidate
    largest       the largest candidate only
    rel20         candidates >= 20% of the largest (the simple size rule of the slides / S3j)
    B0            jury, 7 SegResNet clues                      (must reproduce S3k B0 exactly)
    B0_rad        jury, all 24 clues                           (must reproduce S3k B0_rad exactly)
    plus_<g>      jury, 7 SegResNet clues + group g only
    minus_<g>     jury, all 24 clues without group g
    perfect       candidates that touch the expert tumour (upper bound; uses the expert mask)
    groups g: shape (5), contrast (5), texture (4), position (1), relative (2)

EXPLORATORY (feature groups; no pre-registered claim). Decided on train out-of-fold (1,080); val reported.
Test never read.

Usage (server)
    python -u scripts/s5l_feature_groups.py --s3k ~/CIDS/outputs/s3k_radiomics --out ~/CIDS/outputs/s5l_feature_groups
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
import s3i_subset_jury as S  # noqa: E402
import s3j_selection_tradeoff as J  # noqa: E402
import s3k_radiomics_matched as K  # noqa: E402
from cids.radiomics import RAD_CONTRAST, RAD_POS, RAD_SHAPE, RAD_TEXTURE  # noqa: E402

GROUPS = dict(shape=list(RAD_SHAPE), contrast=list(RAD_CONTRAST), texture=list(RAD_TEXTURE),
              position=list(RAD_POS), relative=list(K.REL2))
NOTE = dict(status="EXPLORATORY feature-group ablation; same recipe, folds and seeds as S3k",
            groups={g: c for g, c in GROUPS.items()},
            simple_rules=dict(keep_all="all candidates", largest="largest candidate only",
                              rel20="candidates >= 20% of the largest", perfect="candidates touching the expert mask"),
            parity="B0 and B0_rad must reproduce S3k per_patient Dice exactly (else the run stops)")


def arms_features(C):
    FA = list(C["finder_features"])
    FB = FA + [c for g in GROUPS.values() for c in g]
    arms = {"B0": FA, "B0_rad": FB}
    for g, cols in GROUPS.items():
        arms[f"plus_{g}"] = FA + cols
        arms[f"minus_{g}"] = [c for c in FB if c not in cols]
    return FA, FB, arms


def simple_rules(p):
    K_ = p["K"]
    if K_ == 0:
        z = np.zeros(0, bool)
        return dict(keep_all=z, largest=z, rel20=z, perfect=z)
    lg = np.zeros(K_, bool); lg[int(np.argmax(p["size"]))] = True
    return dict(keep_all=np.ones(K_, bool), largest=lg, rel20=J.rel20(p), perfect=p["tgt"]["I"] > 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="", help="comma-separated subset of jury arms (default: all)")
    a = ap.parse_args(argv)
    s3k = Path(a.s3k).expanduser()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "note.json").write_text(json.dumps(NOTE, indent=1))
    C = json.loads(Path(a.config).read_text())
    FA, FB, arms = arms_features(C)
    if a.arms:
        keep = set(a.arms.split(",")) | {"B0", "B0_rad"}
        arms = {k: v for k, v in arms.items() if k in keep}
    pats = {s: J.load_patients(s3k / f"{s}_table.csv", FB, C["forbidden_features"]) for s in ("train_oof", "val")}
    folds = dict(pd.read_csv(s3k / "folds.csv").values)
    ref = pd.read_csv(s3k / "per_patient.csv").set_index(["split", "cache_id"])
    print(f"S5l | train {len(pats['train_oof'])} | val {len(pats['val'])} | {len(arms)} jury arms", flush=True)

    dec = {s: {n: {} for n in arms} for s in pats}
    for f in range(C["outer_folds"]):
        tr = [p for p in pats["train_oof"] if folds[p["cid"]] != f]
        te = [p for p in pats["train_oof"] if folds[p["cid"]] == f]
        seed = C["seed"] + 101 * (f + 1)                                      # as S3k
        for n, cols in arms.items():
            arm, model, t, _ = K.fit_arm(n, cols, tr, C, seed)
            for p in te:
                dec["train_oof"][n][p["cid"]] = J.decide_threshold(arm, model, p, t)
        print(f"  outer fold {f} done", flush=True)
    for n, cols in arms.items():
        arm, model, t, _ = K.fit_arm(n, cols, pats["train_oof"], C, C["seed"])
        for p in pats["val"]:
            dec["val"][n][p["cid"]] = J.decide_threshold(arm, model, p, t)

    rows, summ = [], []
    for s, P in pats.items():
        for p in P:
            r = dict(split=s, cache_id=p["cid"], K=p["K"])
            allm = {**{n: dec[s][n][p["cid"]] for n in arms}, **simple_rules(p)}
            for n, m in allm.items():
                r[f"{n}_dice"] = S.dice_counts(p["tgt"], m)
                r[f"{n}_subset"] = S.mask_str(p, m)
            rows.append(r)
    df = pd.DataFrame(rows)
    for n in ("B0", "B0_rad"):                                                 # parity with S3k
        got = df.set_index(["split", "cache_id"])[f"{n}_dice"]
        exp = ref[f"{n}_dice"].reindex(got.index)
        bad = int((np.abs(got - exp) > 1e-9).sum())
        print(f"  parity {n} vs S3k: {bad} patients differ", flush=True)
        if bad:
            raise SystemExit(f"parity failed for {n}: the refit does not reproduce S3k")
    df.to_csv(out / "per_patient_subsets.csv", index=False)
    names = [c[:-5] for c in df.columns if c.endswith("_dice")]
    for s in pats:
        d = df[df.split == s]
        for n in names:
            x = d[f"{n}_dice"]
            summ.append(dict(split=s, arm=n, dice=x.mean(), dice_lt_0_1=int((x < 0.1).sum()),
                             dice_lt_0_5=int((x < 0.5).sum()),
                             kept=float(d[f"{n}_subset"].fillna("").map(lambda v: len(str(v).split("+")) if v else 0).mean())))
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "dice_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nDice by arm (EXPLORATORY):")
    print(sm.pivot(index="arm", columns="split", values="dice").round(4).to_string())
    print(f"\n-> {out}   next: python -u scripts/s5k_selection_answers.py --step measure --subsets {out / 'per_patient_subsets.csv'}")


if __name__ == "__main__":
    main()
