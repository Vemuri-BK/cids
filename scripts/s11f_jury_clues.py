"""S11F (EXPLORATORY): which SegResNet clues make the jury follow SegResNet's most confident blob? CPU only.

S11b found 'anchor hijack': when the jury drops the real tumour, the kept false blob is usually SegResNet's most
confident blob (the ANCHOR, highest mean probability) and the tumour lies far from it. Here the jury is refitted
WITHOUT those clues, with exactly the S3k recipe (HistGradientBoosting, config grid and threshold chosen in inner
folds, S3k outer folds and seeds; the S5l machinery), to see whether failures created by the jury go down.

Arms (24 clues of B0_rad = 7 SegResNet + 15 radiomics + 2 relative)
    B0_rad            all 24 (must reproduce S3k exactly)
    B0                7 SegResNet clues only (must reproduce S3k exactly)
    minus_anchor      without rad_dist_to_dom_mm (distance to the anchor)
    minus_prob        without seg_prob_mean, seg_prob_max, rel_seg_prob
    minus_size        without rank (size rank), log_seg_ml, rel_size, is_largest
    minus_anchor_prob without the anchor distance and the 3 probability clues  (PRIMARY)
    radiomics_only    shape + contrast + texture + anchor distance + rel_ring_cnr (no SegResNet clue)
    image_only        shape + contrast + texture only (14 clues; nothing from SegResNet, no anchor)
Pre-registered (decision_rule.json before any fit), train out-of-fold 1,080 decides, val reported; paired patient
bootstrap 5000 seed 0 against B0_rad:
    F1  minus_anchor_prob: Dice<0.1 <= B0_rad - 5 with CI upper bound < 0, AND mean Dice >= B0_rad - 0.005
Descriptive: every arm's mean Dice / Dice<0.1 / Dice<0.5, rescued / newly failed vs B0_rad, and among the 36
'dropped by jury' patients of S11a (tumour found by SegResNet, jury kept none of it) how many are rescued.
Outputs (<out>): decision_rule.json, per_patient_subsets.csv, summary.csv, comparisons.csv, verdict.json
Usage (server, cids env; ~10-30 min CPU)
    OMP_NUM_THREADS=4 python -u scripts/s11f_jury_clues.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ANCHOR = ["rad_dist_to_dom_mm"]
PROB = ["seg_prob_mean", "seg_prob_max", "rel_seg_prob"]
SIZE = ["rank", "log_seg_ml", "rel_size", "is_largest"]
PRIMARY = "minus_anchor_prob"
RULE = dict(F1=f"{PRIMARY}: Dice<0.1 <= B0_rad - 5 with paired bootstrap CI upper < 0, and mean Dice >= B0_rad - 0.005",
            groups=dict(anchor=ANCHOR, probability=PROB, size=SIZE), data="train OOF decides; val reported",
            bootstrap=dict(n=5000, seed=0), label="EXPLORATORY", note="pre-registered 24 Dec 2026 before any S11F fit")


def arm_features(finder, shape, contrast, texture, pos, rel2):
    FB = list(finder) + list(shape) + list(contrast) + list(texture) + list(pos) + list(rel2)
    drop = lambda cols: [c for c in FB if c not in cols]
    arms = {"B0_rad": FB, "B0": list(finder), "minus_anchor": drop(ANCHOR), "minus_prob": drop(PROB),
            "minus_size": drop(SIZE), PRIMARY: drop(ANCHOR + PROB),
            "radiomics_only": list(shape) + list(contrast) + list(texture) + list(pos) + [c for c in rel2
                                                                                          if c not in PROB],
            "image_only": list(shape) + list(contrast) + list(texture)}
    for n, cols in arms.items():
        if not cols or len(set(cols)) != len(cols):
            raise SystemExit(f"arm {n}: bad feature list {cols}")
    return FB, arms


def boot(x, y, B, seed, stat):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].sum(1) if stat == "sum" else d[idx].mean(1)
    pt = d.sum() if stat == "sum" else d.mean()
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyse(df, arms, dropped, out):
    rows, comp = [], []
    for s, d in df.groupby("split"):
        ref = d["B0_rad_dice"].to_numpy()
        for n in arms:
            x = d[f"{n}_dice"].to_numpy()
            r = dict(split=s, arm=n, n_clues=len(arms[n]), mean_dice=float(x.mean()), fail01=int((x < 0.1).sum()),
                     fail05=int((x < 0.5).sum()), rescued01=int(((ref < 0.1) & (x >= 0.1)).sum()),
                     new_fail01=int(((ref >= 0.1) & (x < 0.1)).sum()))
            if s == "train_oof" and dropped:
                m = d.cache_id.isin(dropped).to_numpy()
                r["dropped_by_jury_rescued"] = int((m & (x >= 0.1)).sum())
                r["dropped_by_jury_n"] = int(m.sum())
            rows.append(r)
            if n != "B0_rad":
                f = boot((x < 0.1).astype(int), (ref < 0.1).astype(int), RULE["bootstrap"]["n"],
                         RULE["bootstrap"]["seed"], "sum")
                m_ = boot(x, ref, RULE["bootstrap"]["n"], RULE["bootstrap"]["seed"], "mean")
                comp.append(dict(split=s, comparison=f"{n} - B0_rad", fail01_diff=f[0], fail01_lo=f[1],
                                 fail01_hi=f[2], dice_diff=m_[0], dice_lo=m_[1], dice_hi=m_[2]))
    summ, comp = pd.DataFrame(rows), pd.DataFrame(comp)
    summ.to_csv(out / "summary.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    c = comp[(comp.split == "train_oof") & (comp.comparison == f"{PRIMARY} - B0_rad")].iloc[0]
    passed = bool(c.fail01_diff <= -5 and c.fail01_hi < 0 and c.dice_diff >= -0.005)
    ver = dict(label=RULE["label"], primary=c.to_dict(), F1="PASS" if passed else "FAIL")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))
    return summ, comp, ver


def main(argv=None):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    from cids.radiomics import RAD_CONTRAST, RAD_POS, RAD_SHAPE, RAD_TEXTURE

    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--s11a", default=str(ROOT / "outputs" / "s11a_failure_audit" / "failures.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11f_jury_clues"))
    a = ap.parse_args(argv)
    s3k = Path(a.s3k).expanduser()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    C = json.loads(Path(a.config).read_text())
    FB, arms = arm_features(C["finder_features"], RAD_SHAPE, RAD_CONTRAST, RAD_TEXTURE, RAD_POS, K.REL2)
    pats = {s: J.load_patients(s3k / f"{s}_table.csv", FB, C["forbidden_features"]) for s in ("train_oof", "val")}
    folds = dict(pd.read_csv(s3k / "folds.csv").values)
    ref = pd.read_csv(s3k / "per_patient.csv").set_index(["split", "cache_id"])
    print(f"S11F | train {len(pats['train_oof'])} | val {len(pats['val'])} | {len(arms)} jury arms", flush=True)

    dec = {s: {n: {} for n in arms} for s in pats}
    logs = []
    for f in range(C["outer_folds"]):
        tr = [p for p in pats["train_oof"] if folds[p["cid"]] != f]
        te = [p for p in pats["train_oof"] if folds[p["cid"]] == f]
        seed = C["seed"] + 101 * (f + 1)                                      # as S3k / S5l
        for n, cols in arms.items():
            arm, model, t, log = K.fit_arm(n, cols, tr, C, seed)
            logs.append(dict(fold=f, arm=n, **log))
            for p in te:
                dec["train_oof"][n][p["cid"]] = J.decide_threshold(arm, model, p, t)
        print(f"  outer fold {f} done", flush=True)
    for n, cols in arms.items():
        arm, model, t, log = K.fit_arm(n, cols, pats["train_oof"], C, C["seed"])
        logs.append(dict(fold="all", arm=n, **log))
        for p in pats["val"]:
            dec["val"][n][p["cid"]] = J.decide_threshold(arm, model, p, t)
    pd.DataFrame(logs).to_csv(out / "fit_log.csv", index=False)

    rows = []
    for s, P in pats.items():
        for p in P:
            r = dict(split=s, cache_id=p["cid"], K=p["K"])
            for n in arms:
                m = dec[s][n][p["cid"]]
                r[f"{n}_dice"] = S.dice_counts(p["tgt"], m)
                r[f"{n}_subset"] = S.mask_str(p, m)
            rows.append(r)
    df = pd.DataFrame(rows)
    for n in ("B0", "B0_rad"):
        got = df.set_index(["split", "cache_id"])[f"{n}_dice"]
        bad = int((np.abs(got - ref[f"{n}_dice"].reindex(got.index)) > 1e-9).sum())
        print(f"  parity {n} vs S3k: {bad} patients differ", flush=True)
        if bad:
            raise SystemExit(f"parity failed for {n}: the refit does not reproduce S3k")
    df.to_csv(out / "per_patient_subsets.csv", index=False)

    dropped = set()
    if Path(a.s11a).expanduser().exists():
        fa = pd.read_csv(Path(a.s11a).expanduser())
        dropped = set(fa[fa.cause == "dropped_by_jury"].cache_id)
    summ, comp, ver = analyse(df, arms, dropped, out)
    pd.set_option("display.width", 200)
    print("\nper arm (EXPLORATORY):")
    print(summ.round(4).to_string(index=False))
    print("\nvs B0_rad, paired bootstrap 95% CI:")
    print(comp.round(4).to_string(index=False))
    print(f"\nverdict F1 ({PRIMARY}, train OOF): {ver['F1']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
