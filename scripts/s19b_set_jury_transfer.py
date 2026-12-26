"""S19B (PRE-REGISTERED, development data): does the relational jury (S19A set transformer) transfer to other segmenters?

The S19A set transformer (ST) is trained ONLY on SegResNet out-of-fold candidates, exactly as in S19A (same recipe,
seeds, folds, inner-CV threshold), and applied unchanged to the out-of-fold candidates of nnU-Net 3d_fullres (E3b) and
ResEnc-M (B1). Cross-fitted: for outer fold f, trained on SegResNet patients outside f, applied to the other segmenter's
patients in f (the same patients appear in every table). Validation (120): trained on all 1,080 SegResNet patients,
applied to each segmenter's validation candidates (S6a tables).
Compared with each segmenter's raw mask and with the gradient-boosting jury transferred the same way (B0_rad transfer,
s6k per_patient.csv / S6a). SegResNet itself is re-scored as a parity check against S19A (reported).
Pre-registered rules (decision_rule.json, written before any S19B metric), train out-of-fold, for each of nnU-Net and
ResEnc-M (Holm across the two within each rule):
    T1 the relational jury helps an unseen segmenter: ST - raw mean Dice, paired bootstrap 95% CI lower bound > 0
    T2 no loss against the current plug-in:           ST - B0_rad transfer mean Dice >= -0.005 (point estimate)
    PASS (per segmenter) if T1 and T2.
Reported, no rule: Dice<0.1 / <0.5, ST - B0_rad CI, validation.
Outputs (<out>): decision_rule.json, per_patient.csv, summary.csv, verdict.json
Usage (server, cids env):  python -u scripts/s19b_set_jury_transfer.py --threads 8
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
import s19a_set_jury as Z  # noqa: E402

RULE = dict(T1="ST - raw mean Dice CI lower > 0 (Holm over nnU-Net, ResEnc-M)",
            T2="ST - B0_rad transfer mean Dice >= -0.005 (point)", passes="T1 and T2, per segmenter",
            recipe=Z.HP, label="PRE-REGISTERED", note="written 26 Dec 2026 before any S19B metric")


def relabel(pats, tag):
    return [dict(p, cid=f"{tag}|{p['cid']}") for p in pats]


def holm(pvals):
    order = np.argsort(pvals)
    out, m, run = np.empty(len(pvals)), len(pvals), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        out[i] = run
    return out


def boot_p(a, b, n=5000, seed=0):
    """CI and one-sided p (H0: mean(b - a) <= 0) by paired bootstrap."""
    rng = np.random.default_rng(seed)
    d = np.asarray(b, float) - np.asarray(a, float)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float((m <= 0).mean())


def main(argv=None):
    import torch
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s5l_feature_groups as L
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--s19a", default=str(O / "s19a_set_jury"))
    ap.add_argument("--nnunet", default=str(O / "s6k_nnunet_oof_jury"))
    ap.add_argument("--resenc", default=str(O / "s6k_resenc_oof_jury"))
    ap.add_argument("--s6a", default=str(O / "s6a_jury_plugin"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(O / "s19b_set_jury_transfer"))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "decision_rule.json").exists():
        (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any metric
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    fb = C["forbidden_features"]
    s3k, s6a = Path(a.s3k).expanduser(), Path(a.s6a).expanduser()
    seg = J.load_patients(s3k / "train_oof_table.csv", FB, fb)
    seg_val = J.load_patients(s3k / "val_table.csv", FB, fb)
    other = {}
    for name, d, vname in (("nnunet", a.nnunet, "nnunet1000"), ("resenc", a.resenc, "resenc1000")):
        d = Path(d).expanduser()
        pp = pd.read_csv(d / "per_patient.csv")
        other[name] = dict(
            train=relabel(J.load_patients(d / "nnunet_oof_train_table.csv", FB, fb), name),
            val=relabel(J.load_patients(s6a / f"{vname}_table.csv", FB, fb), name),
            raw_train=pp[pp.split == "train_oof"].set_index("cache_id").raw_dice,
            ref_train=pp[pp.split == "train_oof"].set_index("cache_id").transfer_dice,
            raw_val=pd.read_csv(s6a / f"{vname}_raw.csv").set_index("cache_id").raw_dice,
            ref_val=pp[pp.split == "val"].set_index("cache_id").transfer_dice)
    folds = dict(pd.read_csv(s3k / "folds.csv")[["cache_id", "outer_fold"]].values)
    fold_of = lambda p: folds[p["cid"].split("|")[-1]]
    print(f"S19B | SegResNet {len(seg)} train / {len(seg_val)} val; nnU-Net {len(other['nnunet']['train'])} / "
          f"{len(other['nnunet']['val'])}; ResEnc-M {len(other['resenc']['train'])} / {len(other['resenc']['val'])}",
          flush=True)

    rows, t0 = [], time.time()

    def score(split, pats, sc, t, seg_name):
        for p in pats:
            m = Z.decide(p, sc.get(p["cid"]), t, S.keep_threshold)
            rows.append(dict(split=split, segmenter=seg_name, cache_id=p["cid"].split("|")[-1],
                             ST=S.dice_counts(p["tgt"], m)))

    for f in range(C["outer_folds"]):
        seed = C["seed"] + 101 * (f + 1)
        tr = [p for p in seg if folds[p["cid"]] != f]
        t = Z.choose_threshold(tr, FB, True, seed, C, S)                     # = S19A ST fold threshold
        tests = {"segresnet": [p for p in seg if folds[p["cid"]] == f]}
        for name, o in other.items():
            tests[name] = [p for p in o["train"] if fold_of(p) == f]
        sc = Z.ensemble(tr, [p for v in tests.values() for p in v], FB, True, seed)
        for name, ps in tests.items():
            score("train_oof", ps, sc, t, name)
        print(f"  outer fold {f}: threshold {t} | {(time.time() - t0) / 60:.1f} min", flush=True)
    t = Z.choose_threshold(seg, FB, True, C["seed"], C, S)
    vt = {"segresnet": seg_val, **{n: o["val"] for n, o in other.items()}}
    sc = Z.ensemble(seg, [p for v in vt.values() for p in v], FB, True, C["seed"])
    for name, ps in vt.items():
        score("val", ps, sc, t, name)
    df = pd.DataFrame(rows)

    # parity with S19A (SegResNet ST)
    s19 = pd.read_csv(Path(a.s19a).expanduser() / "per_patient.csv").set_index(["split", "cache_id"]).ST
    g = df[df.segmenter == "segresnet"]
    par = float(np.nanmax(np.abs(g.ST.to_numpy() - np.array([s19.get((s, c), np.nan) for s, c in zip(g.split, g.cache_id)]))))
    print(f"parity with S19A (SegResNet ST): max |dDice| {par:.2e}", flush=True)
    for name, o in other.items():
        for split, raw, ref in (("train_oof", o["raw_train"], o["ref_train"]), ("val", o["raw_val"], o["ref_val"])):
            m = (df.segmenter == name) & (df.split == split)
            df.loc[m, "raw"] = df.loc[m, "cache_id"].map(raw).to_numpy()
            df.loc[m, "B0_rad_transfer"] = df.loc[m, "cache_id"].map(ref).to_numpy()
    df.to_csv(out / "per_patient.csv", index=False)

    summ, p1 = [], {}
    for split in ("train_oof", "val"):
        for name in other:
            g = df[(df.segmenter == name) & (df.split == split)].dropna(subset=["raw", "B0_rad_transfer"])
            for arm in ("raw", "B0_rad_transfer", "ST"):
                x = g[arm].to_numpy()
                summ.append(dict(split=split, segmenter=name, arm=arm, n=len(g), mean_dice=float(x.mean()),
                                 fail01=int((x < 0.1).sum()), fail05=int((x < 0.5).sum())))
            lo, hi, p = boot_p(g.raw, g.ST); lo2, hi2, _ = boot_p(g.B0_rad_transfer, g.ST)
            summ.append(dict(split=split, segmenter=name, arm="ST - raw", n=len(g),
                             mean_dice=float((g.ST - g.raw).mean()), ci=(lo, hi), p_one_sided=p))
            summ.append(dict(split=split, segmenter=name, arm="ST - B0_rad transfer", n=len(g),
                             mean_dice=float((g.ST - g.B0_rad_transfer).mean()), ci=(lo2, hi2)))
            if split == "train_oof":
                p1[name] = (p, float((g.ST - g.B0_rad_transfer).mean()))
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    names = list(p1)
    ph = holm(np.array([p1[n][0] for n in names]))
    ver = dict(rule=RULE, parity_s19a=par,
               **{n: dict(T1_holm_p=float(ph[i]), T1=bool(ph[i] < 0.025), d_vs_B0_rad=p1[n][1],
                          T2=bool(p1[n][1] >= -0.005), PASS=bool(ph[i] < 0.025 and p1[n][1] >= -0.005))
                  for i, n in enumerate(names)})
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=str))
    pd.set_option("display.width", 220)
    print("\n" + s.to_string(index=False))
    print("\n" + json.dumps({k: v for k, v in ver.items() if k != "rule"}, indent=1, default=str))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
