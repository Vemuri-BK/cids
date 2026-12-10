"""S5o (Level 1): leave-one-hospital-out JURY. Does the blob-choosing jury work on a hospital it never saw?

CPU, minutes. Development data only (S3k candidate tables: train OOF 1,080 + val 120 = 1,200 patients); test
never read. For each hospital H, the jury is refitted with the exact S3k recipe (K.fit_arm: HistGradientBoosting,
config and keep-threshold chosen in inner folds) on the development patients of the OTHER three hospitals and
applied to every development patient of H. Limitation: the candidates come from SegResNet models that saw other
patients of H (Level 2, run_lohodev.sh, removes this).

Arms per patient (all on the same candidates)
    B0, B0_rad             in-hospital reference (S3k decisions: H was in the jury's training data)
    loho_B0, loho_B0_rad   jury refitted without hospital H
    keep_all, largest, rel20, perfect   simple rules / upper bound (no training)
Frozen claim (loho_rule.json written before any fitting)
    L1  pooled over the 4 held-out hospitals (1,200 patients): mean Dice(loho_B0_rad) - mean Dice(loho_B0),
        paired patient bootstrap (5000, seed 0) 95% CI lower bound > 0
Reported: per hospital, transfer drop (loho vs in-hospital), Dice < 0.1 / < 0.5 counts.
Output per_patient_subsets.csv has the S5l layout, so S5k can measure the clinical answers of every arm:
    python -u scripts/s5k_selection_answers.py --step measure --cache_root ~/data \\
        --subsets ~/CIDS/outputs/s5o_loho_jury/per_patient_subsets.csv --out ~/CIDS/outputs/s5o_loho_answers

Usage (server)
    python -u scripts/s5o_loho_jury.py --s3k ~/CIDS/outputs/s3k_radiomics --out ~/CIDS/outputs/s5o_loho_jury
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
import s5l_feature_groups as L  # noqa: E402

HOSPITALS = ["DUKE", "ISPY1", "ISPY2", "NACT"]
RULE = dict(L1="pooled over held-out hospitals: mean Dice(loho_B0_rad) - mean Dice(loho_B0), paired patient "
               "bootstrap (n 5000, seed 0) 95% CI lower bound > 0",
            recipe="S3k fit_arm (inner-fold config + threshold), trained on the other three hospitals' development "
                   "patients (train OOF + val tables), seed = config seed + 1000 + hospital index",
            limitation="candidates from SegResNet models that saw other patients of the held-out hospital")


def paired(x, y, B=5000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s5o_loho_jury"))
    a = ap.parse_args(argv)
    s3k = Path(a.s3k).expanduser()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "loho_rule.json").write_text(json.dumps(RULE, indent=1))            # frozen before any fitting
    C = json.loads(Path(a.config).read_text())
    FA, FB, _ = L.arms_features(C)
    arms = {"loho_B0": FA, "loho_B0_rad": FB}
    pats = []
    for s in ("train_oof", "val"):
        for p in J.load_patients(s3k / f"{s}_table.csv", FB, C["forbidden_features"]):
            p["split"] = s; pats.append(p)
    ref = pd.read_csv(s3k / "per_patient.csv").set_index(["split", "cache_id"])
    hosp = {p["cid"]: S.collection_of(p["cid"]) for p in pats}
    if set(hosp.values()) - set(HOSPITALS):
        raise SystemExit(f"unknown hospitals {set(hosp.values()) - set(HOSPITALS)}")
    print(f"S5o | {len(pats)} development patients | " +
          ", ".join(f"{h} {sum(v == h for v in hosp.values())}" for h in HOSPITALS), flush=True)

    dec = {n: {} for n in arms}
    log = []
    for i, h in enumerate(HOSPITALS):
        tr = [p for p in pats if hosp[p["cid"]] != h]
        te = [p for p in pats if hosp[p["cid"]] == h]
        if not te:
            continue
        for n, cols in arms.items():
            arm, model, t, lg = K.fit_arm(n, cols, tr, C, C["seed"] + 1000 + i)
            log.append(dict(hospital=h, arm=n, n_train=len(tr), n_heldout=len(te), **lg))
            for p in te:
                dec[n][p["cid"]] = J.decide_threshold(arm, model, p, t)
        print(f"  held out {h}: trained on {len(tr)}, applied to {len(te)}", flush=True)
    pd.DataFrame(log).to_csv(out / "selected_thresholds.csv", index=False)

    rows = []
    for p in pats:
        r = dict(split=p["split"], cache_id=p["cid"], hospital=hosp[p["cid"]], K=p["K"])
        masks = {n: dec[n][p["cid"]] for n in arms}
        masks.update(L.simple_rules(p))
        for n, m in masks.items():
            r[f"{n}_dice"] = S.dice_counts(p["tgt"], m)
            r[f"{n}_subset"] = S.mask_str(p, m)
        rr = ref.loc[(p["split"], p["cid"])]
        for n in ("B0", "B0_rad"):
            r[f"{n}_dice"], r[f"{n}_subset"] = float(rr[f"{n}_dice"]), rr[f"{n}_subset"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_patient_subsets.csv", index=False)

    names = ["keep_all", "largest", "rel20", "B0", "B0_rad", "loho_B0", "loho_B0_rad", "perfect"]
    summ = []
    for h in HOSPITALS + ["ALL"]:
        d = df if h == "ALL" else df[df.hospital == h]
        for n in names:
            x = d[f"{n}_dice"]
            summ.append(dict(hospital=h, arm=n, n=len(d), dice=x.mean(), dice_lt_0_1=int((x < 0.1).sum()),
                             dice_lt_0_5=int((x < 0.5).sum())))
    sm = pd.DataFrame(summ); sm.to_csv(out / "dice_summary.csv", index=False)
    comp = []
    for h in HOSPITALS + ["ALL"]:
        d = df if h == "ALL" else df[df.hospital == h]
        for name, x, y in (("radiomics on a new hospital: loho_B0_rad - loho_B0", "loho_B0_rad", "loho_B0"),
                           ("transfer drop: loho_B0_rad - B0_rad (in-hospital)", "loho_B0_rad", "B0_rad"),
                           ("jury vs size rule: loho_B0_rad - rel20", "loho_B0_rad", "rel20")):
            diff, ci = paired(d[f"{x}_dice"], d[f"{y}_dice"])
            comp.append(dict(hospital=h, comparison=name, n=len(d), diff=diff, ci_lo=ci[0], ci_hi=ci[1]))
    cp = pd.DataFrame(comp); cp.to_csv(out / "comparisons.csv", index=False)
    r = cp[(cp.hospital == "ALL") & cp.comparison.str.startswith("radiomics")].iloc[0]
    claims = dict(L1_loho_radiomics=dict(diff=float(r["diff"]), ci95=[float(r.ci_lo), float(r.ci_hi)],
                                         holds=bool(r.ci_lo > 0)))
    (out / "claims.json").write_text(json.dumps(claims, indent=1))

    pd.set_option("display.width", 200)
    print("\nmean Dice by held-out hospital (columns) and selection rule (rows):")
    print(sm.pivot(index="arm", columns="hospital", values="dice").reindex(names)[HOSPITALS + ["ALL"]].round(3).to_string())
    print("\nfailures Dice < 0.1:")
    print(sm.pivot(index="arm", columns="hospital", values="dice_lt_0_1").reindex(names)[HOSPITALS + ["ALL"]].to_string())
    print("\npaired comparisons (patient bootstrap):")
    print(cp.round(4).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
