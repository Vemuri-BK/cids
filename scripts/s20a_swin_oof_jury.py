"""B3 / S20A (PRE-REGISTERED, development data): both juries on SwinUNETR (transformer) out-of-fold candidates.

SwinUNETR was trained with the SegResNet-100 recipe on the same 3 folds (fold3_0/1/2, run_swin_oof.sh); every
training patient's probability map comes from the fold model that never saw it (<swin_oof>/fold{F}/heldout_pred/
<cid>.npz, prob x 255, cache space). Candidates and the 24 clues are built with EXACTLY the same code as for the other
segmenters (s5p_loho_pipeline._case + assemble: probability > 0.5, 26-connected, >= 0.1 ml, top 5, radiomics).
Juries, cross-fitted on the S3k outer folds (5), seeds as S3k / s6k / S19A:
    transfer  boosted radiomics jury (B0_rad recipe) fitted on SegResNet candidates          (= E3b / B1 'transfer')
    refit     the same recipe fitted on SwinUNETR candidates                                 (= 'refit')
    ST        S19A set transformer fitted on SegResNet candidates (S19A recipe and thresholds) (= S19B)
    simple    raw SwinUNETR mask, keep-all, largest, rel20, perfect selection (ceiling)
Pre-registered rules (decision_rule.json, written before any S20A metric), train out-of-fold 1,080, paired bootstrap
(5,000, seed 0) 95% CI:
    R1 transfer - raw CI lower > 0          R2 transfer - largest CI lower > 0
    R3 refit vs transfer: CI lower > 0, OR >= 20% fewer Dice<0.1 and mean Dice >= transfer - 0.005  (as E3b / B1)
    T1 ST - raw CI lower > 0                T2 ST - transfer mean Dice >= -0.005                       (as S19B)
Caveat: there is no SwinUNETR model trained on all 1,080 patients, so no validation / external run.
Steps
    --step candidates   CPU, parallel -> <out>/nnunet_oof_train_table.csv (name kept so s18a works unchanged),
                        swin_oof_train_raw.csv, cases/
    --step jury         CPU           -> per_patient.csv (split, raw_dice, transfer_dice, ...), summary.csv, claims.json
Usage (server, cids env)
    python -u scripts/s20a_swin_oof_jury.py --step candidates --workers 8
    python -u scripts/s20a_swin_oof_jury.py --step jury --threads 8
    python -u scripts/s18a_qc_transfer.py --step scores  --b1 outputs/s20a_swin_oof_jury --out outputs/s18a_qc_transfer_swin
    python -u scripts/s18a_qc_transfer.py --step analyse --b1 outputs/s20a_swin_oof_jury --out outputs/s18a_qc_transfer_swin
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

SIMPLE = ["keep_all", "largest", "rel20", "perfect"]
ARMS = ["raw", "keep_all", "largest", "rel20", "transfer", "refit", "ST", "perfect"]
RULE = dict(R1="transfer - raw CI lower > 0", R2="transfer - largest CI lower > 0",
            R3="refit vs transfer: CI lower > 0 OR (>= 20% fewer Dice<0.1 AND mean Dice >= transfer - 0.005)",
            T1="ST - raw CI lower > 0", T2="ST - transfer mean Dice >= -0.005 (point)",
            data="SwinUNETR out-of-fold (fold3_0/1/2), 1,080 training patients; no validation / test",
            label="PRE-REGISTERED", note="written 26 Dec 2026 before any S20A metric")


# ------------------------------------------------------------------------------------------ pure helpers
def heldout_fold(splits, cids, ncol=3):
    """{cid: F} where splits.fold3_F == 'heldout'; every training patient exactly once."""
    sp = splits.set_index("cache_id")
    out = {}
    for c in cids:
        fs = [f for f in range(ncol) if str(sp.loc[c, f"fold3_{f}"]) == "heldout"]
        if len(fs) != 1:
            raise SystemExit(f"{c}: held out in {len(fs)} folds (expected exactly 1)")
        out[c] = fs[0]
    return out


def dice_bool(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def paired(x, y, B=5000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def claims_from(df):
    tr = df[df.split == "train_oof"]
    c = {}
    for k, x, y in (("R1", "transfer", "raw"), ("R2", "transfer", "largest"), ("R3", "refit", "transfer"),
                    ("T1", "ST", "raw"), ("ST - transfer", "ST", "transfer")):
        d, ci = paired(tr[f"{x}_dice"], tr[f"{y}_dice"])
        c[k] = dict(diff=d, ci95=list(ci))
    for k in ("R1", "R2", "T1"):
        c[k]["holds"] = bool(c[k]["ci95"][0] > 0)
    f_ref, f_tr = int((tr.refit_dice < 0.1).sum()), int((tr.transfer_dice < 0.1).sum())
    c["R3"].update(fail01_refit=f_ref, fail01_transfer=f_tr, route1=bool(c["R3"]["ci95"][0] > 0),
                   route2=bool(f_ref <= 0.8 * f_tr and c["R3"]["diff"] >= -0.005))
    c["R3"]["holds"] = c["R3"]["route1"] or c["R3"]["route2"]
    c["T2"] = dict(diff=c["ST - transfer"]["diff"], holds=bool(c["ST - transfer"]["diff"] >= -0.005))
    return c


# ------------------------------------------------------------------------------------------ steps
def _job(job):
    import s5p_loho_pipeline as P
    from cids.data.cache import load_case
    cid, cache_path, pred_path, case_out = job
    _, gt = load_case(cache_path)
    d = np.load(pred_path)
    raw = (d["mask"] > 0) if "mask" in d else (d["prob"] > 127)
    rows, rad = P._case((cid, cache_path, pred_path, case_out))
    return rows, rad, dict(cache_id=cid, raw_dice=dice_bool(raw, gt > 0), raw_vox=int(raw.sum()))


def step_candidates(a, out):
    import s5p_loho_pipeline as P
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    f = out / "nnunet_oof_train_table.csv"
    if f.exists():
        print(f"{f.name} exists, skipping"); return
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    paths = dict(require_cases(sp, Path(root), "train"))                    # train rows only: test never read
    hf = heldout_fold(sp, sorted(paths))
    base = Path(a.swin_oof).expanduser()
    jobs, miss = [], []
    (out / "cases").mkdir(parents=True, exist_ok=True)
    for c, p in sorted(paths.items()):
        pp = base / f"fold{hf[c]}" / "heldout_pred" / f"{c}.npz"
        if not pp.exists():
            miss.append(c)
        jobs.append((c, str(p), str(pp), str(out / "cases" / f"{c}.npz")))
    if miss:
        raise SystemExit(f"{len(miss)} training patients lack a SwinUNETR held-out map, e.g. {miss[:3]}")
    rows, rad, raw, t0 = [], [], [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (r, q, w) in enumerate(ex.map(_job, jobs, chunksize=2)):
            rows += r; rad += q; raw.append(w)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    raw = pd.DataFrame(raw); raw["fold3"] = raw.cache_id.map(hf)
    raw.to_csv(out / "swin_oof_train_raw.csv", index=False)
    P.assemble(rows, rad).to_csv(f, index=False)
    print(f"  raw SwinUNETR out-of-fold mean Dice {raw.raw_dice.mean():.4f} | -> {f}")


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
    seg = J.load_patients(Path(a.s3k).expanduser() / "train_oof_table.csv", FB, C["forbidden_features"])
    swn = J.load_patients(out / "nnunet_oof_train_table.csv", FB, C["forbidden_features"])
    raw = pd.read_csv(out / "swin_oof_train_raw.csv").set_index("cache_id").raw_dice
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    swn_t = [dict(p, cid=f"swin|{p['cid']}") for p in swn]
    rows, t0 = [], time.time()
    for f in range(C["outer_folds"]):
        seed = C["seed"] + 101 * (f + 1)
        fitted = {}
        for name, pool in (("transfer", seg), ("refit", swn)):
            arm, model, t, _ = K.fit_arm(name, FB, [p for p in pool if folds[p["cid"]] != f], C, seed)
            fitted[name] = (arm, model, t)
        tr_seg = [p for p in seg if folds[p["cid"]] != f]
        t_st = Z.choose_threshold(tr_seg, FB, True, seed, C, S)                       # = S19A fold threshold
        te = [p for p in swn_t if folds[p["cid"].split("|")[1]] == f]
        sc = Z.ensemble(tr_seg, te, FB, True, seed)
        for p in te:
            cid = p["cid"].split("|")[1]
            r = dict(split="train_oof", cache_id=cid, hospital=S.collection_of(cid), K=p["K"], raw_dice=float(raw[cid]),
                     outer_fold=f, st_threshold=t_st)
            masks = {n: J.decide_threshold(arm, model, p, t) for n, (arm, model, t) in fitted.items()}
            masks.update(L.simple_rules(p))
            masks["ST"] = Z.decide(p, sc.get(p["cid"]), t_st, S.keep_threshold)
            for n in ARMS[1:]:
                r[f"{n}_dice"] = S.dice_counts(p["tgt"], masks[n])
                r[f"{n}_kept"] = int(masks[n].sum())
            rows.append(r)
        print(f"  outer fold {f} done | ST threshold {t_st} | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df["raw_dice"] = df.raw_dice.astype(float)
    df.to_csv(out / "per_patient.csv", index=False)
    summ = []
    for h in ["ALL"] + sorted(df.hospital.unique()):
        d = df if h == "ALL" else df[df.hospital == h]
        for n in ARMS:
            x = d[f"{n}_dice"]
            summ.append(dict(hospital=h, arm=n, n=len(d), dice=x.mean(), lt_0_1=int((x < 0.1).sum()),
                             lt_0_5=int((x < 0.5).sum())))
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "summary.csv", index=False)
    cl = claims_from(df)
    (out / "claims.json").write_text(json.dumps(cl, indent=1))
    pd.set_option("display.width", 220)
    print("\n[train_oof] mean Dice (rows = arm, columns = hospital):")
    print(sm.pivot(index="arm", columns="hospital", values="dice").reindex(ARMS).round(4).to_string())
    print("[train_oof] Dice < 0.1 / Dice < 0.5 (ALL):")
    print(sm[sm.hospital == "ALL"].set_index("arm")[["lt_0_1", "lt_0_5"]].reindex(ARMS).to_string())
    print("\nclaims:", json.dumps(cl, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--step", choices=["candidates", "jury"], required=True)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--swin_oof", default=str(O / "swin_oof"))
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--folds", default=str(O / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(O / "s20a_swin_oof_jury"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "decision_rule.json").exists():
        (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any metric
    dict(candidates=step_candidates, jury=step_jury)[a.step](a, out)


if __name__ == "__main__":
    main()
