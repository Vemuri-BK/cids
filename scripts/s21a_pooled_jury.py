"""J1 / S21A (PRE-REGISTERED, docs/prereg/J1_pooled_jury.md): one jury trained on candidates from several segmenters.

Segmenters (fixed 26 Dec 2026): SegResNet (CNN), nnU-Net 3d_fullres (CNN), ResEnc-M (residual CNN), SwinUNETR
(transformer); out-of-fold candidates for the same 1,080 training patients, same candidate + clue code.
Recipes: ST (S19A set transformer, PRIMARY) and HGB (S3k B0_rad boosted trees, secondary).
Cross-fitting: S3k outer folds (5). For outer fold f a jury is trained on candidates of patients outside f (from the
pooled segmenters) and applied to the target segmenter's patients in f. Inner folds (threshold / config choice) are
assigned by PATIENT, so one patient's candidates from different segmenters always fall in the same inner fold.
Seeds as everywhere: config seed + 101 (f + 1). No pool weighting.
Arms per target segmenter s:
    J_loso   pool = all segmenters except s                     PRIMARY (unseen family)
    J_all    pool = all four (deployment jury)                   descriptive
    J_refit  pool = s only (ST computed here; HGB from E3b / B1 / B3 / S3k files)
    J_seg    SegResNet-only jury (from S3k / S19A / S19B / B3 files)
    raw      the segmenter's own mask
Parity: the pool = [SegResNet] jobs must reproduce S3k B0_rad (HGB) and S19A ST per patient (reported; > 1e-6 warns).
Rule P1 (pass / fail), per recipe: for every target s, J_loso - raw mean Dice, paired bootstrap (5,000, seed 0) 95% CI
lower bound > 0, Holm across the 4 targets (one-sided bootstrap p < 0.025). P2 (J_loso - J_refit) and P3
(J_loso - J_seg) reported with CIs, no pass / fail. Fallback (radiomics-only J_loso) only if P1 fails: --fallback.
Usage (server, cids env; ~1-2 h with 8 workers):
    python -u scripts/s21a_pooled_jury.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SEGS = ["segresnet", "nnunet", "resenc", "swin"]
RULE = dict(P1="per recipe, every target: J_loso - raw CI lower > 0 (Holm over 4 targets)",
            P2="J_loso - J_refit reported", P3="J_loso - J_seg reported", primary_recipe="ST",
            segmenters=SEGS, label="PRE-REGISTERED (docs/prereg/J1_pooled_jury.md)",
            note="written 26 Dec 2026 before any J1 metric")
D = {}                                                       # per-process data (filled by load())


# ------------------------------------------------------------------------------------------ data
def load(a, cols=None):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s5l_feature_groups as L
    C = json.loads(Path(a["config"]).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    if cols is not None:
        FB = cols
    tabs = dict(segresnet=Path(a["s3k"]) / "train_oof_table.csv",
                nnunet=Path(a["nnunet"]) / "nnunet_oof_train_table.csv",
                resenc=Path(a["resenc"]) / "nnunet_oof_train_table.csv",
                swin=Path(a["swin"]) / "nnunet_oof_train_table.csv")
    pats = {s: [dict(p, cid=f"{s}|{p['cid']}") for p in J.load_patients(Path(t).expanduser(), FB,
                                                                          C["forbidden_features"])]
            for s, t in tabs.items()}
    folds = dict(pd.read_csv(Path(a["folds"]).expanduser())[["cache_id", "outer_fold"]].values)
    orig = getattr(S, "_orig_assign_folds", S.assign_folds)
    S._orig_assign_folds = orig

    def by_patient(cids, n, seed):                           # inner folds by patient, not by (segmenter, patient)
        base = sorted({c.split("|")[-1] for c in cids})
        m = orig(base, n, seed)
        return {c: m[c.split("|")[-1]] for c in cids}
    S.assign_folds = by_patient
    D.update(C=C, FB=FB, pats=pats, folds=folds)


def base(cid):
    return cid.split("|")[-1]


def _init(a, threads, cols):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass
    load(a, cols)


# ------------------------------------------------------------------------------------------ one job
def run_job(job):
    """job: (recipe, arm, pool tuple, target tuple, fold). Returns rows (recipe, arm, target, cache_id, dice)."""
    import s3i_subset_jury as S
    recipe, arm, pool, targets, f = job
    C, FB, pats, folds = D["C"], D["FB"], D["pats"], D["folds"]
    seed = C["seed"] + 101 * (f + 1)
    tr = [p for s in pool for p in pats[s] if folds[base(p["cid"])] != f]
    te = {s: [p for p in pats[s] if folds[base(p["cid"])] == f] for s in targets}
    rows = []
    if recipe == "ST":
        import s19a_set_jury as Z
        t = Z.choose_threshold(tr, FB, True, seed, C, S)
        sc = Z.ensemble(tr, [p for v in te.values() for p in v], FB, True, seed)
        dec = lambda p: Z.decide(p, sc.get(p["cid"]), t, S.keep_threshold)
    else:
        import s3j_selection_tradeoff as J
        import s3k_radiomics_matched as K
        jarm, model, t, _ = K.fit_arm("pooled", FB, tr, C, seed)
        dec = lambda p: J.decide_threshold(jarm, model, p, t)
    for s, ps in te.items():
        for p in ps:
            rows.append(dict(recipe=recipe, arm=arm, target=s, cache_id=base(p["cid"]), outer_fold=f, threshold=t,
                             dice=S.dice_counts(p["tgt"], dec(p))))
    return rows


def jobs_for(recipes, folds=range(5), fallback=False):
    out = []
    for r in recipes:
        for f in folds:
            for s in SEGS:
                out.append((r, "J_rad_loso" if fallback else "J_loso", tuple(x for x in SEGS if x != s), (s,), f))
            if fallback:
                continue
            out.append((r, "J_all", tuple(SEGS), tuple(SEGS), f))
            if r == "ST":
                for s in SEGS:
                    out.append((r, "J_refit", (s,), (s,), f))          # segresnet = S19A parity
            else:
                out.append((r, "parity", ("segresnet",), ("segresnet",), f))
    return out


# ------------------------------------------------------------------------------------------ references + rules
def references(a):
    """{(recipe, arm, target): Series cache_id -> Dice} from earlier experiments."""
    O = lambda k: Path(a[k]).expanduser()
    ref = {}
    pm = pd.read_csv(O("s8a"))
    pm = pm[(pm.backbone == "segresnet") & (pm.split == "train_oof")].pivot(index="cache_id", columns="arm", values="dice")
    s3k = pd.read_csv(O("s3k") / "per_patient.csv"); s3k = s3k[s3k.split == "train_oof"].set_index("cache_id")
    raw = {"segresnet": pm.raw}
    for s in ("nnunet", "resenc", "swin"):
        pp = pd.read_csv(O(s) / "per_patient.csv"); pp = pp[pp.split == "train_oof"].set_index("cache_id")
        raw[s] = pp.raw_dice
        ref[("HGB", "J_seg", s)] = pp.transfer_dice
        ref[("HGB", "J_refit", s)] = pp.refit_dice
    ref[("HGB", "J_seg", "segresnet")] = s3k.B0_rad_dice
    ref[("HGB", "J_refit", "segresnet")] = s3k.B0_rad_dice
    s19a = pd.read_csv(O("s19a") / "per_patient.csv"); s19a = s19a[s19a.split == "train_oof"].set_index("cache_id")
    ref[("ST", "J_seg", "segresnet")] = s19a.ST
    s19b = pd.read_csv(O("s19b") / "per_patient.csv"); s19b = s19b[s19b.split == "train_oof"]
    for s in ("nnunet", "resenc"):
        ref[("ST", "J_seg", s)] = s19b[s19b.segmenter == s].set_index("cache_id").ST
    ref[("ST", "J_seg", "swin")] = pd.read_csv(O("swin") / "per_patient.csv").set_index("cache_id").ST_dice
    for r in ("ST", "HGB"):
        for s in SEGS:
            ref[(r, "raw", s)] = raw[s]
    return ref


def boot(a, b, n=5000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float((m <= 0).mean())


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i])); out[i] = run
    return out


def evaluate(df, ref):
    wide = {}
    for (r, arm, s), g in df.groupby(["recipe", "arm", "target"]):
        wide[(r, arm, s)] = g.set_index("cache_id").dice
    wide.update(ref)
    summ, comp, ver = [], [], dict(rule=RULE)
    for r in sorted(df.recipe.unique()):
        ps = []
        for s in SEGS:
            ids = wide[(r, "J_loso", s)].index if (r, "J_loso", s) in wide else wide[(r, "J_rad_loso", s)].index
            for arm in ("raw", "J_seg", "J_refit", "J_loso", "J_all", "J_rad_loso"):
                if (r, arm, s) in wide:
                    x = wide[(r, arm, s)].reindex(ids).to_numpy(float)
                    summ.append(dict(recipe=r, target=s, arm=arm, n=int(np.isfinite(x).sum()), mean_dice=float(np.nanmean(x)),
                                     fail01=int((x < 0.1).sum()), fail05=int((x < 0.5).sum())))
            main = "J_loso" if (r, "J_loso", s) in wide else "J_rad_loso"
            for other, name in (("raw", "P1"), ("J_refit", "P2"), ("J_seg", "P3")):
                if (r, other, s) in wide:
                    a_ = wide[(r, other, s)].reindex(ids).to_numpy(float); b_ = wide[(r, main, s)].reindex(ids).to_numpy(float)
                    ok = np.isfinite(a_) & np.isfinite(b_)
                    d, lo, hi, p = boot(a_[ok], b_[ok])
                    comp.append(dict(recipe=r, target=s, test=name, compare=f"{main} - {other}", diff=d, ci_lo=lo, ci_hi=hi, p=p))
                    if name == "P1":
                        ps.append(p)
        ph = holm(ps)
        ver[r] = {s: dict(P1_holm_p=float(ph[i]), P1=bool(ph[i] < 0.025)) for i, s in enumerate(SEGS)}
        ver[r]["P1_all"] = bool(all(v["P1"] for v in ver[r].values() if isinstance(v, dict)))
    return pd.DataFrame(summ), pd.DataFrame(comp), ver


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--nnunet", default=str(O / "s6k_nnunet_oof_jury"))
    ap.add_argument("--resenc", default=str(O / "s6k_resenc_oof_jury"))
    ap.add_argument("--swin", default=str(O / "s20a_swin_oof_jury"))
    ap.add_argument("--s8a", default=str(O / "s8a_mask_metrics" / "per_patient.csv"))
    ap.add_argument("--s19a", default=str(O / "s19a_set_jury"))
    ap.add_argument("--s19b", default=str(O / "s19b_set_jury_transfer"))
    ap.add_argument("--folds", default=str(O / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--recipes", default="ST,HGB")
    ap.add_argument("--workers", type=int, default=8, help="0 = in-process (tests)")
    ap.add_argument("--fallback", action="store_true", help="radiomics-only J_loso (only if P1 failed)")
    ap.add_argument("--out", default=str(O / "s21a_pooled_jury"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "decision_rule.json").exists():
        (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any metric
    args = vars(a)
    cols = None
    if a.fallback:
        import s5l_feature_groups as L
        C = json.loads(Path(a.config).expanduser().read_text())
        _, FB, _ = L.arms_features(C)
        cols = [c for c in FB if c not in C["finder_features"]]
    recipes = a.recipes.split(",")
    jobs = jobs_for(recipes, fallback=a.fallback)
    part = out / ("parts_fallback" if a.fallback else "parts"); part.mkdir(exist_ok=True)
    key = lambda j: f"{j[0]}_{j[1]}_{'-'.join(j[3])}_{'+'.join(j[2])}_f{j[4]}"
    todo = [j for j in jobs if not (part / f"{key(j)}.csv").exists()]
    print(f"J1 pooled jury | recipes {recipes} | {len(jobs)} jobs ({len(jobs) - len(todo)} done) | workers {a.workers}",
          flush=True)
    t0 = time.time()
    if a.workers == 0:
        _init(args, 1, cols)
        for i, j in enumerate(todo):
            pd.DataFrame(run_job(j)).to_csv(part / f"{key(j)}.csv", index=False)
    else:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(args, 1, cols)) as ex:
            fut = {ex.submit(run_job, j): j for j in todo}
            for i, fu in enumerate(as_completed(fut)):
                j = fut[fu]
                pd.DataFrame(fu.result()).to_csv(part / f"{key(j)}.csv", index=False)
                print(f"  {i + 1}/{len(todo)} {key(j)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.concat([pd.read_csv(f) for f in sorted(part.glob("*.csv"))], ignore_index=True)
    df.to_csv(out / ("per_patient_fallback.csv" if a.fallback else "per_patient.csv"), index=False)
    ref = references(args)
    par = {}
    for r, arm, refkey in (("HGB", "parity", ("HGB", "J_seg", "segresnet")), ("ST", "J_refit", ("ST", "J_seg", "segresnet"))):
        g = df[(df.recipe == r) & (df.arm == arm) & (df.target == "segresnet")].set_index("cache_id").dice
        if len(g):
            par[r] = float(np.nanmax(np.abs(g - ref[refkey].reindex(g.index))))
    print(f"parity (pool = SegResNet only) max |dDice|: {par}", flush=True)
    summ, comp, ver = evaluate(df[df.arm != "parity"], ref)
    ver["parity"] = par
    sfx = "_fallback" if a.fallback else ""
    summ.to_csv(out / f"summary{sfx}.csv", index=False); comp.to_csv(out / f"comparisons{sfx}.csv", index=False)
    (out / f"verdict{sfx}.json").write_text(json.dumps(ver, indent=1, default=str))
    pd.set_option("display.width", 220)
    print("\n" + summ.pivot_table(index=["recipe", "target"], columns="arm", values="mean_dice").round(4).to_string())
    print("\nDice < 0.1:\n" + summ.pivot_table(index=["recipe", "target"], columns="arm", values="fail01").to_string())
    print("\n" + comp.round(4).to_string(index=False))
    print("\n" + json.dumps({k: v for k, v in ver.items() if k != "rule"}, indent=1, default=str))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
