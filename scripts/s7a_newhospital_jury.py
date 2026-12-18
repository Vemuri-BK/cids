"""S7a (N1): few-click adaptation of the radiomics jury to a NEW hospital.

Question: a hospital receives the pipeline trained on the other hospitals. How much does a doctor have to label
there - one click per patient (5 s) or a full outline (about 45 min) - before the jury chooses blobs as well as it
would with in-hospital training?

Data (CPU, development patients only; the official test set is never read)
    target blobs   S5p candidate tables: SegResNet retrained WITHOUT the hospital (outputs/s5p_loho_pipeline/<H>_table.csv)
    source jury    the S3k recipe (K.fit_arm) on the other hospitals' S3k development tables - identical to the S5p
                   unseen-hospital jury (same seed), checked by a parity test against S5p's per-patient Dice
Design per hospital H in DUKE, ISPY1, ISPY2, NACT
    split          H's patients -> adaptation POOL (50%) and untouched EVALUATION half (50%), seed 0
    N              0, 5, 10, 20, 40 adaptation patients drawn from the pool (capped at the pool size), 5 draws each
                   (draw d uses seed 100 + d; the N patients of draw d are the first N of one permutation)
    labels         click: one simulated click per patient on the blob covering most of the expert tumour; that blob is
                          'tumour', every other blob 'not tumour'; a patient whose blobs all miss the tumour has every
                          blob 'not tumour' (the doctor clicks outside every blob). Doctor time 5 s per patient.
                   full : every blob touching the expert tumour is 'tumour' (S3k labels); doctor time 45 min per patient
    methods        retune : the source jury's model unchanged, keep-threshold re-chosen on the N patients
                            (threshold grid of S3k, highest mean label Dice, ties -> closest to the source threshold)
                   refit  : S3k recipe on the source patients + the N target patients, each target patient counted 5x
                   target : S3k recipe on the N target patients only (N >= 20; descriptive)
Frozen rule (newhospital_rule.json, written before any fit)
    A   Pooled over the four hospitals' evaluation halves, with CLICK labels, at least one of the four pre-named
        tests (retune N=20, retune N=40, refit N=20, refit N=40) shows that adapting helps, against the unadapted
        jury on the same patients. A test passes by
          route 1  mean Dice difference (per-patient Dice averaged over the 5 draws), one-sided paired-bootstrap
                   p-value (5000, seed 0) significant after Holm correction over the four tests at 0.05, or
          route 2  >= 20% fewer patients with Dice < 0.1 (counts averaged over the draws) and mean Dice not lower
                   than unadapted - 0.005
    Descriptive: the full curves (every N, method, label type), click vs full-label gain (target: clicks recover
    >= 50% of the full-label gain at N = 20), per hospital, baselines largest / unadapted / in-hospital / perfect.
    Caveat recorded: holding out ISPY2 leaves ~350 source patients (data-size confound); DUKE / NACT are the cleaner
    new-hospital cases.
Usage (server, vlm env)
    python -u scripts/s7a_newhospital_jury.py --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

HOSPITALS = ["DUKE", "ISPY1", "ISPY2", "NACT"]
NS = [0, 5, 10, 20, 40]
DRAWS = 5
UPWEIGHT = 5
CLICK_S, OUTLINE_S = 5, 45 * 60
TESTS = [("retune", 20), ("retune", 40), ("refit", 20), ("refit", 40)]
RULE = dict(
    A="pooled over the four hospitals' evaluation halves, CLICK labels: at least one of retune N=20, retune N=40, "
      "refit N=20, refit N=40 beats the unadapted jury. Route 1: mean Dice difference (per-patient Dice averaged "
      "over 5 draws), one-sided paired-bootstrap p (5000, seed 0) significant after Holm over the four tests at "
      "0.05. Route 2: >= 20% fewer patients with Dice < 0.1 (counts averaged over draws) and mean Dice >= unadapted "
      "- 0.005",
    split="per hospital 50% adaptation pool / 50% untouched evaluation half, seed 0",
    N="0, 5, 10, 20, 40 (capped at the pool size), 5 draws (seed 100 + draw), nested within a draw",
    labels="click: blob covering most of the expert tumour = tumour, others not; no blob touching the tumour -> all "
           "not tumour (5 s per patient). full: every blob touching the expert tumour (45 min per patient)",
    methods="retune: source model, threshold re-chosen on the N patients (S3k grid, highest mean label Dice, ties "
            "-> closest to the source threshold); refit: S3k recipe on source + N target patients counted 5x; "
            "target: S3k recipe on the N target patients only (N >= 20, descriptive)",
    source="S3k recipe on the other hospitals' S3k development tables, seed = config seed + 1000 + hospital index "
           "(= S5p); parity against S5p loho_B0_rad_dice",
    descriptive="click vs full-label gain (target >= 50% at N = 20); per hospital; baselines largest, unadapted, "
                "in-hospital, perfect",
    caveat="holding out ISPY2 leaves ~350 source patients (data-size confound)",
    data="development patients only; official test never read")


# ----------------------------------------------------------------------------------------------
# labels
# ----------------------------------------------------------------------------------------------
def click_tgt(p):
    """Pseudo-target from one click: the blob covering most of the expert tumour is the whole tumour."""
    I = p["tgt"]["I"]; V = p["tgt"]["V"]
    if p["K"] == 0:
        return dict(I=I.copy(), V=V.copy(), G=1.0)
    if I.max() <= 0:
        return dict(I=np.zeros_like(I), V=V.copy(), G=1.0)
    j = int(np.argmax(I))
    Ic = np.zeros_like(I); Ic[j] = V[j]
    return dict(I=Ic, V=V.copy(), G=float(V[j]))


def relabel(p, kind):
    if kind == "full":
        return p
    q = dict(p); q["tgt"] = click_tgt(p)
    return q


# ----------------------------------------------------------------------------------------------
# adaptation methods
# ----------------------------------------------------------------------------------------------
def retune(arm, model, t_src, adapt):
    """Threshold re-chosen on the adaptation patients (their label Dice), ties -> closest to the source threshold."""
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    best, bt = -1.0, t_src
    for t in sorted(arm.tgrid, key=lambda x: (abs(x - t_src), x)):
        d = np.mean([S.dice_counts(p["tgt"], J.decide_threshold(arm, model, p, t)) for p in adapt])
        if d > best + 1e-12:
            best, bt = d, t
    return float(bt)


def evaluate(arm, model, t, pats):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    return {p["cid"]: S.dice_counts(p["tgt"], J.decide_threshold(arm, model, p, t)) for p in pats}


def _init_worker(n_threads):
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(n_threads)


def _job(job):
    """One (hospital, draw, label kind): every N and method. Returns rows of per-patient Dice."""
    import s3k_radiomics_matched as K
    h, d, kind, src, pool, ev, cols, C, seed, t_src_model = job
    arm0, model0, t0 = t_src_model
    order = np.random.default_rng(100 + d).permutation(len(pool))
    rows, log = [], []
    for N in NS[1:]:
        n = min(N, len(pool))
        adapt = [relabel(pool[i], kind) for i in order[:n]]
        res = {}
        t = retune(arm0, model0, t0, adapt)
        res["retune"] = (evaluate(arm0, model0, t, ev), dict(t=t))
        arm, model, tt, lg = K.fit_arm("refit", cols, src + adapt * UPWEIGHT, C, seed)
        res["refit"] = (evaluate(arm, model, tt, ev), lg)
        if N >= 20 and n >= 20:
            arm, model, tt, lg = K.fit_arm("target", cols, adapt, C, seed)
            res["target"] = (evaluate(arm, model, tt, ev), lg)
        for meth, (dice, lg) in res.items():
            log.append(dict(hospital=h, draw=d, labels=kind, N=N, n_used=n, method=meth, **{k: v for k, v in lg.items()}))
            rows += [dict(hospital=h, draw=d, labels=kind, N=N, n_used=n, method=meth, cache_id=c, dice=v)
                     for c, v in dice.items()]
    return rows, log


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------
def paired_p(x, y, B=5000, seed=0):
    """mean(x - y), 95% CI and one-sided bootstrap p for 'x <= y'."""
    dlt = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(dlt), (B, len(dlt)))
    bs = dlt[idx].mean(1)
    return float(dlt.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], \
        float((np.sum(bs <= 0) + 1) / (B + 1))


def holm(ps, alpha=0.05):
    order = np.argsort(ps); m = len(ps); ok = np.zeros(m, bool)
    for r, i in enumerate(order):
        if ps[i] <= alpha / (m - r):
            ok[i] = True
        else:
            break
    return ok


def rule_a(per, base):
    """per: rows of (cache_id, dice) for one (method, N, click), already averaged over draws; base: unadapted Dice."""
    res = []
    for meth, N in TESTS:
        g = per[(per.method == meth) & (per.N == N) & (per.labels == "click")]
        if g.empty:
            res.append(dict(test=f"{meth} N={N}", available=False)); continue
        m = g.groupby("cache_id").dice.mean()
        fails = g.assign(f=g.dice < 0.1).groupby("draw").f.sum().mean()
        b = base.reindex(m.index)
        diff, ci, p = paired_p(m.to_numpy(), b.to_numpy())
        bf = int((b < 0.1).sum())
        route2 = bool(fails <= 0.8 * bf and diff >= -0.005)
        res.append(dict(test=f"{meth} N={N}", available=True, n=len(m), dice=float(m.mean()), dice_unadapted=float(b.mean()),
                        diff=diff, ci95=ci, p_one_sided=p, fail01=float(fails), fail01_unadapted=bf, route2=route2))
    av = [r for r in res if r["available"]]
    ok = holm(np.array([r["p_one_sided"] for r in av]))
    for r, o in zip(av, ok):
        r["route1_holm"] = bool(o); r["passes"] = bool(o or r["route2"])
    return dict(tests=res, holds=any(r.get("passes", False) for r in res))


# ----------------------------------------------------------------------------------------------
def main(argv=None):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s5p", default=str(ROOT / "outputs" / "s5p_loho_pipeline"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s7a_newhospital_jury"))
    ap.add_argument("--hospitals", default=",".join(HOSPITALS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no_parity", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "newhospital_rule.json").exists():
        (out / "newhospital_rule.json").write_text(json.dumps(RULE, indent=1))     # frozen before any fit
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    s3k, s5p = Path(a.s3k).expanduser(), Path(a.s5p).expanduser()
    dev = [p for s in ("train_oof", "val") for p in J.load_patients(s3k / f"{s}_table.csv", FB, C["forbidden_features"])]
    ref = pd.read_csv(s5p / "per_patient_subsets.csv").set_index("cache_id")
    hs = [h for h in a.hospitals.split(",") if h]
    jobs, base_rows, split_rows = [], [], []
    t0 = time.time()
    for h in hs:
        i = HOSPITALS.index(h)
        seed = C["seed"] + 1000 + i
        src = [p for p in dev if S.collection_of(p["cid"]) != h]
        tgt = J.load_patients(s5p / f"{h}_table.csv", FB, C["forbidden_features"])
        perm = np.random.default_rng(0).permutation(len(tgt))
        cut = len(tgt) // 2
        pool = [tgt[j] for j in perm[:cut]]; ev = [tgt[j] for j in perm[cut:]]
        arm0, model0, t_src, lg0 = K.fit_arm("unadapted", FB, src, C, seed)
        un = evaluate(arm0, model0, t_src, ev)
        par = 0.0 if a.no_parity else max(abs(un[c] - float(ref.loc[c, "loho_B0_rad_dice"])) for c in un)
        print(f"  {h}: source {len(src)} | pool {len(pool)} | evaluation {len(ev)} | parity with S5p {par:.2e}", flush=True)
        if par > 1e-9:
            raise SystemExit(f"{h}: unadapted jury differs from S5p loho_B0_rad (max {par:.3g}) - stop")
        for p in ev:
            r = ref.loc[p["cid"]]
            base_rows.append(dict(hospital=h, cache_id=p["cid"], unadapted=un[p["cid"]],
                                  largest=float(r.largest_dice), perfect=float(r.perfect_dice),
                                  inhospital=float(r.inhospital_B0_rad_dice), segresnet_raw=float(r.segresnet_raw_dice)))
        split_rows += [dict(hospital=h, cache_id=p["cid"], part="pool") for p in pool] + \
                      [dict(hospital=h, cache_id=p["cid"], part="evaluation") for p in ev]
        for d in range(DRAWS):
            for kind in ("click", "full"):
                jobs.append((h, d, kind, src, pool, ev, FB, C, seed, (arm0, model0, t_src)))
    pd.DataFrame(split_rows).to_csv(out / "split.csv", index=False)
    base = pd.DataFrame(base_rows); base.to_csv(out / "baselines.csv", index=False)
    print(f"S7a | {len(jobs)} jobs (hospital x draw x labels) on {a.workers} workers", flush=True)
    rows, logs = [], []
    if a.workers <= 1:
        it = map(_job, jobs); ex = None
    else:                                    # spawn (not fork): forked OpenMP children can deadlock
        import multiprocessing as mp
        ex = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                 initargs=(max(1, (os.cpu_count() or 2) // a.workers),))
        it = ex.map(_job, jobs)
    for k, (r, lg) in enumerate(it, 1):
        rows += r; logs += lg
        if k % 5 == 0 or k == len(jobs):
            print(f"  {k}/{len(jobs)} jobs | {(time.time() - t0) / 60:.1f} min", flush=True)
    if ex is not None:
        ex.shutdown()
    per = pd.DataFrame(rows); per.to_csv(out / "per_patient.csv", index=False)
    pd.DataFrame(logs).to_csv(out / "fit_log.csv", index=False)

    b = base.set_index("cache_id")
    curve = (per.groupby(["labels", "method", "N", "cache_id"]).dice.mean().reset_index()
             .groupby(["labels", "method", "N"]).dice.mean().unstack("N"))
    curve.to_csv(out / "curve_pooled.csv")
    by_h = (per.groupby(["hospital", "labels", "method", "N", "cache_id"]).dice.mean().reset_index()
            .groupby(["hospital", "labels", "method", "N"]).dice.mean().unstack("N"))
    by_h.to_csv(out / "curve_by_hospital.csv")
    claims = dict(A=rule_a(per, b.unadapted))
    # click vs full-label gain at N = 20 (descriptive)
    gains = {}
    for meth in ("retune", "refit"):
        g = {}
        for kind in ("click", "full"):
            x = per[(per.method == meth) & (per.N == 20) & (per.labels == kind)].groupby("cache_id").dice.mean()
            g[kind] = float(x.mean() - b.unadapted.reindex(x.index).mean())
        gains[meth] = dict(click_gain=g["click"], full_gain=g["full"],
                           click_share=(g["click"] / g["full"]) if g["full"] > 0 else None,
                           doctor_minutes_click=20 * CLICK_S / 60, doctor_minutes_full=20 * OUTLINE_S / 60)
    claims["click_vs_full_N20"] = gains
    claims["baselines_pooled"] = {c: float(base[c].mean()) for c in
                                  ("segresnet_raw", "largest", "unadapted", "inhospital", "perfect")}
    claims["baselines_by_hospital"] = base.groupby("hospital")[["largest", "unadapted", "inhospital", "perfect"]].mean().round(4).to_dict()
    (out / "claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 220)
    print("\nbaselines on the evaluation halves (mean Dice):")
    print(base.groupby("hospital")[["segresnet_raw", "largest", "unadapted", "inhospital", "perfect"]].mean().round(3).to_string())
    print("pooled:", {k: round(v, 3) for k, v in claims["baselines_pooled"].items()})
    print("\npooled curve (mean Dice on the evaluation halves; columns = N adaptation patients; N=0 is", round(b.unadapted.mean(), 4), "):")
    print(curve.round(4).to_string())
    print("\nper hospital:")
    print(by_h.round(4).to_string())
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
