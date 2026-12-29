"""S24A: ONE run of the frozen two-mode system on the MAMA-MIA test split (306), SegResNet part (plan v4, Section 4b).

Plan v4 (29 Dec 2026, option C), fixed before this script was run:
  AUTOMATIC mode  Finder (SegResNet-100) -> Relational Jury                 (frozen S22A relational_jury.pt)
  ASSISTED mode   Finder -> Independent Jury (B0_rad, s3o frozen) -> Self-Check (Model D, 7 + 6 signals, target
                  Dice < 0.1, fitted HERE on the Independent Jury's out-of-fold signals of all 1,080 training patients)
                  -> top 10% get help: Choose (A = jury mask, B / C = best / second rejected blob; simulated reader
                  picks the best option if its Dice >= 0.5, else 'none') -> Click (deepest interior point of the expert
                  tumour, S3t click; Finder blob within 5 mm, else frozen nnInteractive v1.0 on post1)
  E1 (primary)    mean Dice, Relational Jury - raw SegResNet mask; paired patient bootstrap 5,000; CI lower > 0
  E2 (primary)    complete failures (Dice < 0.1) after Choose / Click on the 10% queue vs the same pipeline with no
                  help; paired bootstrap 95% CI of the count difference, upper < 0
  Holm over E1, E2. Everything else is secondary (no pass / fail): both juries in both roles, Basic Self-Check,
  Click-only, budgets 5 / 10 / 15 / 20 / 30 / 100%, Dice / Jaccard / HD95 / NSD@2mm, exact McNemar, Self-Check capture
  and AUROC, answers (size, AJCC category, weighted kappa, per class, always-T2, volume, error types), comparators
  (raw, largest component, keep-all), per hospital, Tsai & Lee comparison (poor masks caught at 52% referral),
  CPU runtime of the plug-in.
Disclosure: the MAMA-MIA test split was scored in November 2026 with earlier, discarded pipeline versions (S3o / S3t).
Yunnan and AMBL remain the untouched tests. Nothing below may change after this run.

Steps
  --step freeze  cids env, CPU. Test images / masks NOT read. Checks: b0_rad.pkl md5 = S3o manifest; relational_jury.pt,
                 self_check.pkl, basic_self_check.pkl md5 = S22A manifest; frozen Relational Jury reproduces S19A
                 validation Dice for all 120; the Self-Check signal code reproduces S11E.2's out-of-fold Model D risk
                 for all 1,080. Fits indep_self_check.pkl (D) and indep_basic_self_check.pkl; writes frozen/manifest.json
                 (md5 of every model and input, plan file md5 if --plan) and test_plan.json.
  --step nni     nnInteractive env, GPU. For every test patient whose S3t deep click is more than 5 mm from every
                 SegResNet blob: one nnInteractive point on post1 -> nni_masks/<id>.npz, nni_clicks.csv (resumable).
  --step test    cids env, CPU. Runs ONCE (done.json); refuses if any frozen input changed. All parity checks run
                 before any metric is written or printed.
Usage (server)
  source ~/venvs/cids/bin/activate
  OMP_NUM_THREADS=1 python -u scripts/s24a_mama_test.py --step freeze --plan docs/prereg/external_evaluation_plan.md
  source ~/venvs/nni/bin/activate
  CUDA_VISIBLE_DEVICES=0 python -u scripts/s24a_mama_test.py --step nni
  source ~/venvs/cids/bin/activate
  OMP_NUM_THREADS=1 python -u scripts/s24a_mama_test.py --step test --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.30, 1.0]
PRIMARY_BUDGET = 0.10
CLICK_MM = 5.0
CHOOSE_CUT = 0.5
TSAI_LEE_SHARE = 159 / 306          # Tsai & Lee (BSPC 2026) referred 159 of the same 306 test patients
NONE = "none"
STAGES = ["T0", "T1", "T2", "T3"]
PLAN = dict(
    version="external evaluation plan v4, 29 Dec 2026, Section 4b (MAMA-MIA test, secondary, disclosed)",
    automatic="Finder -> Relational Jury (relational_jury.pt)",
    assisted="Finder -> Independent Jury (b0_rad.pkl) -> Self-Check D (indep_self_check.pkl) top 10% -> Choose "
             "(best of A/B/C if Dice >= 0.5, else none) -> Click (5 mm Finder blob, else nnInteractive v1.0 post1)",
    E1="mean Dice Relational Jury - raw SegResNet; paired bootstrap 5000, seed 0; PASS if CI lower > 0",
    E2="Dice<0.1 count after Choose/Click (10%) - no help; paired bootstrap 5000; PASS if CI upper < 0",
    holm="over E1, E2", budgets=BUDGETS, bootstrap=5000, seed=0,
    disclosure="Methods and rules were developed on training out-of-fold and validation data and frozen; the test "
               "split was used only for frozen confirmatory runs, although earlier, discarded pipeline versions had "
               "been scored on it.")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------ pure functions
def boot_mean_diff(x, y, n=5000, seed=0):
    """Paired patient bootstrap of mean(x - y): (diff, lo, hi, two-sided p)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(max(p, 1.0 / n))


def boot_count_diff(after_fail, before_fail, n=5000, seed=0):
    """Paired bootstrap of sum(after - before) for 0/1 failure indicators: (diff, lo, hi, two-sided p)."""
    d = np.asarray(after_fail, int) - np.asarray(before_fail, int)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].sum(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return int(d.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(max(p, 1.0 / n))


def mcnemar_exact(after_fail, before_fail):
    """Exact McNemar on discordant pairs: rescued (fail -> ok) vs new (ok -> fail)."""
    from scipy.stats import binomtest
    a, b = np.asarray(after_fail, bool), np.asarray(before_fail, bool)
    rescued, new = int((b & ~a).sum()), int((~b & a).sum())
    p = 1.0 if rescued + new == 0 else float(binomtest(min(rescued, new), rescued + new, 0.5).pvalue)
    return dict(rescued=rescued, new=new, p=p)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def review(risk, cid, frac):
    """Top round(frac * N) by risk (empty = +inf first), ties by cache_id (= s11e.review)."""
    n = int(round(frac * len(risk)))
    order = np.lexsort((np.asarray(cid), -np.asarray(risk, float)))
    sel = np.zeros(len(risk), bool)
    sel[order[:n]] = True
    return sel


def options(c, G):
    """c: one patient's candidates (k, inter_vox, size_vox, score, kept). -> ({A,B,C: Dice}, {A,B,C: [k...]})."""
    def sd(I, V):
        s = float(np.sum(V)) + float(G)
        return 0.0 if s == 0 else 2.0 * float(np.sum(I)) / s
    kept = c[c.kept]
    rej = c[~c.kept].sort_values(["score", "k"], ascending=[False, True])
    dice, ks = {"A": sd(kept.inter_vox, kept.size_vox) if len(kept) else 0.0}, {"A": sorted(int(k) for k in kept.k)}
    for name, (_, r) in zip(["B", "C"], rej.iterrows()):
        dice[name], ks[name] = sd([r.inter_vox], [r.size_vox]), [int(r.k)]
    return dice, ks


def choose(opts, cut=CHOOSE_CUT):
    """Simulated reader: the shown option with the highest Dice if that Dice >= cut, else 'none' (ties: A < B < C)."""
    best = max(opts, key=lambda k: (opts[k], -ord(k[0])))
    return best if opts[best] >= cut else NONE


def after_help(before, opt_dice, click_dice, click_src, sel, use_choose):
    """Final Dice and the source of the final mask per patient. Outside the queue: the jury mask ('A')."""
    d = np.asarray(before, float).copy()
    src = np.array(["A"] * len(d), object)
    clicked = np.zeros(len(d), bool)
    for i in np.flatnonzero(sel):
        pick = choose(opt_dice[i]) if use_choose else NONE
        if pick == NONE:
            d[i], src[i], clicked[i] = click_dice[i], click_src[i], True
        else:
            d[i], src[i] = opt_dice[i][pick], pick
    return d, src, clicked


def summary_row(name, before, d, sel, clicked):
    n = int(sel.sum())
    return dict(arm=name, queued=n, mean_dice=float(np.mean(d)), fail01=int((d < 0.1).sum()),
                fail05=int((d < 0.5).sum()), clicks=int(clicked.sum()),
                resolved_by_choice=float((n - clicked.sum()) / n) if n else float("nan"),
                harmed=int((sel & (d < np.asarray(before) - 0.05)).sum()))


def stage_code(s):
    return STAGES.index(s) if s in STAGES else -1


def answer_block(name, a, e):
    """a, e: per-patient frames (diameter_mm, t_stage, volume_ml) for a mask and the expert. -> metrics dict."""
    from sklearn.metrics import cohen_kappa_score
    ok_size = (a.diameter_mm - e.diameter_mm).abs() <= 5.0
    ok_vol = (a.volume_ml - e.volume_ml).abs() <= 0.20 * e.volume_ml.clip(lower=1e-6)
    ca, ce = a.t_stage.map(stage_code), e.t_stage.map(stage_code)
    r = dict(mask=name, n=len(e), size_within_5mm=float(ok_size.mean()), category_correct=float((ca == ce).mean()),
             kappa_linear=float(cohen_kappa_score(ce, ca, labels=[0, 1, 2, 3], weights="linear")),
             volume_within_20pct=float(ok_vol.mean()), under_staged=int((ca < ce).sum()), over_staged=int((ca > ce).sum()))
    for s in ("T1", "T2", "T3"):
        m = e.t_stage == s
        r[f"acc_{s}"] = float((a.t_stage[m] == s).mean()) if m.any() else float("nan")
        r[f"n_{s}"] = int(m.sum())
    return r


def error_types(name, dice, a, e):
    """Wrong object first (empty mask, wrong lesion), then category and size errors for the rest."""
    dice = np.asarray(dice, float)
    empty = (a.volume_ml.to_numpy() == 0)
    wrong = (~empty) & (dice < 0.1)
    rest = ~(empty | wrong)
    ca, ce = a.t_stage.map(stage_code).to_numpy(), e.t_stage.map(stage_code).to_numpy()
    size_bad = (a.diameter_mm - e.diameter_mm).abs().to_numpy() > 5.0
    return dict(mask=name, missed_empty=int(empty.sum()), wrong_lesion=int(wrong.sum()),
                under_staged=int((rest & (ca < ce)).sum()), over_staged=int((rest & (ca > ce)).sum()),
                size_error_gt5mm_same_category=int((rest & (ca == ce) & size_bad).sum()),
                correct=int((rest & (ca == ce) & ~size_bad).sum()))


# ------------------------------------------------------------------------------------------ inputs
def paths(a):
    O = Path(a.outputs).expanduser()
    return dict(
        s3k=O / "s3k_radiomics", s3n_scores=O / "s3n_qc" / "jury_scores.csv",
        s11e2_risks=O / "s11e2_dual_qc" / "risks.csv", s8a=O / "s8a_mask_metrics" / "per_patient.csv",
        b0_rad=O / "s3o_final" / "frozen" / "b0_rad.pkl", s3o_manifest=O / "s3o_final" / "frozen" / "manifest.json",
        test_table=O / "s3o_final" / "test" / "test_table.csv", s3o_pp=O / "s3o_final" / "test" / "per_patient.csv",
        s22a=O / "s22a_relational_pipeline" / "frozen", s19a_pp=O / "s19a_set_jury" / "per_patient.csv",
        s3t=O / "s3t_test" / "outcomes.csv", cases=O / "s3f_jury_masks" / "s3f_jury" / "cases",
        geometry=O / "s5a_answers" / "geometry.json", config=ROOT / "configs" / "s3i_subset_jury.json",
        splits=Path(a.splits).expanduser())


def load_relational(f):
    import torch
    import s19a_set_jury as Z
    d = torch.load(f, map_location="cpu", weights_only=False)
    models = []
    for st, mu, sd in zip(d["states"], d["mu"], d["sd"]):
        net = Z.make_net(len(d["cols"]), True)
        net.load_state_dict(st); net.eval()
        models.append((net, mu, sd))
    return models, float(d["threshold"]), list(d["cols"])


def relational_scores(models, pats, cols):
    import s22a_relational_pipeline as R
    return R.predict(models, pats, cols)


def relational_kept(pats, sc, t):
    import s19a_set_jury as Z
    import s3i_subset_jury as S
    return {p["cid"]: Z.decide(p, sc.get(p["cid"]), t, S.keep_threshold) for p in pats}


def b0_scores(fr, pats):
    import s3j_selection_tradeoff as J
    sc, keep = {}, {}
    for p in pats:
        if p["K"]:
            sc[p["cid"]] = np.asarray(fr["arm"].scores(fr["model"], p), float)
            keep[p["cid"]] = J.decide_threshold(fr["arm"], fr["model"], p, fr["threshold"])
        else:
            sc[p["cid"]], keep[p["cid"]] = np.zeros(0), np.zeros(0, bool)
    return sc, keep


def cand_frame(table, pats, sc, keep, t):
    """Candidate rows with the jury's score / threshold / kept (s18a.signals_table format)."""
    rows = []
    for p in pats:
        for k, s_, kp in zip(p["k"], sc[p["cid"]], keep[p["cid"]]):
            rows.append(dict(cache_id=p["cid"], k=int(k), score=float(s_), threshold=float(t), kept=bool(kp)))
    js = pd.DataFrame(rows, columns=["cache_id", "k", "score", "threshold", "kept"])
    base = table[table.k >= 0][["cache_id", "k", "rank", "size_vox", "inter_vox", "seg_prob_mean", "seg_prob_max"]]
    return base.merge(js, on=["cache_id", "k"], how="inner", validate="one_to_one")


def apply_check(pkl, sig):
    d = pickle.loads(Path(pkl).read_bytes())
    r = np.full(len(sig), np.inf)
    ne = (sig.is_empty == 0).to_numpy()
    if ne.any():
        r[ne] = d["model"].predict_proba(sig.loc[ne, d["cols"]].to_numpy(float))[:, 1]
    return r


# ------------------------------------------------------------------------------------------ step freeze
def indep_oof_signals(P):
    import s18a_qc_transfer as Q
    tab = pd.read_csv(P["s3k"] / "train_oof_table.csv")
    js = pd.read_csv(P["s3n_scores"])
    js = js[js.split == "train_oof"][["cache_id", "k", "score", "threshold", "kept"]]
    cand = tab[tab.k >= 0][["cache_id", "k", "rank", "size_vox", "seg_prob_mean", "seg_prob_max"]].merge(
        js, on=["cache_id", "k"], how="inner", validate="one_to_one")
    s3k = pd.read_csv(P["s3k"] / "per_patient.csv")
    d = s3k[s3k.split == "train_oof"].set_index("cache_id").B0_rad_dice
    pm = pd.read_csv(P["s8a"])
    pm = pm[(pm.backbone == "segresnet") & (pm.split == "train_oof")].pivot(index="cache_id", columns="arm", values="dice")
    pp = pd.DataFrame(dict(cache_id=d.index, raw_dice=pm.raw.reindex(d.index).to_numpy(), dice=d.to_numpy()))
    folds = dict(pd.read_csv(P["s3k"] / "folds.csv")[["cache_id", "outer_fold"]].values)
    return Q.signals_table(cand, pp, folds)


def step_freeze(a, out):
    import torch
    import s18a_qc_transfer as Q
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    from s11e_qc_rejection import BASE, NEW
    torch.set_num_threads(a.threads)
    P = paths(a)
    fz = out / "frozen"; fz.mkdir(parents=True, exist_ok=True)
    # 1) md5 of the frozen juries and the Relational Self-Checks
    m3o = json.loads(P["s3o_manifest"].read_text())
    if md5(P["b0_rad"]) != m3o["models"]["B0_rad"]["md5"]:
        raise SystemExit("b0_rad.pkl differs from the S3o manifest")
    m22 = json.loads((P["s22a"] / "manifest.json").read_text())
    for n in ("relational_jury.pt", "self_check.pkl", "basic_self_check.pkl"):
        if md5(P["s22a"] / n) != m22[n]["md5"]:
            raise SystemExit(f"{n} differs from the S22A manifest")
    print("md5 OK: b0_rad.pkl (S3o), relational_jury.pt / self_check.pkl / basic_self_check.pkl (S22A)", flush=True)
    # 2) frozen Relational Jury reproduces S19A validation
    C = json.loads(P["config"].read_text())
    models, t, cols = load_relational(P["s22a"] / "relational_jury.pt")
    val = J.load_patients(P["s3k"] / "val_table.csv", cols, C["forbidden_features"])
    keep = relational_kept(val, relational_scores(models, val, cols), t)
    vd = pd.Series({p["cid"]: S.dice_counts(p["tgt"], keep[p["cid"]]) for p in val})
    ref = pd.read_csv(P["s19a_pp"]); ref = ref[ref.split == "val"].set_index("cache_id").ST
    bad = int(((vd - ref.reindex(vd.index)).abs() > 1e-9).sum())
    print(f"Relational Jury (threshold {t}): validation Dice {vd.mean():.4f}; differs from S19A for {bad} of {len(vd)}",
          flush=True)
    if bad:
        raise SystemExit("PARITY FAILED: frozen Relational Jury does not reproduce S19A validation (threads?)")
    # 3) Independent Jury Self-Check: signal code must reproduce S11E.2's out-of-fold Model D risk
    sig = indep_oof_signals(P)
    ref = pd.read_csv(P["s11e2_risks"], index_col=0).reindex(sig.index)
    mine = Q.cross_risk(sig, sig, BASE + NEW, "fail01")
    theirs = ref["D"].to_numpy(float)
    inf_ok = np.array_equal(np.isinf(mine), np.isinf(theirs))
    fin = np.isfinite(mine) & np.isfinite(theirs)
    worst = float(np.abs(mine[fin] - theirs[fin]).max()) if fin.any() else 0.0
    print(f"Self-Check parity vs S11E.2 Model D (1,080 out-of-fold): max |diff| {worst:.2e}, empty pattern equal "
          f"{inf_ok}; Dice<0.1 {int(sig.fail01.sum())}", flush=True)
    if worst > 1e-9 or not inf_ok or int(sig.fail01.sum()) != 60:
        raise SystemExit("PARITY FAILED: Self-Check signals do not reproduce S11E.2 Model D")
    man = {}
    ne = sig[sig.is_empty == 0]
    for name, cc, target in (("indep_self_check", BASE + NEW, "fail01"), ("indep_basic_self_check", BASE, "fail05")):
        m = Q.lr().fit(ne[cc].to_numpy(float), ne[target].to_numpy())
        fp = fz / f"{name}.pkl"
        fp.write_bytes(pickle.dumps(dict(model=m, cols=cc, target=target, empty_first=True,
                                         trained_on="Independent Jury out-of-fold signals, 1,080 training patients")))
        man[f"{name}.pkl"] = dict(md5=md5(fp), cols=cc, target=target)
    inputs = {k: P[k] for k in ("b0_rad", "test_table", "s3o_pp", "s3t")}
    inputs.update({n: P["s22a"] / n for n in ("relational_jury.pt", "self_check.pkl", "basic_self_check.pkl")})
    man["inputs"] = {k: dict(path=str(v), md5=md5(v)) for k, v in inputs.items()}
    if a.plan:
        man["plan"] = dict(path=str(Path(a.plan).expanduser()), md5=md5(Path(a.plan).expanduser()))
    man["relational_threshold"], man["threads"] = t, a.threads
    man["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    man["note"] = "frozen before any S24A test metric; test images and masks not read by this step"
    (fz / "manifest.json").write_text(json.dumps(man, indent=1))
    (out / "test_plan.json").write_text(json.dumps(PLAN, indent=1))
    print(json.dumps({k: v["md5"] if isinstance(v, dict) and "md5" in v else v for k, v in man.items()
                      if k != "inputs"}, indent=1))
    print(f"FROZEN -> {fz} (test not read)")


# ------------------------------------------------------------------------------------------ step nni
def click_table(P):
    oc = pd.read_csv(P["s3t"])
    oc = oc[(oc.split == "test") & (oc.click == "deep")].drop_duplicates("cache_id").set_index("cache_id")
    oc["route"] = np.where(oc.cn_dist_mm.fillna(np.inf) <= CLICK_MM, "blob", "nni")
    return oc


def step_nni(a, out):
    import os
    import inspect
    import torch
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    import s5m_click_baselines as M
    if not (out / "frozen" / "manifest.json").exists():
        raise SystemExit("run --step freeze first")
    P = paths(a)
    oc = click_table(P)
    ids = sorted(oc.index[oc.route == "nni"])
    pth = dict(require_cases(pd.read_csv(P["splits"]), find_cache_root(str(Path(a.cache_root).expanduser())), "test"))
    md = out / "nni_masks"; md.mkdir(exist_ok=True)
    f = out / "nni_clicks.csv"
    done = set(pd.read_csv(f).cache_id) if f.exists() else set()
    todo = [c for c in ids if c not in done]
    print(f"S24A nni | {len(ids)} test patients with the click > {CLICK_MM} mm from every Finder blob "
          f"({len(ids) - len(todo)} done)", flush=True)
    want = dict(device=torch.device("cuda:0"), use_torch_compile=False, verbose=False, torch_n_threads=os.cpu_count(),
                do_autozoom=True, use_pinned_memory=True)
    sig = inspect.signature(nnInteractiveInferenceSession.__init__).parameters
    s = nnInteractiveInferenceSession(**{k: v for k, v in want.items() if k in sig})
    s.initialize_from_trained_model_folder(str(Path(a.nni_model).expanduser()))
    t0 = time.time()
    for i, cid in enumerate(todo):
        img, gt = load_case(pth[cid])
        p = tuple(int(v) for v in json.loads(oc.loc[cid, "click_xyz"]))
        t = time.time()
        m = M.nni_mask(s, img[1], p)
        sec = time.time() - t
        np.savez_compressed(md / f"{cid}.npz", mask=m.astype(np.uint8))
        g = gt > 0
        sm = int(m.sum()) + int(g.sum())
        pd.DataFrame([dict(cache_id=cid, dice=0.0 if sm == 0 else 2.0 * int((m & g).sum()) / sm, seconds=sec,
                           click_xyz=json.dumps(list(p)))]).to_csv(f, mode="a", header=not f.exists(), index=False)
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"-> {f}")


# ------------------------------------------------------------------------------------------ step test
def metric_job(job):
    import s5a_answers as A
    from cids.data.cache import load_case
    from cids.eval.metrics import hd95, nsd
    cid, cache_path, case_path, nni_path, masks, ax = job
    img, lbl = load_case(cache_path)
    gt, body = lbl > 0, img[1] > 0
    lab = np.load(case_path)["lab"]
    if lab.shape != gt.shape:
        raise ValueError(f"{cid}: component map {lab.shape} vs label {gt.shape}")
    built = {"expert": gt, "raw": lab > 0}
    if lab.max() > 0:
        built["largest"] = lab == (int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)
    else:
        built["largest"] = np.zeros_like(gt)
    for name, ks in masks.items():
        built[name] = np.isin(lab, ks) if ks else np.zeros_like(gt)
    if nni_path:
        built["nni"] = np.load(nni_path)["mask"] > 0
    out = dict(cache_id=cid)
    for name, m in built.items():
        sm = int(m.sum()) + int(gt.sum())
        out[f"{name}_dice"] = 0.0 if sm == 0 else 2.0 * int((m & gt).sum()) / sm
        out[f"{name}_hd95"] = hd95(m, gt)
        out[f"{name}_nsd"] = nsd(m, gt, 2.0)
        for q, v in A.answers(m, body, ax).items():
            if q in ("volume_ml", "diameter_mm", "t_stage"):
                out[f"{name}_{q}"] = v
    return out


def answers_of(res, name):
    return pd.DataFrame(dict(diameter_mm=res[f"{name}_diameter_mm"].to_numpy(float),
                             t_stage=res[f"{name}_t_stage"].to_numpy(), volume_ml=res[f"{name}_volume_ml"].to_numpy(float)))


def per_source(res, jury, src, field):
    """Value of `field` for the final mask whose source is A/B/C (jury-specific), Cn or nni."""
    col = {s: (f"{jury}_{s}_{field}" if s in ("A", "B", "C") else f"{s}_{field}") for s in ("A", "B", "C", "Cn", "nni")}
    return np.array([res[col[s]].iloc[i] for i, s in enumerate(src)], dtype=object)


def parity_checks(res, cid, d_ind, d_rel, d_all, oc, ref, opts, nn, need, tol=1e-6):
    """Every table / stored Dice must equal the Dice of the mask rebuilt from the component maps."""
    pairs = [("Independent Jury", d_ind, "ind_A_dice"), ("Relational Jury", d_rel, "rel_A_dice"),
             ("keep-all", d_all, "keep_all_dice"), ("Cn blob (S3t)", oc.Cn_dice.to_numpy(float), "Cn_dice"),
             ("S3o B0_rad", ref.B0_rad_dice.to_numpy(float), "ind_A_dice")]
    for j in ("ind", "rel"):
        for o in ("B", "C"):
            pairs.append((f"{j} option {o}", np.array([opts[j][i][0].get(o, np.nan) for i in range(len(cid))]),
                          f"{j}_{o}_dice"))
    for name, x, col in pairs:
        x = np.asarray(x, float)
        has = np.isfinite(x)
        if not has.any():
            continue
        diff = np.abs(x[has] - res[col].to_numpy(float)[has])
        if diff.max() > tol:
            raise SystemExit(f"PARITY FAILED: {name}: stored Dice differs from the rebuilt mask (max {diff.max():.2e})")
    if need:
        ids = [c for c in cid if c in need]
        diff = np.abs(nn.dice.reindex(ids).to_numpy(float) - res.loc[ids, "nni_dice"].to_numpy(float))
        if diff.max() > tol:
            raise SystemExit(f"PARITY FAILED: nnInteractive Dice differs between steps (max {diff.max():.2e})")


def step_test(a, out):
    import torch
    import s18a_qc_transfer as Q
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    torch.set_num_threads(a.threads)
    P = paths(a)
    fz, done_f = out / "frozen", out / "done.json"
    if not (fz / "manifest.json").exists() or not (out / "test_plan.json").exists():
        raise SystemExit("run --step freeze first")
    if done_f.exists():
        raise SystemExit(f"{done_f} exists: the MAMA-MIA test split is evaluated once")
    man = json.loads((fz / "manifest.json").read_text())
    for k, v in man["inputs"].items():
        if md5(v["path"]) != v["md5"]:
            raise SystemExit(f"frozen input {k} changed after freezing (md5 mismatch)")
    for n in ("indep_self_check.pkl", "indep_basic_self_check.pkl"):
        if md5(fz / n) != man[n]["md5"]:
            raise SystemExit(f"{n} changed after freezing")
    C = json.loads(P["config"].read_text())
    table = pd.read_csv(P["test_table"])
    fr = pickle.loads(P["b0_rad"].read_bytes())
    models, t_rel, cols = load_relational(P["s22a"] / "relational_jury.pt")
    pi = J.load_patients(P["test_table"], fr["features"], C["forbidden_features"])
    pr = J.load_patients(P["test_table"], cols, C["forbidden_features"])
    cid = np.array([p["cid"] for p in pi])
    if list(cid) != [p["cid"] for p in pr] or len(cid) != a.expect_n:
        raise SystemExit(f"test patients: {len(cid)} (expected {a.expect_n}, same order for both juries)")
    # juries (timed: CPU runtime of the plug-in)
    rt = {}
    t0 = time.perf_counter(); sc_i, kp_i = b0_scores(fr, pi); rt["independent_jury_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); sc_r = relational_scores(models, pr, cols)
    kp_r = relational_kept(pr, sc_r, t_rel); rt["relational_jury_s"] = time.perf_counter() - t0
    sc_r = {p["cid"]: np.asarray(sc_r.get(p["cid"], np.zeros(0)), float) for p in pr}
    ref = pd.read_csv(P["s3o_pp"], dtype={"B0_rad_subset": str}).set_index("cache_id").reindex(cid)
    import s3n_qc_review as N
    bad = [p["cid"] for p in pi if set(int(k) for k in p["k"][kp_i[p["cid"]]]) != N.kept_from_subset(ref.loc[p["cid"], "B0_rad_subset"])]
    if bad:
        raise SystemExit(f"PARITY FAILED: frozen B0_rad does not reproduce S3o test kept sets ({len(bad)}: {bad[:5]})")
    tgt = {p["cid"]: p for p in pi}
    d_ind = np.array([S.dice_counts(tgt[c]["tgt"], kp_i[c]) for c in cid])
    d_rel = np.array([S.dice_counts(tgt[c]["tgt"], kp_r[c]) for c in cid])
    d_all = np.array([S.dice_counts(tgt[c]["tgt"], np.ones(tgt[c]["K"], bool)) for c in cid])
    # click outcomes
    oc = click_table(P).reindex(cid)
    if oc.click_xyz.isna().any():
        raise SystemExit("S3t deep clicks missing for some test patients")
    nn = pd.read_csv(out / "nni_clicks.csv").set_index("cache_id") if (out / "nni_clicks.csv").exists() else pd.DataFrame()
    need = set(oc.index[oc.route == "nni"])
    if need - set(nn.index):
        raise SystemExit(f"{len(need - set(nn.index))} patients need nnInteractive: run --step nni first")
    # masks to rebuild: juries, keep-all, options B/C of each jury, Cn
    cand = {"ind": cand_frame(table, pi, sc_i, kp_i, fr["threshold"]), "rel": cand_frame(table, pr, sc_r, kp_r, t_rel)}
    G = table.groupby("cache_id").gt_vox.first()
    opts = {}
    for j, cf in cand.items():
        by = dict(tuple(cf.groupby("cache_id")))
        opts[j] = [options(by[c], G[c]) if c in by else ({"A": 0.0}, {"A": []}) for c in cid]
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    pth = dict(require_cases(pd.read_csv(P["splits"]), root, "test"))
    cdir = K.cases_dir(P["cases"])
    ax = int(json.loads(P["geometry"].read_text())["lr_axis"])
    jobs = []
    for i, c in enumerate(cid):
        mk = {"keep_all": [int(k) for k in tgt[c]["k"]], "Cn": [int(oc.loc[c, "cn_k"])] if oc.loc[c, "cn_k"] > 0 else []}
        for j in ("ind", "rel"):
            for o, ks in opts[j][i][1].items():
                mk[f"{j}_{o}"] = ks
        jobs.append((c, str(pth[c]), str(cdir / f"{c}.npz"),
                     str(out / "nni_masks" / f"{c}.npz") if c in need else "", mk, ax))
    t0 = time.time()
    from multiprocessing import Pool
    met = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(metric_job, jobs, chunksize=2)):
            met.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"  masks / metrics {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    res = pd.DataFrame(met).set_index("cache_id").reindex(cid)
    # ---- parity checks (before any metric is written)
    parity_checks(res, cid, d_ind, d_rel, d_all, oc, ref, opts, nn, need)
    print("PARITY OK: both juries, keep-all, options B / C, Cn blob, nnInteractive, S3o B0_rad", flush=True)
    # ---- Self-Check risks
    raw = res.raw_dice.to_numpy(float)
    pp = {j: pd.DataFrame(dict(cache_id=cid, raw_dice=raw, dice=d)) for j, d in (("ind", d_ind), ("rel", d_rel))}
    sig = {j: Q.signals_table(cand[j], pp[j], {c: -1 for c in cid}) for j in ("ind", "rel")}
    t0 = time.perf_counter()
    R = {("ind", "self_check"): apply_check(fz / "indep_self_check.pkl", sig["ind"]),
         ("ind", "basic"): apply_check(fz / "indep_basic_self_check.pkl", sig["ind"]),
         ("rel", "self_check"): apply_check(P["s22a"] / "self_check.pkl", sig["rel"]),
         ("rel", "basic"): apply_check(P["s22a"] / "basic_self_check.pkl", sig["rel"])}
    rt["self_checks_s"] = time.perf_counter() - t0
    click_d = np.where(oc.route == "blob", res.Cn_dice, res.get("nni_dice", pd.Series(np.nan, index=res.index)))
    click_src = np.where(oc.route == "blob", "Cn", "nni")
    before = {"ind": d_ind, "rel": d_rel}
    # ---- pipelines (all budgets, both juries, both checks, Choose-then-Click and Click-only)
    rows, finals = [], {}
    for j in ("ind", "rel"):
        rows.append(dict(jury=j, check="none", budget=0.0, **summary_row("no help", before[j], before[j],
                                                                          np.zeros(len(cid), bool), np.zeros(len(cid), bool))))
        od = [o[0] for o in opts[j]]
        for chk in ("self_check", "basic"):
            for b in BUDGETS:
                sel = review(R[(j, chk)], cid, b)
                for use_choose, nm in ((True, "Choose, else Click"), (False, "Click only")):
                    d, src, ck = after_help(before[j], od, click_d, click_src, sel, use_choose)
                    rows.append(dict(jury=j, check=chk, budget=b, **summary_row(nm, before[j], d, sel, ck)))
                    finals[(j, chk, b, use_choose)] = (d, src, sel, ck)
        for b in BUDGETS:
            sel = review(-before[j], cid, b)
            d, src, ck = after_help(before[j], od, click_d, click_src, sel, False)
            rows.append(dict(jury=j, check="oracle (lowest Dice)", budget=b, **summary_row("Click only", before[j], d, sel, ck)))
            n = int(round(b * len(cid)))
            rows.append(dict(jury=j, check="random (expected)", budget=b, arm="Click only", queued=n,
                             mean_dice=float(before[j].mean() + (click_d - before[j]).mean() * n / len(cid))))
    pipe = pd.DataFrame(rows)
    # ---- primary endpoints
    B, seed = PLAN["bootstrap"], PLAN["seed"]
    e1 = boot_mean_diff(d_rel, raw, B, seed)
    dP, srcP, selP, ckP = finals[("ind", "self_check", PRIMARY_BUDGET, True)]
    e2 = boot_count_diff(dP < 0.1, d_ind < 0.1, B, seed)
    hp = holm(dict(E1=e1[3], E2=e2[3]))
    ends = dict(
        E1=dict(what="mean Dice Relational Jury - raw SegResNet", relational=float(d_rel.mean()), raw=float(raw.mean()),
                diff=e1[0], ci95=[e1[1], e1[2]], p=e1[3], p_holm=hp["E1"], PASS=bool(e1[1] > 0)),
        E2=dict(what="Dice<0.1 after Choose/Click (Independent Jury + Self-Check, 10%) - no help",
                before=int((d_ind < 0.1).sum()), after=int((dP < 0.1).sum()), diff=e2[0], ci95=[e2[1], e2[2]],
                p=e2[3], p_holm=hp["E2"], PASS=bool(e2[2] < 0), mcnemar=mcnemar_exact(dP < 0.1, d_ind < 0.1),
                queued=int(selP.sum()), clicks=int(ckP.sum())),
        disclosure=PLAN["disclosure"])
    # ---- secondary: automatic arms, per hospital, McNemar, capture, Tsai & Lee, answers, triage curve
    auto = dict(raw=raw, largest=res.largest_dice.to_numpy(float), keep_all=d_all, independent=d_ind, relational=d_rel)
    hd = dict(raw="raw", largest="largest", keep_all="keep_all", independent="ind_A", relational="rel_A")
    coll = np.array([S.collection_of(c) for c in cid])
    srows = []
    for grp in ["all"] + sorted(set(coll)):
        g = np.ones(len(cid), bool) if grp == "all" else coll == grp
        for nm, d in list(auto.items()) + [("assisted (primary, 10%)", dP)]:
            lo, hi = boot_mean_diff(d[g], np.zeros(g.sum()), B, seed)[1:3]
            r = dict(group=grp, mask=nm, n=int(g.sum()), dice=float(d[g].mean()), ci_lo=lo, ci_hi=hi,
                     median=float(np.median(d[g])), jaccard=float(np.mean(d[g] / (2 - d[g]))),
                     fail01=int((d[g] < 0.1).sum()), fail05=int((d[g] < 0.5).sum()))
            if nm in hd:
                h = res[f"{hd[nm]}_hd95"].to_numpy(float)[g]
                r.update(hd95_median=float(np.nanmedian(h)) if np.isfinite(h).any() else float("nan"),
                         hd95_n=int(np.isfinite(h).sum()), nsd=float(res[f"{hd[nm]}_nsd"].to_numpy(float)[g].mean()))
            else:
                h = per_source(res, "ind", srcP, "hd95").astype(float)[g]
                r.update(hd95_median=float(np.nanmedian(h)), hd95_n=int(np.isfinite(h).sum()),
                         nsd=float(per_source(res, "ind", srcP, "nsd").astype(float)[g].mean()))
            srows.append(r)
    summ = pd.DataFrame(srows)
    comps = []
    for nm, (x, y) in dict(relational_vs_raw=(d_rel, raw), independent_vs_raw=(d_ind, raw),
                           relational_vs_independent=(d_rel, d_ind), relational_vs_largest=(d_rel, auto["largest"]),
                           independent_vs_largest=(d_ind, auto["largest"])).items():
        dd = boot_mean_diff(x, y, B, seed)
        comps.append(dict(comparison=nm, diff=dd[0], ci_lo=dd[1], ci_hi=dd[2], p=dd[3],
                          **{f"mcnemar_fail01_{k}": v for k, v in mcnemar_exact(x < 0.1, y < 0.1).items()}))
    comps = pd.DataFrame(comps)
    cap = []
    for (j, chk), r in R.items():
        f01, f05 = before[j] < 0.1, before[j] < 0.5
        auc01 = Q.auroc(f01.astype(int), r)
        for b in [0.05, 0.10, 0.20, TSAI_LEE_SHARE]:
            sel = review(r, cid, b)
            cap.append(dict(jury=j, check=chk, budget=round(b, 4), referred=int(sel.sum()), fail01=int(f01.sum()),
                            caught01=int((sel & f01).sum()), fail05=int(f05.sum()), caught05=int((sel & f05).sum()),
                            random_caught01=float(f01.sum() * sel.sum() / len(cid)), auroc01=auc01))
    cap = pd.DataFrame(cap)
    e_ans = answers_of(res, "expert")
    arows, erows = [], []
    finals_named = {"raw": ("raw", raw), "independent automatic": ("ind_A", d_ind), "relational automatic": ("rel_A", d_rel)}
    for nm, (col, d) in finals_named.items():
        aa = answers_of(res, col)
        arows.append(answer_block(nm, aa, e_ans)); erows.append(error_types(nm, d, aa, e_ans))
    for (j, chk, b, uc) in [("ind", "self_check", PRIMARY_BUDGET, True), ("rel", "self_check", PRIMARY_BUDGET, True)]:
        d, src, _, _ = finals[(j, chk, b, uc)]
        aa = pd.DataFrame(dict(diameter_mm=per_source(res, j, src, "diameter_mm").astype(float),
                               t_stage=per_source(res, j, src, "t_stage"),
                               volume_ml=per_source(res, j, src, "volume_ml").astype(float)))
        nm = f"{'independent' if j == 'ind' else 'relational'} assisted (10%)"
        arows.append(answer_block(nm, aa, e_ans)); erows.append(error_types(nm, d, aa, e_ans))
    t2 = pd.DataFrame(dict(diameter_mm=np.full(len(cid), 35.0), t_stage=["T2"] * len(cid), volume_ml=e_ans.volume_ml))
    r = answer_block("always T2 (baseline)", t2, e_ans)
    r["size_within_5mm"] = r["volume_within_20pct"] = float("nan")
    arows.append(r)
    ans, err = pd.DataFrame(arows), pd.DataFrame(erows)
    tri = pipe[(pipe.jury == "ind") & (pipe.check == "self_check") & (pipe.arm == "Choose, else Click")][
        ["budget", "queued", "mean_dice", "fail01", "fail05", "clicks", "resolved_by_choice"]].copy()
    tri.insert(1, "auto_accepted_share", 1 - tri.budget)
    rt.update(n_patients=len(cid), threads=a.threads,
              per_patient_ms={k.replace("_s", ""): 1000 * v / len(cid) for k, v in list(rt.items()) if k.endswith("_s")},
              note="plug-in only (juries + Self-Checks, CPU); segmenter inference and radiomics extraction not included")
    # ---- write
    per = pd.DataFrame(dict(cache_id=cid, collection=coll, raw=raw, largest=auto["largest"], keep_all=d_all,
                            independent=d_ind, relational=d_rel, assisted_primary=dP, assisted_source=srcP,
                            queued_primary=selP, risk_self_check=R[("ind", "self_check")],
                            risk_rel_self_check=R[("rel", "self_check")], click_route=oc.route.to_numpy(),
                            click_dice=click_d))
    for j in ("ind", "rel"):
        for o in ("B", "C"):
            per[f"{j}_opt_{o}"] = [opts[j][i][0].get(o, np.nan) for i in range(len(cid))]
    per.to_csv(out / "per_patient.csv", index=False)
    res.reset_index().to_csv(out / "mask_metrics.csv", index=False)
    pipe.to_csv(out / "pipelines.csv", index=False)
    summ.to_csv(out / "automatic_summary.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    cap.to_csv(out / "self_check_capture.csv", index=False)
    ans.to_csv(out / "answers.csv", index=False); err.to_csv(out / "error_types.csv", index=False)
    tri.to_csv(out / "triage_curve.csv", index=False)
    (out / "endpoints.json").write_text(json.dumps(ends, indent=1, default=float))
    (out / "runtime.json").write_text(json.dumps(rt, indent=1, default=float))
    done_f.write_text(json.dumps(dict(per_patient_md5=md5(out / "per_patient.csv"),
                                      manifest_md5=md5(fz / "manifest.json"), plan_md5=md5(out / "test_plan.json"),
                                      n=len(cid), utc=datetime.now(timezone.utc).isoformat(timespec="seconds")), indent=1))
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
    print("\n=== PRIMARY ENDPOINTS (MAMA-MIA test, secondary data set, disclosed) ===")
    print(json.dumps(ends, indent=1, default=float))
    print("\n=== automatic masks, all 306 ===")
    print(summ[summ.group == "all"].round(4).to_string(index=False))
    print("\n=== pipelines at 10% ===")
    print(pipe[pipe.budget == PRIMARY_BUDGET].round(4).to_string(index=False))
    print("\n=== Self-Check capture ===")
    print(cap.round(3).to_string(index=False))
    print("\n=== answers ===")
    print(ans.round(3).to_string(index=False))
    print(f"\nTEST DONE (evaluated once) -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["freeze", "nni", "test"], required=True)
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--nni_model", default="~/models/nnInteractive/nnInteractive_v1.0")
    ap.add_argument("--plan", default="", help="the plan v4 file (md5 recorded in the manifest)")
    ap.add_argument("--threads", type=int, default=8, help="torch threads (8 = the S22A freeze; needed for parity)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--expect_n", type=int, default=306, help="number of test patients (306; smaller only in tests)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s24a_mama_test"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(freeze=step_freeze, nni=step_nni, test=step_test)[a.step](a, out)


if __name__ == "__main__":
    main()
