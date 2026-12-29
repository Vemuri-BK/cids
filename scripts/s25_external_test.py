"""S25: one-time run of the frozen system on an external set (Yunnan or AMBL); runs once per set (done.json).

Steps (one --set at a time: yunnan | ambl)
  --step prepare      cids env, CPU: model-input folder + split file for s1, nnU-Net input images
  --step help         GPU commands (SegResNet, SwinUNETR folds, ResEnc-M)
  --step candidates   --name segresnet | resenc1000 (--pred_dir) | swin3 (after --step swin_ensemble)
  --step swin_ensemble
  --step nni          nnInteractive env, GPU
  --step test         cids env, CPU
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s24a_mama_test as T  # noqa: E402
import s24b_plugin_test as U  # noqa: E402

SETS = dict(yunnan="~/data/external/yunnan_dce/cache/test", ambl="~/data/external/ambl/cache/test")
PLUGIN = ["resenc1000", "swin3"]


def set_dirs(a):
    out = Path(a.out).expanduser() / a.set
    return out, out / "s1root", out / f"splits_{a.set}.csv"


def bind(a):
    """Point the shared helpers (s24b.test_cases) at this set's folder and split file."""
    out, s1root, spl = set_dirs(a)
    a.cache_root, a.splits = str(s1root), str(spl)
    return out


def help_text(a):
    out, s1root, spl = set_dirs(a)
    nn = Path(a.nnunet_ext).expanduser() / a.set
    return f"""GPU commands for '{a.set}' (server):
  source ~/venvs/cids/bin/activate
  mkdir -p {out}/pred_segresnet && cp checkpoints/segresnet_img_e100_best.pt {out}/pred_segresnet/best.pt
  CUDA_VISIBLE_DEVICES=0 python -u scripts/s1_train_segresnet.py --cache_root {s1root} --splits {spl} --split_col split \\
      --eval_split test --eval_only --save_prob --seed 42 --out {out}/pred_segresnet
  for F in 0 1 2; do CUDA_VISIBLE_DEVICES=1 python -u scripts/s1_train_segresnet.py --arch swinunetr --cache_root {s1root} \\
      --splits {spl} --split_col split --eval_split test --eval_only --save_prob --seed 42 \\
      --out {out}/pred_swin/fold$F --resume_from outputs/swin_oof/fold$F/last.pt; done
  source ~/nnunet/env.sh && source ~/venvs/nnunet/bin/activate && export nnUNet_compile=f
  CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict -i {nn}/imagesTs -o {nn}/pred_resenc1000 -d 501 -c 3d_fullres -f 0 \\
      -tr nnUNetTrainer -p nnUNetResEncUNetMPlans --save_probabilities"""


# ------------------------------------------------------------------------------------------ prepare
def step_prepare(a):
    out, s1root, spl = set_dirs(a)
    src = Path(a.cache or SETS[a.set]).expanduser()
    files = sorted(src.glob("*.npz"))
    if not files:
        raise SystemExit(f"no cache files in {src}")
    (s1root / "train").mkdir(parents=True, exist_ok=True)
    (s1root / "val").mkdir(exist_ok=True)
    for f in files:
        link = s1root / "val" / f.name
        if not link.exists():
            os.symlink(f.resolve(), link)
    ids = [f.stem for f in files]
    pd.DataFrame(dict(patient_id=ids, official="val", split="test", cache_id=ids, collection=a.set.upper())).to_csv(
        spl, index=False)
    if not a.skip_nnunet:
        import nnunet_baseline as NB
        from cids.data.cache import load_case
        dst = Path(a.nnunet_ext).expanduser() / a.set / "imagesTs"
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            outs = [dst / f"{f.stem}_{i:04d}.nii.gz" for i in range(3)]
            if all(o.exists() for o in outs):
                continue
            img, _ = load_case(f)
            for ch, o in zip(NB.channels(img), outs):
                NB.save_nii(ch, o, np.float32)
    print(f"{a.set}: {len(ids)} patients | model inputs {s1root} | split file {spl}")
    print(help_text(a))


# ------------------------------------------------------------------------------------------ candidates
def step_candidates(a, out):
    from concurrent.futures import ProcessPoolExecutor
    import s5p_loho_pipeline as P
    f = out / f"{a.name}_table.csv"
    if f.exists():
        print(f"{f.name} exists, skipping"); return
    cases = U.test_cases(a)
    cdir = out / "cases" / a.name; cdir.mkdir(parents=True, exist_ok=True)
    if a.name in ("segresnet", "swin3"):
        import s20a_swin_oof_jury as W
        src = out / "pred_segresnet" / "test_pred" if a.name == "segresnet" else out / "swin_ensemble"
        miss = [c for c in cases if not (src / f"{c}.npz").exists()]
        if miss:
            raise SystemExit(f"{len(miss)} prediction maps missing in {src}, e.g. {miss[:3]}")
        fn, jobs = W._job, [(c, str(p), str(src / f"{c}.npz"), str(cdir / f"{c}.npz")) for c, p in sorted(cases.items())]
    elif a.name == "resenc1000":
        import s6a_jury_plugin as A6
        pdir = Path(a.pred_dir or Path(a.nnunet_ext).expanduser() / a.set / "pred_resenc1000").expanduser()
        miss = [c for c in cases if not ((pdir / f"{c}.npz").exists() and (pdir / f"{c}.nii.gz").exists())]
        if miss:
            raise SystemExit(f"{len(miss)} of {len(cases)} lack <cid>.npz / .nii.gz in {pdir}, e.g. {miss[:3]}")
        fn, jobs = A6._prep, [(c, str(p), str(pdir), str(cdir)) for c, p in sorted(cases.items())]
    else:
        raise SystemExit("--name must be segresnet, resenc1000 or swin3")
    rows, rad, raw, t0 = [], [], [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (r, q, w) in enumerate(ex.map(fn, jobs, chunksize=2)):
            rows += r; rad += q; raw.append(w)
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                print(f"  {a.name}: {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(raw).to_csv(out / f"{a.name}_raw.csv", index=False)
    P.assemble(rows, rad).to_csv(f, index=False)
    if a.name == "segresnet":
        clicks(cases, cdir, out)
    print(f"  {a.name}: candidates + clues for {len(raw)} patients -> {f}")


def click_job(job):
    import s3u_click_biomarkers as CU
    from cids.data.cache import load_case
    cid, cache_path, case_path = job
    _, lbl = load_case(cache_path)
    gt = lbl > 0
    p = CU.click_point(gt)
    if p is None:
        return dict(cache_id=cid, has_tumour=False)
    lab = np.load(case_path)["lab"]
    m, dist = CU.nearest_blob(lab, tuple(int(v) for v in p))
    k = int(lab[m].max()) if m.any() else 0
    s = int(m.sum()) + int(gt.sum())
    return dict(cache_id=cid, has_tumour=True, click_xyz=json.dumps([int(v) for v in p]), cn_k=k, cn_dist_mm=dist,
                Cn_dice=0.0 if s == 0 else 2.0 * int((m & gt).sum()) / s)


def clicks(cases, cdir, out):
    """Simulated click (deepest interior point of the largest expert component) and the nearest SegResNet blob."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(c, str(p), str(cdir / f"{c}.npz")) for c, p in sorted(cases.items())]
    with ProcessPoolExecutor(4) as ex:
        df = pd.DataFrame(list(ex.map(click_job, jobs)))
    df["route"] = np.where(~df.has_tumour, "none", np.where(df.cn_dist_mm.fillna(np.inf) <= T.CLICK_MM, "blob", "nni"))
    df.to_csv(out / "clicks.csv", index=False)
    print(f"  clicks: {int(df.has_tumour.sum())} patients with a tumour; nnInteractive needed for {int((df.route == 'nni').sum())}")


# ------------------------------------------------------------------------------------------ nni
def step_nni(a, out):
    import inspect
    import torch
    from cids.data.cache import load_case
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    import s5m_click_baselines as M
    ck = out / "clicks.csv"
    if not ck.exists():
        raise SystemExit("run --step candidates --name segresnet first")
    oc = pd.read_csv(ck).set_index("cache_id")
    ids = sorted(oc.index[oc.route == "nni"])
    pth = U.test_cases(a)
    md = out / "nni_masks"; md.mkdir(exist_ok=True)
    f = out / "nni_clicks.csv"
    done = set(pd.read_csv(f).cache_id) if f.exists() else set()
    todo = [c for c in ids if c not in done]
    print(f"S25 nni | {a.set}: {len(ids)} clicks > {T.CLICK_MM} mm from every Finder blob ({len(ids) - len(todo)} done)", flush=True)
    if not todo:
        return
    want = dict(device=torch.device("cuda:0"), use_torch_compile=False, verbose=False, torch_n_threads=os.cpu_count(),
                do_autozoom=True, use_pinned_memory=True)
    sig = inspect.signature(nnInteractiveInferenceSession.__init__).parameters
    s = nnInteractiveInferenceSession(**{k: v for k, v in want.items() if k in sig})
    s.initialize_from_trained_model_folder(str(Path(a.nni_model).expanduser()))
    for cid in todo:
        img, gt = load_case(pth[cid])
        p = tuple(int(v) for v in json.loads(oc.loc[cid, "click_xyz"]))
        t = time.time()
        m = M.nni_mask(s, img[1], p)
        np.savez_compressed(md / f"{cid}.npz", mask=m.astype(np.uint8))
        g = gt > 0
        sm = int(m.sum()) + int(g.sum())
        pd.DataFrame([dict(cache_id=cid, dice=0.0 if sm == 0 else 2.0 * int((m & g).sum()) / sm,
                           seconds=time.time() - t)]).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"-> {f}")


# ------------------------------------------------------------------------------------------ test
def frozen(a):
    s24a = Path(a.s24a).expanduser()
    man = json.loads((s24a / "frozen" / "manifest.json").read_text())
    O = Path(a.outputs).expanduser()
    P24 = dict(fz=s24a / "frozen", s22a=O / "s22a_relational_pipeline" / "frozen", b0=O / "s3o_final" / "frozen" / "b0_rad.pkl")
    for k, p in {"b0_rad": P24["b0"], "relational_jury.pt": P24["s22a"] / "relational_jury.pt",
                 "self_check.pkl": P24["s22a"] / "self_check.pkl",
                 "basic_self_check.pkl": P24["s22a"] / "basic_self_check.pkl"}.items():
        if T.md5(p) != man["inputs"][k]["md5"]:
            raise SystemExit(f"{k} differs from the S24A manifest")
    for n in ("indep_self_check.pkl", "indep_basic_self_check.pkl"):
        if T.md5(P24["fz"] / n) != man[n]["md5"]:
            raise SystemExit(f"{n} differs from the S24A manifest")
    return P24


def segresnet_core(a, out, P24, C, fr, rel):
    """Both modes on SegResNet, as in S24A; returns per-patient results for all patients of the set."""
    import s18a_qc_transfer as Q
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    models, t_rel, cols = rel
    tpath = out / "segresnet_table.csv"
    table = pd.read_csv(tpath)
    pi = J.load_patients(tpath, fr["features"], C["forbidden_features"])
    pr = J.load_patients(tpath, cols, C["forbidden_features"])
    cid = np.array([p["cid"] for p in pi])
    rt = {}
    t0 = time.perf_counter(); sc_i, kp_i = T.b0_scores(fr, pi); rt["independent_jury_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); sc_r = T.relational_scores(models, pr, cols); kp_r = T.relational_kept(pr, sc_r, t_rel)
    rt["relational_jury_s"] = time.perf_counter() - t0
    sc_r = {p["cid"]: np.asarray(sc_r.get(p["cid"], np.zeros(0)), float) for p in pr}
    tg = {p["cid"]: p for p in pi}
    d_ind = np.array([S.dice_counts(tg[c]["tgt"], kp_i[c]) for c in cid])
    d_rel = np.array([S.dice_counts(tg[c]["tgt"], kp_r[c]) for c in cid])
    d_all = np.array([S.dice_counts(tg[c]["tgt"], np.ones(tg[c]["K"], bool)) for c in cid])
    oc = pd.read_csv(out / "clicks.csv").set_index("cache_id").reindex(cid)
    nn = pd.read_csv(out / "nni_clicks.csv").set_index("cache_id") if (out / "nni_clicks.csv").exists() else pd.DataFrame()
    need = set(oc.index[oc.route == "nni"])
    if need - set(nn.index):
        raise SystemExit(f"{len(need - set(nn.index))} patients need nnInteractive: run --step nni first")
    cand = {"ind": T.cand_frame(table, pi, sc_i, kp_i, fr["threshold"]), "rel": T.cand_frame(table, pr, sc_r, kp_r, t_rel)}
    G = table.groupby("cache_id").gt_vox.first()
    opts = {}
    for j, cf in cand.items():
        by = dict(tuple(cf.groupby("cache_id")))
        opts[j] = [T.options(by[c], G[c]) if c in by else ({"A": 0.0}, {"A": []}) for c in cid]
    pth = U.test_cases(a)
    ax = int(json.loads((Path(a.outputs).expanduser() / "s5a_answers" / "geometry.json").read_text())["lr_axis"])
    jobs = []
    for i, c in enumerate(cid):
        cn = oc.loc[c, "cn_k"]
        mk = {"keep_all": [int(k) for k in tg[c]["k"]], "Cn": [int(cn)] if pd.notna(cn) and cn > 0 else []}
        for j in ("ind", "rel"):
            for o, ks in opts[j][i][1].items():
                mk[f"{j}_{o}"] = ks
        jobs.append((c, str(pth[c]), str(out / "cases" / "segresnet" / f"{c}.npz"),
                     str(out / "nni_masks" / f"{c}.npz") if c in need else "", mk, ax))
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        res = pd.DataFrame(list(pool.imap_unordered(T.metric_job, jobs, chunksize=2))).set_index("cache_id").reindex(cid)
    ref = pd.DataFrame(dict(B0_rad_dice=d_ind), index=cid)
    oc_dice = oc.Cn_dice.fillna(0.0)
    T.parity_checks(res, cid, d_ind, d_rel, d_all, pd.DataFrame(dict(Cn_dice=oc_dice.to_numpy()), index=cid), ref, opts,
                    nn, need)
    raw = res.raw_dice.to_numpy(float)
    sig = {j: Q.signals_table(cand[j], pd.DataFrame(dict(cache_id=cid, raw_dice=raw, dice=d)), {c: -1 for c in cid})
           for j, d in (("ind", d_ind), ("rel", d_rel))}
    t0 = time.perf_counter()
    R = {("ind", "self_check"): T.apply_check(P24["fz"] / "indep_self_check.pkl", sig["ind"]),
         ("ind", "basic"): T.apply_check(P24["fz"] / "indep_basic_self_check.pkl", sig["ind"]),
         ("rel", "self_check"): T.apply_check(P24["s22a"] / "self_check.pkl", sig["rel"]),
         ("rel", "basic"): T.apply_check(P24["s22a"] / "basic_self_check.pkl", sig["rel"])}
    rt["self_checks_s"] = time.perf_counter() - t0
    nni_d = res["nni_dice"] if "nni_dice" in res else pd.Series(np.nan, index=res.index)
    click_d = np.where(oc.route == "blob", res.Cn_dice, nni_d).astype(float)
    click_src = np.where(oc.route == "blob", "Cn", "nni")
    return dict(cid=cid, table=table, d_ind=d_ind, d_rel=d_rel, d_all=d_all, raw=raw, res=res, opts=opts, R=R,
                click_d=click_d, click_src=click_src, oc=oc, rt=rt)


def analyse(a, out, core, mal):
    """Endpoints and secondary results on the patients with a malignant tumour (mal)."""
    B, seed = T.PLAN["bootstrap"], T.PLAN["seed"]
    cid = core["cid"][mal]
    sub = lambda x: np.asarray(x)[mal]                                       # noqa: E731
    d_ind, d_rel, d_all, raw = sub(core["d_ind"]), sub(core["d_rel"]), sub(core["d_all"]), sub(core["raw"])
    res = core["res"].loc[cid]
    R = {k: sub(v) for k, v in core["R"].items()}
    click_d, click_src = sub(core["click_d"]), sub(core["click_src"])
    opts = {j: [o for o, m in zip(core["opts"][j], mal) if m] for j in ("ind", "rel")}
    before = {"ind": d_ind, "rel": d_rel}
    rows, finals = [], {}
    for j in ("ind", "rel"):
        rows.append(dict(jury=j, check="none", budget=0.0, **T.summary_row("no help", before[j], before[j],
                                                                           np.zeros(len(cid), bool), np.zeros(len(cid), bool))))
        od = [o[0] for o in opts[j]]
        for chk in ("self_check", "basic"):
            for b in T.BUDGETS:
                sel = T.review(R[(j, chk)], cid, b)
                for uc, nm in ((True, "Choose, else Click"), (False, "Click only")):
                    d, src, ck = T.after_help(before[j], od, click_d, click_src, sel, uc)
                    rows.append(dict(jury=j, check=chk, budget=b, **T.summary_row(nm, before[j], d, sel, ck)))
                    finals[(j, chk, b, uc)] = (d, src, sel, ck)
        for b in T.BUDGETS:
            sel = T.review(-before[j], cid, b)
            d, src, ck = T.after_help(before[j], od, click_d, click_src, sel, False)
            rows.append(dict(jury=j, check="oracle (lowest Dice)", budget=b, **T.summary_row("Click only", before[j], d, sel, ck)))
    pipe = pd.DataFrame(rows)
    e1 = T.boot_mean_diff(d_rel, raw, B, seed)
    dP, srcP, selP, ckP = finals[("ind", "self_check", T.PRIMARY_BUDGET, True)]
    e2 = T.boot_count_diff(dP < 0.1, d_ind < 0.1, B, seed)
    hp = T.holm(dict(E1=e1[3], E2=e2[3]))
    ends = dict(
        data=dict(set=a.set, patients_scored=int(len(cid)), patients_total=int(len(core["cid"]))),
        E1=dict(relational=float(d_rel.mean()), raw=float(raw.mean()), diff=e1[0], ci95=[e1[1], e1[2]], p=e1[3],
                p_holm=hp["E1"], PASS=bool(e1[1] > 0)),
        E2=dict(before=int((d_ind < 0.1).sum()), after=int((dP < 0.1).sum()), diff=e2[0], ci95=[e2[1], e2[2]], p=e2[3],
                p_holm=hp["E2"], PASS=bool(e2[2] < 0), mcnemar=T.mcnemar_exact(dP < 0.1, d_ind < 0.1),
                queued=int(selP.sum()), clicks=int(ckP.sum())))
    auto = dict(raw=raw, largest=res.largest_dice.to_numpy(float), keep_all=d_all, independent=d_ind, relational=d_rel)
    hd = dict(raw="raw", largest="largest", keep_all="keep_all", independent="ind_A", relational="rel_A")
    srows = []
    for nm, d in list(auto.items()) + [("assisted (primary, 10%)", dP)]:
        lo, hi = T.boot_mean_diff(d, np.zeros(len(d)), B, seed)[1:3]
        if nm in hd:
            h, ns = res[f"{hd[nm]}_hd95"].to_numpy(float), res[f"{hd[nm]}_nsd"].to_numpy(float)
        else:
            h = T.per_source(res, "ind", srcP, "hd95").astype(float); ns = T.per_source(res, "ind", srcP, "nsd").astype(float)
        srows.append(dict(mask=nm, n=len(d), dice=float(d.mean()), ci_lo=lo, ci_hi=hi, median=float(np.median(d)),
                          jaccard=float(np.mean(d / (2 - d))), fail01=int((d < 0.1).sum()), fail05=int((d < 0.5).sum()),
                          hd95_median=float(np.nanmedian(h)) if np.isfinite(h).any() else float("nan"),
                          hd95_n=int(np.isfinite(h).sum()), nsd=float(np.nanmean(ns))))
    summ = pd.DataFrame(srows)
    comps = []
    for nm, (x, y) in dict(relational_vs_raw=(d_rel, raw), independent_vs_raw=(d_ind, raw),
                           relational_vs_independent=(d_rel, d_ind), independent_vs_largest=(d_ind, auto["largest"])).items():
        dd = T.boot_mean_diff(x, y, B, seed)
        comps.append(dict(comparison=nm, diff=dd[0], ci_lo=dd[1], ci_hi=dd[2], p=dd[3],
                          **{f"mcnemar_fail01_{k}": v for k, v in T.mcnemar_exact(x < 0.1, y < 0.1).items()}))
    import s18a_qc_transfer as Q
    cap = []
    for (j, chk), r in R.items():
        f01, f05 = before[j] < 0.1, before[j] < 0.5
        for b in (0.05, 0.10, 0.20):
            sel = T.review(r, cid, b)
            cap.append(dict(jury=j, check=chk, budget=b, referred=int(sel.sum()), fail01=int(f01.sum()),
                            caught01=int((sel & f01).sum()), fail05=int(f05.sum()), caught05=int((sel & f05).sum()),
                            random_caught01=float(f01.sum() * sel.sum() / len(cid)),
                            auroc01=Q.auroc(f01.astype(int), r) if 0 < f01.sum() < len(cid) else float("nan")))
    e_ans = T.answers_of(res, "expert")
    arows, erows = [], []
    for nm, (col, d) in {"raw": ("raw", raw), "independent automatic": ("ind_A", d_ind),
                         "relational automatic": ("rel_A", d_rel)}.items():
        aa = T.answers_of(res, col)
        arows.append(T.answer_block(nm, aa, e_ans)); erows.append(T.error_types(nm, d, aa, e_ans))
    for j in ("ind", "rel"):
        d, src, _, _ = finals[(j, "self_check", T.PRIMARY_BUDGET, True)]
        aa = pd.DataFrame(dict(diameter_mm=T.per_source(res, j, src, "diameter_mm").astype(float),
                               t_stage=T.per_source(res, j, src, "t_stage"),
                               volume_ml=T.per_source(res, j, src, "volume_ml").astype(float)))
        nm = f"{'independent' if j == 'ind' else 'relational'} assisted (10%)"
        arows.append(T.answer_block(nm, aa, e_ans)); erows.append(T.error_types(nm, d, aa, e_ans))
    t2 = pd.DataFrame(dict(diameter_mm=np.full(len(cid), 35.0), t_stage=["T2"] * len(cid), volume_ml=e_ans.volume_ml))
    r = T.answer_block("always T2 (baseline)", t2, e_ans); r["size_within_5mm"] = r["volume_within_20pct"] = float("nan")
    arows.append(r)
    per = pd.DataFrame(dict(cache_id=cid, raw=raw, largest=auto["largest"], keep_all=d_all, independent=d_ind,
                            relational=d_rel, assisted_primary=dP, assisted_source=srcP, queued_primary=selP,
                            risk_self_check=R[("ind", "self_check")], risk_rel_self_check=R[("rel", "self_check")],
                            click_dice=click_d, click_route=click_src))
    return dict(ends=ends, pipe=pipe, summ=summ, comps=pd.DataFrame(comps), cap=pd.DataFrame(cap),
                ans=pd.DataFrame(arows), err=pd.DataFrame(erows), per=per)


def benign(core, mal):
    """AMBL benign-only patients: does the automatic system output a mask, how big, and is it flagged?"""
    import s18a_qc_transfer as Q
    ben = ~mal
    if not ben.any():
        return pd.DataFrame()
    res = core["res"]
    rows = []
    for j, col in (("independent", "ind_A"), ("relational", "rel_A")):
        vol = res[f"{col}_volume_ml"].to_numpy(float)
        rk = core["R"][("ind" if j == "independent" else "rel", "self_check")]
        y = np.r_[np.zeros(mal.sum()), np.ones(ben.sum())].astype(int)
        r_ = np.r_[rk[mal], rk[ben]]
        rows.append(dict(jury=j, benign_patients=int(ben.sum()), mask_output=int((vol[ben] > 0).sum()),
                         median_volume_ml=float(np.median(vol[ben])),
                         auroc_risk_benign_vs_malignant=Q.auroc(y, np.where(np.isinf(r_), 1e9, r_))))
    return pd.DataFrame(rows)


def step_test(a, out):
    import torch
    torch.set_num_threads(a.threads)
    done_f = out / "done.json"
    if done_f.exists():
        raise SystemExit(f"{done_f} exists: '{a.set}' is evaluated once")
    if not (Path(a.s24a).expanduser() / "done.json").exists():
        raise SystemExit("S24A must be finished first")
    P24 = frozen(a)
    names = [n for n in a.names.split(",") if n]
    for n in ["segresnet"] + names:
        if not (out / f"{n}_table.csv").exists():
            raise SystemExit(f"run --step candidates --name {n} first")
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    fr = pickle.loads(P24["b0"].read_bytes())
    rel = T.load_relational(P24["s22a"] / "relational_jury.pt")
    core = segresnet_core(a, out, P24, C, fr, rel)
    mal = core["table"].groupby("cache_id").gt_vox.first().reindex(core["cid"]).to_numpy() > 0
    print(f"PARITY OK ({a.set}: {len(core['cid'])} patients, {int(mal.sum())} with a malignant tumour)", flush=True)
    an = analyse(a, out, core, mal)
    plug, cap = [], []
    B, seed = T.PLAN["bootstrap"], T.PLAN["seed"]
    a.expect_n = len(core["cid"])
    for n in names:
        per = U.evaluate_segmenter(a, out, n, fr, rel, P24, C)
        per = per[per.cache_id.isin(core["cid"][mal])]
        per.to_csv(out / f"per_patient_{n}.csv", index=False)
        plug += [r for r in U.summarise(n, per, B, seed) if r["group"] == "all"]
        cap += U.capture(n, per)
    rt = core["rt"]
    rt.update(n_patients=len(core["cid"]), per_patient_ms={k[:-2]: 1000 * v / len(core["cid"]) for k, v in rt.items()
                                                            if k.endswith("_s")})
    an["per"].to_csv(out / "per_patient.csv", index=False)
    core["res"].reset_index().to_csv(out / "mask_metrics.csv", index=False)
    an["pipe"].to_csv(out / "pipelines.csv", index=False)
    an["summ"].to_csv(out / "automatic_summary.csv", index=False)
    an["comps"].to_csv(out / "comparisons.csv", index=False)
    an["cap"].to_csv(out / "self_check_capture.csv", index=False)
    an["ans"].to_csv(out / "answers.csv", index=False); an["err"].to_csv(out / "error_types.csv", index=False)
    pd.DataFrame(plug).to_csv(out / "plugin_table.csv", index=False)
    pd.DataFrame(cap).to_csv(out / "plugin_self_check.csv", index=False)
    bn = benign(core, mal)
    if len(bn):
        bn.to_csv(out / "benign_only.csv", index=False)
    (out / "endpoints.json").write_text(json.dumps(an["ends"], indent=1, default=float))
    (out / "runtime.json").write_text(json.dumps(rt, indent=1, default=float))
    done_f.write_text(json.dumps(dict(per_patient_md5=T.md5(out / "per_patient.csv"), set=a.set,
                                      utc=datetime.now(timezone.utc).isoformat(timespec="seconds")), indent=1))
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
    print(f"\n=== {a.set.upper()}: primary endpoints ===")
    print(json.dumps(an["ends"], indent=1, default=float))
    print("\n=== automatic masks ===")
    print(an["summ"].round(4).to_string(index=False))
    print("\n=== pipelines at 10% ===")
    print(an["pipe"][an["pipe"].budget == T.PRIMARY_BUDGET].round(4).to_string(index=False))
    print("\n=== Self-Check capture ===")
    print(an["cap"].round(3).to_string(index=False))
    print("\n=== answers ===")
    print(an["ans"].round(3).to_string(index=False))
    if plug:
        print("\n=== plug-in on other segmenters ===")
        print(pd.DataFrame(plug).drop(columns=["group"]).round(4).to_string(index=False))
        print(pd.DataFrame(cap).round(3).to_string(index=False))
    if len(bn):
        print("\n=== benign-only patients ===")
        print(bn.round(3).to_string(index=False))
    print(f"\n{a.set.upper()} DONE (evaluated once) -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--step", choices=["prepare", "help", "candidates", "swin_ensemble", "nni", "test"], required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--pred_dir", default="")
    ap.add_argument("--names", default=",".join(PLUGIN), help="plug-in segmenters for --step test")
    ap.add_argument("--cache", default="", help="external cache folder (default: the converted S16a cache)")
    ap.add_argument("--nnunet_ext", default="~/nnunet/ext")
    ap.add_argument("--skip_nnunet", action="store_true")
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--s24a", default=str(ROOT / "outputs" / "s24a_mama_test"))
    ap.add_argument("--nni_model", default="~/models/nnInteractive/nnInteractive_v1.0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s25_external"))
    a = ap.parse_args(argv)
    if a.step == "prepare":
        return step_prepare(a)
    if a.step == "help":
        print(help_text(a)); return
    out = bind(a)
    if not Path(a.splits).exists():
        raise SystemExit("run --step prepare first")
    if a.step == "swin_ensemble":
        a.swin_test = str(out / "pred_swin")
        return U.step_swin_ensemble(a, out)
    dict(candidates=step_candidates, nni=step_nni, test=step_test)[a.step](a, out)


if __name__ == "__main__":
    main()
