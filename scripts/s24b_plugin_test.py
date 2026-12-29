"""S24B: the frozen plug-in on three other segmenters, MAMA-MIA test split (306), run ONCE (plan v4, Section 4b).

Plan v4, fixed before this run: the SAME frozen juries and Self-Checks as S24A, unchanged (no refit, no threshold
change), on the test predictions of
  nnunet1000  nnU-Net 3d_fullres, 1000 epochs, fold 0 (trained on the 1,080 training patients; validation model)
  resenc1000  nnU-Net ResEnc-M, 1000 epochs, fold 0 (same)
  swin3       SwinUNETR, 3-fold ensemble of the out-of-fold models (as on validation, S20B)
Reported (no pass / fail): raw mask, keep-all, largest component, rel20, + Independent Jury, + Relational Jury; mean Dice
with paired bootstrap CI vs raw, Dice < 0.1 / < 0.5, HD95, NSD@2mm; Self-Check on each segmenter (complete failures
caught at 10%, AUROC); per hospital. SegResNet rows are copied from S24A for one table.
Disclosure: the MAMA-MIA test split was scored in Nov 2026 with earlier, discarded versions; Yunnan / AMBL untouched.

Steps
  GPU (outside this script; commands in --step help):
    nnU-Net / ResEnc-M: nnUNetv2_predict ... --save_probabilities  -> <pred>/<cid>.npz + <cid>.nii.gz
    SwinUNETR: s1_train_segresnet.py --eval_only --eval_split test --save_prob for each fold model
  CPU, cids env:
    --step swin_ensemble                         average the 3 fold maps -> <out>/swin_ensemble/<cid>.npz
    --step candidates --name nnunet1000 --pred_dir <dir>   (same for resenc1000; --name swin3 uses the ensemble)
                                                 candidates + 24 clues, same code as every other segmenter
    --step test                                  ONCE (done.json); md5 of every frozen model = the S24A manifest
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s24a_mama_test as T  # noqa: E402

NAMES = ["nnunet1000", "resenc1000", "swin3"]
LABEL = dict(segresnet="SegResNet", nnunet1000="nnU-Net", resenc1000="ResEnc-M", swin3="SwinUNETR (3-fold ensemble)")
ARMS = ["raw", "keep_all", "largest", "rel20", "independent", "relational"]
HELP = """GPU commands (server):
  source ~/nnunet/env.sh && source ~/venvs/nnunet/bin/activate
  export nnUNet_compile=f
  CUDA_VISIBLE_DEVICES=1 nnUNetv2_predict -i ~/nnunet/raw/Dataset501_MAMAMIA3ch/imagesTs -o ~/nnunet/pred_test/nnunet1000 \\
      -d 501 -c 3d_fullres -f 0 -tr nnUNetTrainer -p nnUNetPlans --save_probabilities
  CUDA_VISIBLE_DEVICES=1 nnUNetv2_predict -i ~/nnunet/raw/Dataset501_MAMAMIA3ch/imagesTs -o ~/nnunet/pred_test/resenc1000 \\
      -d 501 -c 3d_fullres -f 0 -tr nnUNetTrainer -p nnUNetResEncUNetMPlans --save_probabilities
  source ~/venvs/cids/bin/activate
  for F in 0 1 2; do CUDA_VISIBLE_DEVICES=1 python -u scripts/s1_train_segresnet.py --arch swinunetr --cache_root ~/data \\
      --splits configs/splits.csv --split_col split --eval_split test --eval_only --save_prob --seed 42 \\
      --out outputs/swin_test/fold$F --resume_from outputs/swin_oof/fold$F/last.pt; done"""


def test_cases(a):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    return dict(require_cases(pd.read_csv(a.splits), Path(root), "test"))


# ------------------------------------------------------------------------------------------ CPU preparation
def step_swin_ensemble(a, out):
    import s20b_swin_val as W
    cases = test_cases(a)
    src = Path(a.swin_test).expanduser()
    miss = [(c, F) for c in cases for F in range(3) if not (src / f"fold{F}" / "test_pred" / f"{c}.npz").exists()]
    if miss:
        raise SystemExit(f"{len(miss)} fold predictions missing, e.g. {miss[:3]} (run the 3 SwinUNETR GPU commands)")
    (out / "swin_ensemble").mkdir(parents=True, exist_ok=True)
    for c in sorted(cases):
        maps = [np.load(src / f"fold{F}" / "test_pred" / f"{c}.npz")["prob"] for F in range(3)]
        prob, mask = W.average(maps)
        np.savez_compressed(out / "swin_ensemble" / f"{c}.npz", prob=prob, mask=mask)
    print(f"SwinUNETR 3-fold ensemble written for {len(cases)} test patients -> {out / 'swin_ensemble'}")


def step_candidates(a, out):
    from concurrent.futures import ProcessPoolExecutor
    import s5p_loho_pipeline as P
    if a.name not in NAMES:
        raise SystemExit(f"--name must be one of {NAMES}")
    f = out / f"{a.name}_table.csv"
    if f.exists():
        print(f"{f.name} exists, skipping"); return
    cases = test_cases(a)
    cdir = out / "cases" / a.name; cdir.mkdir(parents=True, exist_ok=True)
    if a.name == "swin3":
        import s20a_swin_oof_jury as W
        ens = out / "swin_ensemble"
        miss = [c for c in cases if not (ens / f"{c}.npz").exists()]
        if miss:
            raise SystemExit(f"{len(miss)} ensemble maps missing: run --step swin_ensemble first")
        fn, jobs = W._job, [(c, str(p), str(ens / f"{c}.npz"), str(cdir / f"{c}.npz")) for c, p in sorted(cases.items())]
    else:
        import s6a_jury_plugin as A6
        pdir = Path(a.pred_dir).expanduser()
        miss = [c for c in cases if not ((pdir / f"{c}.npz").exists() and (pdir / f"{c}.nii.gz").exists())]
        if miss:
            raise SystemExit(f"{len(miss)} of {len(cases)} test patients lack <cid>.npz / .nii.gz in {pdir}, e.g. {miss[:3]}")
        fn, jobs = A6._prep, [(c, str(p), str(pdir), str(cdir)) for c, p in sorted(cases.items())]
    rows, rad, raw, t0 = [], [], [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (r, q, w) in enumerate(ex.map(fn, jobs, chunksize=2)):
            rows += r; rad += q; raw.append(w)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"  {a.name}: {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(raw).to_csv(out / f"{a.name}_raw.csv", index=False)
    P.assemble(rows, rad).to_csv(f, index=False)
    print(f"  {a.name}: candidates + clues for {len(raw)} test patients -> {f}")


# ------------------------------------------------------------------------------------------ test
def prob_path(out, name, cid):
    if name == "swin3":
        return out / "swin_ensemble" / f"{cid}.npz"
    return out / "cases" / name / f"{cid}_prob.npz"


def metric_job(job):
    from cids.data.cache import load_case
    from cids.eval.metrics import hd95, nsd
    cid, cache_path, case_path, prob_file, masks = job
    _, lbl = load_case(cache_path)
    gt = lbl > 0
    lab = np.load(case_path)["lab"]
    built = {"raw": np.load(prob_file)["prob"] > 127}
    for n, ks in masks.items():
        built[n] = np.isin(lab, ks) if ks else np.zeros_like(gt)
    out = dict(cache_id=cid)
    for n, m in built.items():
        s = int(m.sum()) + int(gt.sum())
        out[f"{n}_dice_vox"] = 0.0 if s == 0 else 2.0 * int((m & gt).sum()) / s
        out[f"{n}_hd95"], out[f"{n}_nsd"] = hd95(m, gt), nsd(m, gt, 2.0)
    return out


def evaluate_segmenter(a, out, name, fr, rel, P24, C):
    """Both frozen juries + both frozen Self-Checks on one segmenter's test candidates."""
    import s18a_qc_transfer as Q
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s5l_feature_groups as L
    models, t_rel, cols = rel
    table = out / f"{name}_table.csv"
    pi = J.load_patients(table, fr["features"], C["forbidden_features"])
    pr = J.load_patients(table, cols, C["forbidden_features"])
    cid = np.array([p["cid"] for p in pi])
    if list(cid) != [p["cid"] for p in pr] or len(cid) != a.expect_n:
        raise SystemExit(f"{name}: {len(cid)} test patients (expected {a.expect_n})")
    sc_i, kp_i = T.b0_scores(fr, pi)
    sc_r = T.relational_scores(models, pr, cols)
    kp_r = T.relational_kept(pr, sc_r, t_rel)
    sc_r = {p["cid"]: np.asarray(sc_r.get(p["cid"], np.zeros(0)), float) for p in pr}
    raw = pd.read_csv(out / f"{name}_raw.csv").set_index("cache_id").raw_dice.reindex(cid).to_numpy(float)
    d = {"raw": raw}
    tg = {p["cid"]: p for p in pi}
    simple = {c: L.simple_rules(tg[c]) for c in cid}
    for arm in ("keep_all", "largest", "rel20"):
        d[arm] = np.array([S.dice_counts(tg[c]["tgt"], simple[c][arm]) for c in cid])
    d["independent"] = np.array([S.dice_counts(tg[c]["tgt"], kp_i[c]) for c in cid])
    d["relational"] = np.array([S.dice_counts(tg[c]["tgt"], kp_r[c]) for c in cid])
    tab = pd.read_csv(table)
    cand = {"ind": T.cand_frame(tab, pi, sc_i, kp_i, fr["threshold"]), "rel": T.cand_frame(tab, pr, sc_r, kp_r, t_rel)}
    risk = {}
    for j, dd, pkl in (("ind", d["independent"], P24["fz"] / "indep_self_check.pkl"),
                       ("rel", d["relational"], P24["s22a"] / "self_check.pkl")):
        sig = Q.signals_table(cand[j], pd.DataFrame(dict(cache_id=cid, raw_dice=raw, dice=dd)), {c: -1 for c in cid})
        risk[j] = T.apply_check(pkl, sig)
    pths = test_cases(a)
    jobs = []
    for c in cid:
        ks = tg[c]["k"]
        mk = {"keep_all": [int(k) for k in ks[simple[c]["keep_all"]]], "largest": [int(k) for k in ks[simple[c]["largest"]]],
              "rel20": [int(k) for k in ks[simple[c]["rel20"]]], "independent": [int(k) for k in ks[kp_i[c]]],
              "relational": [int(k) for k in ks[kp_r[c]]]}
        jobs.append((c, str(pths[c]), str(out / "cases" / name / f"{c}.npz"), str(prob_path(out, name, c)), mk))
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        met = pd.DataFrame(list(pool.imap_unordered(metric_job, jobs, chunksize=2))).set_index("cache_id").reindex(cid)
    for arm in ("keep_all", "largest", "rel20", "independent", "relational"):
        diff = np.abs(d[arm] - met[f"{arm}_dice_vox"].to_numpy(float))
        if diff.max() > 1e-6:
            raise SystemExit(f"PARITY FAILED: {name} {arm}: table Dice differs from the rebuilt mask ({diff.max():.2e})")
    per = pd.DataFrame(dict(cache_id=cid, collection=[S.collection_of(c) for c in cid], **{f"{k}_dice": v for k, v in d.items()},
                            risk_ind=risk["ind"], risk_rel=risk["rel"]))
    for arm in ARMS:
        per[f"{arm}_hd95"], per[f"{arm}_nsd"] = met[f"{arm}_hd95"].to_numpy(float), met[f"{arm}_nsd"].to_numpy(float)
    return per


def summarise(name, per, B, seed):
    rows = []
    for grp in ["all"] + sorted(per.collection.unique()):
        g = per if grp == "all" else per[per.collection == grp]
        for arm in ARMS:
            x = g[f"{arm}_dice"].to_numpy(float)
            dd = T.boot_mean_diff(x, g["raw_dice"].to_numpy(float), B, seed)
            h = g[f"{arm}_hd95"].to_numpy(float) if f"{arm}_hd95" in g else np.full(len(g), np.nan)
            rows.append(dict(segmenter=LABEL[name], group=grp, arm=arm, n=len(g), dice=float(x.mean()),
                             diff_vs_raw=dd[0], ci_lo=dd[1], ci_hi=dd[2], fail01=int((x < 0.1).sum()),
                             fail05=int((x < 0.5).sum()),
                             hd95_median=float(np.nanmedian(h)) if np.isfinite(h).any() else float("nan"),
                             nsd=float(np.nanmean(g[f"{arm}_nsd"])) if f"{arm}_nsd" in g else float("nan")))
    return rows


def capture(name, per, b=0.10):
    import s18a_qc_transfer as Q
    rows = []
    cid = per.cache_id.to_numpy()
    for j, dcol in (("ind", "independent_dice"), ("rel", "relational_dice")):
        f01 = per[dcol].to_numpy(float) < 0.1
        sel = T.review(per[f"risk_{j}"].to_numpy(float), cid, b)
        rows.append(dict(segmenter=LABEL[name], jury="Independent" if j == "ind" else "Relational", budget=b,
                         referred=int(sel.sum()), fail01=int(f01.sum()), caught01=int((sel & f01).sum()),
                         random_caught01=float(f01.sum() * sel.sum() / len(cid)),
                         auroc01=Q.auroc(f01.astype(int), per[f"risk_{j}"].to_numpy(float))))
    return rows


def segresnet_rows(s24a_out, B, seed):
    """SegResNet from S24A (already evaluated once), in the same table format."""
    pp = pd.read_csv(s24a_out / "per_patient.csv")
    mm = pd.read_csv(s24a_out / "mask_metrics.csv").set_index("cache_id").reindex(pp.cache_id)
    per = pd.DataFrame(dict(cache_id=pp.cache_id, collection=pp.collection, raw_dice=pp.raw, keep_all_dice=pp.keep_all,
                            largest_dice=pp.largest, independent_dice=pp.independent, relational_dice=pp.relational,
                            risk_ind=pp.risk_self_check, risk_rel=pp.risk_rel_self_check))
    for arm, col in (("raw", "raw"), ("keep_all", "keep_all"), ("largest", "largest"), ("independent", "ind_A"),
                     ("relational", "rel_A")):
        per[f"{arm}_hd95"], per[f"{arm}_nsd"] = mm[f"{col}_hd95"].to_numpy(float), mm[f"{col}_nsd"].to_numpy(float)
    per["rel20_dice"] = np.nan
    rows = [r for r in summarise("segresnet", per.fillna({"rel20_dice": 0}), B, seed) if r["arm"] != "rel20"]
    return rows, capture("segresnet", per)


def step_test(a, out):
    import torch
    torch.set_num_threads(a.threads)
    done_f = out / "done.json"
    if done_f.exists():
        raise SystemExit(f"{done_f} exists: the plug-in test is evaluated once")
    s24a = Path(a.s24a).expanduser()
    if not (s24a / "done.json").exists():
        raise SystemExit("S24A must be finished first (it freezes the Independent Jury Self-Check)")
    man = json.loads((s24a / "frozen" / "manifest.json").read_text())
    O = Path(a.outputs).expanduser()
    P24 = dict(fz=s24a / "frozen", s22a=O / "s22a_relational_pipeline" / "frozen", b0=O / "s3o_final" / "frozen" / "b0_rad.pkl")
    checks = {"b0_rad": P24["b0"], "relational_jury.pt": P24["s22a"] / "relational_jury.pt",
              "self_check.pkl": P24["s22a"] / "self_check.pkl"}
    for k, p in checks.items():
        if T.md5(p) != man["inputs"][k]["md5"]:
            raise SystemExit(f"{k} differs from the S24A manifest")
    if T.md5(P24["fz"] / "indep_self_check.pkl") != man["indep_self_check.pkl"]["md5"]:
        raise SystemExit("indep_self_check.pkl differs from the S24A manifest")
    names = [n for n in a.names.split(",") if n]
    miss = [n for n in names if not (out / f"{n}_table.csv").exists()]
    if miss:
        raise SystemExit(f"run --step candidates first for {miss}")
    import pickle
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    fr = pickle.loads(P24["b0"].read_bytes())
    rel = T.load_relational(P24["s22a"] / "relational_jury.pt")
    B, seed = T.PLAN["bootstrap"], T.PLAN["seed"]
    pers = {}
    for n in names:
        print(f"  {LABEL[n]} ...", flush=True)
        pers[n] = evaluate_segmenter(a, out, n, fr, rel, P24, C)
    print("PARITY OK: keep-all, largest, rel20 and both juries rebuilt from the component maps", flush=True)
    rows, cap = segresnet_rows(s24a, B, seed) if a.with_segresnet else ([], [])
    for n in names:
        pers[n].to_csv(out / f"per_patient_{n}.csv", index=False)
        rows += summarise(n, pers[n], B, seed)
        cap += capture(n, pers[n])
    tab, cap = pd.DataFrame(rows), pd.DataFrame(cap)
    tab.to_csv(out / "plugin_table.csv", index=False)
    cap.to_csv(out / "self_check_capture.csv", index=False)
    done_f.write_text(json.dumps(dict(names=names, table_md5=T.md5(out / "plugin_table.csv"),
                                      utc=datetime.now(timezone.utc).isoformat(timespec="seconds")), indent=1))
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
    print("\n=== plug-in on the MAMA-MIA test split (306), all patients ===")
    print(tab[tab.group == "all"].drop(columns=["group"]).round(4).to_string(index=False))
    print("\n=== Self-Check (frozen, trained on SegResNet) on each segmenter, 10% ===")
    print(cap.round(3).to_string(index=False))
    print(f"\nPLUG-IN TEST DONE (evaluated once) -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(epilog=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["help", "swin_ensemble", "candidates", "test"], required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--pred_dir", default="")
    ap.add_argument("--names", default=",".join(NAMES))
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--s24a", default=str(ROOT / "outputs" / "s24a_mama_test"))
    ap.add_argument("--swin_test", default=str(ROOT / "outputs" / "swin_test"))
    ap.add_argument("--expect_n", type=int, default=306)
    ap.add_argument("--with_segresnet", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s24b_plugin_test"))
    a = ap.parse_args(argv)
    if a.step == "help":
        print(HELP); return
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(swin_ensemble=step_swin_ensemble, candidates=step_candidates, test=step_test)[a.step](a, out)


if __name__ == "__main__":
    main()
