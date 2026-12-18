"""S6j (ideas 2 + 3): a frozen 3D foundation model (nnInteractive) as an automatic SECOND OPINION and SELF-REPAIR.
Development data only (train OOF 1,080 + val 120); the test split is never read.

Step fm (nnInteractive env, GPU). For every patient with a non-empty automatic mask (S3k B0_rad):
    prompt   one positive point at the deepest interior voxel of EACH kept component (>= 0.1 ml) of OUR mask
             (no expert information); nnInteractive v1.0 on the post-contrast volume (as S5m nni_post1)
    record   agreement Dice(auto, FM), 3D / axial diameters, volume, lesion count, stage of the FM mask, and the
             answers of the FM mask and of the union (auto OR FM); Dice of FM / union vs expert (outcomes only)
Step analyse (CPU, vlm env). Frozen rules (fm_rule.json is written before anything is scored; train OOF decides,
val reported; patient bootstrap n 5000, seed 0)
    QC models, same recipe for all (standardised logistic regression, C = 1, cross-fitted on the S3k outer folds;
    val from an all-train fit): TAB = the 7 Version 1 QC features; TAB+FM = + FM disagreement features
    (1 - agreement Dice, |log d3_FM / d3_auto|, |log vol ratio|, stage disagreement, FM empty);
    TAB+FM+TTA = + S6g TTA features when available (descriptive).
    G1  second opinion: AUROC for Dice < 0.5, TAB+FM minus TAB, CI lower bound > 0 (train OOF); val same sign
    G2  self-repair (0 clinician seconds): among the top 10% by TAB+FM risk, replace the automatic mask by the FM
        mask when agreement Dice < 0.5. All-Fields-Correct over ALL patients vs automatic: CI lower bound > 0,
        and mean Dice not lower by more than 0.005
    G3  self-repair first, then QC clicks with the S6e budget (540 s train / 60 s val) in TAB+FM order, vs QC clicks
        alone in TAB order: All-Fields-Correct, CI lower bound > 0 (T-stage reported)
    Descriptive: recall / precision at 10% for Dice < 0.5, Dice < 0.1 and 'click improves the report';
    replace vs union repair; repair by failure type proxy (FM-vs-expert gain on Dice >= / < 0.5).
V2 (fm_rule_v2.json, written before the full run; the 10-patient smoke test had been seen, V1 columns only)
    Extra probes in the SAME pass (V1 columns unchanged): a 2D axial box (largest-area slice of each kept component,
    padded PAD_VOX voxels) -> box mask; every Stage-1 candidate blob (<= 5) prompted on its own with a point and a box
    -> per-candidate FM agreement (fm_candidates.csv).
    V2a box repair: top 10% by TAB+FM risk, agreement(auto, box) < 0.5, box non-empty -> replace by box mask
    V2b guarded union: top 10% by TAB+FM risk, box non-empty, box volume <= 3 x auto volume -> auto OR box
        V2a / V2b: same success test as G2 (All-Fields CI lower > 0 and mean Dice >= auto - 0.005, train OOF)
    V2c jury + FM: S3k B0_rad vs B0_rad + 5 candidate FM features, same S3k folds / seeds / grid / threshold rule;
        decision = the S3k frozen rule (route 1 or route 2) on train OOF; val reported
Usage
    CUDA_VISIBLE_DEVICES=1 python -u scripts/s6j_fm_opinion.py --step fm --cache_root ~/data      (nnunet/nni env)
    python -u scripts/s6j_fm_opinion.py --step analyse [--tta outputs/s6g_tta/tta_features.csv]  (vlm env)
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
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

QC_BASE = ["kept_prob_mean", "kept_prob_max", "margin_kept_min", "margin_drop_max", "n_cand", "n_kept", "log_kept_ml"]
FM_FEATS = ["fm_disagree", "fm_logd_diff", "fm_logv_diff", "fm_stage_diff", "fm_empty"]
TTA_COLS = ["tta_d3_std", "tta_d3_range", "tta_dax_std", "tta_entropy", "tta_pair_dice", "tta_largest_off"]
TOP = 0.10
PAD_VOX = 5                                    # 5 mm at the 1 mm cache grid
CAND_RAW = ["cand_fm_agree_pt", "cand_fm_logv_pt", "cand_fm_agree_box", "cand_fm_logv_box"]
CAND_FM = CAND_RAW + ["rel_fm_agree_pt"]
RULE_V2 = dict(
    written="before the full fm run; after the 10-patient smoke test (train duke_001..duke_041, V1 columns only)",
    V1_unchanged="fm_rule.json (G1-G3) frozen and evaluated exactly as written",
    box_prompt=f"2D axial box on the largest-area axial slice of each kept component, padded {PAD_VOX} voxels "
               "(1 mm grid), all boxes in ONE nnInteractive call; no expert information",
    candidate_probe="each Stage-1 candidate (S3k table rows, <= 5) prompted alone: deepest-voxel point, and box as "
                    "above; features: agreement Dice(candidate, FM), |log FM/candidate volume| for point and box, "
                    "point agreement minus the patient's best point agreement",
    V2a="top 10% by TAB+FM risk, agreement(auto, box) < 0.5, box mask non-empty, auto non-empty -> replace by box mask; "
        "All-Fields vs auto CI lower > 0 and mean Dice >= auto - 0.005 (train OOF); helped / hurt logged",
    V2b="top 10% by TAB+FM risk, box non-empty, auto non-empty, box volume <= 3 x auto volume -> auto OR box; "
        "same test as V2a",
    V2c="jury B0_rad vs B0_rad + candidate FM features (5): same S3k outer folds, seeds, HGB grid, inner-fold "
        "threshold; decision = S3k frozen rule (route 1: Dice CI lower > 0 and #Dice<0.1 not higher; route 2: "
        "#Dice<0.1 <= 0.75x and Dice >= -0.005; both: #Dice<0.5 <= 1.10x) on train OOF; val reported; parity of the "
        "B0_rad refit with S3k per_patient checked",
    input_note="QA on duke_012/032/002 showed the cache clips post1 at its 99th percentile (mask p50 = 1.0): nnInteractive "
               "collapsed (110 -> 0.7 ml) or leaked (14 -> 125 ml). Pre-registered remedy, chosen on physical grounds "
               "before any subtraction result was seen: run all V1 + V2 probes a second time on the subtraction "
               "post1 - pre (out dir s6j_fm_sub); the post1 run stays the frozen V1. Both runs are reported; the "
               "subtraction run is the primary V2 test",
    data="train OOF decides; val reported; test never read")
RULE = dict(
    prompt="one positive point at the deepest interior voxel of each kept component (>= 0.1 ml) of the automatic "
           "mask; nnInteractive v1.0, post-contrast volume; no expert information",
    qc_recipe="StandardScaler + LogisticRegression(C=1), cross-fitted on S3k outer folds; val from all-train fit; "
              "NaN FM features (empty automatic mask) -> 0 with fm_empty = 1",
    G1="AUROC(Dice<0.5) TAB+FM - TAB, paired bootstrap 95% CI lower bound > 0 on train OOF; val same sign",
    G2="top 10% by TAB+FM risk, replace auto by FM if agreement Dice < 0.5 AND the FM mask is non-empty; All-Fields "
       "vs auto CI lower bound > 0 and mean Dice >= auto - 0.005 (all patients, train OOF); helped / hurt counts logged",
    G3="G2 repair, then QC clicks (S6e budget) to the riskiest NOT-repaired patients in TAB+FM order, vs QC clicks in "
       "the Version 1 QC order: All-Fields CI lower > 0",
    prompts_multifocal="primary: all points in ONE nnInteractive call; descriptive: one call per point, union",
    data="train OOF decides; val reported; test never read", bootstrap=dict(n=5000, seed=0))


# ----------------------------------------------------------------------------------------------
# step fm (GPU, nnInteractive env)
# ----------------------------------------------------------------------------------------------
def prompt_points(auto):
    """Deepest interior voxel of each component >= 0.1 ml of the automatic mask."""
    import s5a_answers as A
    return [A.deepest_point(c) for c in A.components(auto)]


def fm_input(img, kind):
    """Image given to nnInteractive. The cache clips each channel at its own 99th percentile, so most enhancing
    tumour voxels are a flat 1.0 in post1; the subtraction post1 - pre keeps the pre-contrast variation there."""
    if kind == "post1":
        return img[1].astype(np.float32)
    if kind == "sub":
        return img[1].astype(np.float32) - img[0].astype(np.float32)
    raise ValueError(kind)


def axial_box(comp, pad=PAD_VOX):
    """Half-open [[x0,x1],[y0,y1],[z,z+1]] box on the largest-area axial slice of a component (axis 2 = axial)."""
    import s6b_caliper_realism as C
    ax = C.AXIAL_AXIS
    area = comp.sum(axis=tuple(i for i in range(3) if i != ax))
    z = int(np.argmax(area))
    sl = np.take(comp, z, axis=ax)
    idx = np.argwhere(sl)
    other = [i for i in range(3) if i != ax]
    box = [None] * 3
    for j, d in enumerate(other):
        lo, hi = int(idx[:, j].min()) - pad, int(idx[:, j].max()) + 1 + pad
        box[d] = [max(lo, 0), min(hi, comp.shape[d])]
    box[ax] = [z, z + 1]
    return box


def fm_mask(session, vol, points, boxes=()):
    import inspect
    import torch
    x = np.ascontiguousarray(vol[None].astype(np.float32))      # set for EVERY prompt: reusing the image changed
    if "image_properties" in inspect.signature(session.set_image).parameters:     # results (speed test, 17 Dec)
        session.set_image(x, {"spacing": [1.0, 1.0, 1.0]})
    else:
        session.set_image(x)
    buf = torch.zeros(vol.shape, dtype=torch.uint8)
    session.set_target_buffer(buf)
    for p in points:
        session.add_point_interaction(tuple(int(v) for v in p), include_interaction=True)
    for b in boxes:
        session.add_bbox_interaction([[int(lo), int(hi)] for lo, hi in b], include_interaction=True)
    m = np.array(session.target_buffer.clone().cpu().numpy() > 0, dtype=bool, copy=True, order="C")
    session.reset_interactions()
    return m


def describe(m, gt, body, lr):
    import s5a_answers as A
    import s6b_caliper_realism as C
    r = A.answers(m, body, lr)
    comps = A.components(m)
    ax = C.plane_diameters(comps[0], C.AXIAL_AXIS)[0] if comps else 0.0
    return dict(dice=A.dice(m, gt), volume_ml=r["volume_ml"], diameter_mm=r["diameter_mm"], axial_mm=ax,
                t_stage=r["t_stage"], n_lesions=r["n_lesions"], side=r["side"])


def append_row(path, row):
    """Append one row aligned to the file's existing header (rows with fewer keys stay in their columns)."""
    if path.exists():
        cols = list(pd.read_csv(path, nrows=0).columns)
        extra = [k for k in row if k not in cols]
        if extra:
            raise ValueError(f"{path.name}: new columns {extra}")
        pd.DataFrame([{c: row.get(c, np.nan) for c in cols}]).to_csv(path, mode="a", header=False, index=False)
    else:
        pd.DataFrame([row]).to_csv(path, index=False)


def fm_errors(out):
    e = out / "fm_errors.csv"
    return set(pd.read_csv(e).cache_id) if e.exists() else set()


def fm_patient(sess, a, cid, split, path, lab_path, kept, cands, lr):
    """All probes of one patient -> (row, candidate rows)."""
    import s5a_answers as A
    from cids.data.cache import load_case
    img, gt = load_case(path); gt = gt > 0; body = img[1] > 0
    vol = fm_input(img, a.fm_input)
    lab = np.load(lab_path)["lab"]
    auto = np.isin(lab, kept) if kept else np.zeros(gt.shape, bool)
    pts = prompt_points(auto)
    row = dict(cache_id=cid, split=split, n_prompts=len(pts))
    if not pts:
        row.update(fm_empty=1)
    else:
        t = time.time()
        fm = fm_mask(sess, vol, pts)
        row.update(fm_seconds=time.time() - t, fm_empty=int(not fm.any()), agree_dice=A.dice(auto, fm))
        sep = fm if len(pts) == 1 else np.any([fm_mask(sess, vol, [p]) for p in pts], axis=0)
        row.update(agree_dice_sep=A.dice(auto, sep))
        for name, m in (("auto", auto), ("fm", fm), ("union", auto | fm), ("fmsep", sep)):
            row.update({f"{name}_{k}": v for k, v in describe(m, gt, body, lr).items()})
        # V2 probes (same scan in memory; V1 columns above unchanged)
        t = time.time()
        bx = fm_mask(sess, vol, [], [axial_box(c) for c in A.components(auto)])
        row.update(box_seconds=time.time() - t, box_empty=int(not bx.any()), agree_dice_box=A.dice(auto, bx))
        for name, m in (("box", bx), ("boxunion", auto | bx)):
            row.update({f"{name}_{k}": v for k, v in describe(m, gt, body, lr).items()})
    crow = []
    for k in cands.get(cid, []):
        c = lab == k
        if not c.any():
            continue
        vc = c.sum()
        f1 = fm_mask(sess, vol, [A.deepest_point(c)])
        f2 = fm_mask(sess, vol, [], [axial_box(c)])
        crow.append(dict(cache_id=cid, k=k, cand_ml=vc / 1000,
                         cand_fm_agree_pt=A.dice(c, f1), cand_fm_logv_pt=abs(np.log((f1.sum() + 10) / (vc + 10))),
                         cand_fm_agree_box=A.dice(c, f2), cand_fm_logv_box=abs(np.log((f2.sum() + 10) / (vc + 10)))))
    return row, crow


def step_fm(a, out):
    import os
    import inspect
    import torch
    import s5a_answers as A
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    want = dict(device=torch.device("cuda:0"), use_torch_compile=False, verbose=False,
                torch_n_threads=min(8, os.cpu_count() or 8), do_autozoom=True, use_pinned_memory=True)
    sig = inspect.signature(nnInteractiveInferenceSession.__init__).parameters
    sess = nnInteractiveInferenceSession(**{k: v for k, v in want.items() if k in sig})
    sess.initialize_from_trained_model_folder(str(Path(a.nni_model).expanduser()))
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    cands = {}
    for split in ("train_oof", "val"):
        tb = pd.read_csv(Path(a.s3k).expanduser() / f"{split}_table.csv", usecols=["cache_id", "k"])
        for cid, g in tb[tb.k >= 0].groupby("cache_id"):
            cands[cid] = sorted(int(k) for k in g.k)
    fc = out / "fm_candidates.csv"
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    f = out / "fm_measures.csv"
    done = set(pd.read_csv(f).cache_id) if f.exists() else set()
    jobs = []
    for split, cs, cdir in (("train_oof", "train", a.train_cases), ("val", "val", a.val_cases)):
        cd = Path(cdir).expanduser(); cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
        q = pp[pp.split == split].set_index("cache_id")
        for cid, path in require_cases(sp, root, cs):                  # development only
            if cid in done:
                continue
            s = q.loc[cid, "B0_rad_subset"] if cid in q.index else ""
            kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
            jobs.append((cid, split, path, cd / f"{cid}.npz", kept))
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"S6j fm | {len(jobs)} patients to do ({len(done)} done)", flush=True)
    t0 = time.time()
    for i, (cid, split, path, lab_path, kept) in enumerate(jobs):
        for attempt in (1, 2):                   # a one-off scipy failure (17 Dec, sub run) gets one fresh retry
            try:
                row, crow = fm_patient(sess, a, cid, split, path, lab_path, kept, cands, lr)
                break
            except Exception as e:                                      # noqa: BLE001
                print(f"  {cid}: attempt {attempt} failed: {type(e).__name__}: {str(e)[:150]}", flush=True)
                row, crow = dict(cache_id=cid, split=split, fm_empty=1), []
                if attempt == 2:
                    append_row(out / "fm_errors.csv", dict(cache_id=cid, split=split, error=f"{type(e).__name__}: {e}"[:300]))
        if crow:
            pd.DataFrame(crow).to_csv(fc, mode="a", header=not fc.exists(), index=False)
        append_row(f, row)
        if (i + 1) % 50 == 0 or i + 1 == len(jobs):
            print(f"  {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"-> {f}")


# ----------------------------------------------------------------------------------------------
# step analyse (CPU)
# ----------------------------------------------------------------------------------------------
def fm_features(fmm, idx):
    d = fmm.set_index("cache_id").reindex(idx)
    emp = d.fm_empty.fillna(1).astype(float).to_numpy()
    out = pd.DataFrame(index=idx)
    out["fm_disagree"] = (1 - d.agree_dice.astype(float)).fillna(1.0).to_numpy()
    out["fm_logd_diff"] = np.abs(np.log(np.maximum(d.fm_diameter_mm.astype(float), 1) /
                                        np.maximum(d.auto_diameter_mm.astype(float), 1))).fillna(0).to_numpy()
    out["fm_logv_diff"] = np.abs(np.log((d.fm_volume_ml.astype(float) + 0.01) /
                                        (d.auto_volume_ml.astype(float) + 0.01))).fillna(0).to_numpy()
    out["fm_stage_diff"] = (d.fm_t_stage != d.auto_t_stage).astype(float).where(d.fm_t_stage.notna(), 0).to_numpy()
    out["fm_empty"] = emp
    return out


def lr_crossfit(X_tr, y_tr, f_tr, X_va):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    p = np.zeros(len(y_tr))
    for k in np.unique(f_tr):
        m = mk().fit(X_tr[f_tr != k], y_tr[f_tr != k]); p[f_tr == k] = m.predict_proba(X_tr[f_tr == k])[:, 1]
    return p, mk().fit(X_tr, y_tr).predict_proba(X_va)[:, 1]


def auroc(s, y):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, int)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def boot_auc_diff(sa, sb, y, B=5000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); n = len(y); d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if 0 < y[i].sum() < n:
            d.append(roc_auc_score(y[i], sa[i]) - roc_auc_score(y[i], sb[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def paired(x, y, B=5000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return dict(a=float(np.mean(x)), b=float(np.mean(y)), diff=float(d.mean()),
                ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def order_by(risk, empty):
    r = np.asarray(risk, float).copy(); r[np.asarray(empty, bool)] = np.inf
    return np.argsort(-r, kind="mergesort")


def step_analyse(a, out):
    import s6b_caliper_realism as C
    import s6e_voi_conformal as V
    import s6f_voi_diagnostics as F
    tabs, qcp, pred, folds = F.load(a)
    fmm = pd.read_csv(out / "fm_measures.csv").drop_duplicates("cache_id", keep="last")
    if fm_errors(out):
        print("FM failed for:", sorted(fm_errors(out)), "(treated as no FM mask)")
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    tta = pd.read_csv(Path(a.tta).expanduser()).drop_duplicates("cache_id").set_index("cache_id") if a.tta else None
    for s, t in tabs.items():
        miss = set(t.index) - set(fmm.cache_id)
        if miss:
            raise SystemExit(f"fm_measures.csv lacks {len(miss)} {s} patients: run --step fm")
    qcf = {s: pd.read_csv(Path(q).expanduser()).set_index("cache_id") for s, q in
           (("train_oof", a.qc_train), ("val", a.qc_val))}
    X, Y, res, rows = {}, {}, {}, []
    sets = {"TAB": QC_BASE, "TAB+FM": QC_BASE + FM_FEATS}
    if tta is not None:
        sets["TAB+TTA"] = QC_BASE + TTA_COLS
        sets["TAB+FM+TTA"] = QC_BASE + FM_FEATS + TTA_COLS
    for s, t in tabs.items():
        d = qcf[s].reindex(t.index)[QC_BASE].astype(float)
        d = d.join(fm_features(fmm, t.index))
        if tta is not None:
            d = d.join(tta.reindex(t.index)[TTA_COLS].astype(float))
        X[s] = d.fillna(d.median(numeric_only=True))
        Y[s] = dict(fail05=(t.dice < 0.5).to_numpy(int), fail01=(t.dice < 0.1).to_numpy(int),
                    allgain=((t.all_click - t.all_auto) > 0).to_numpy(int),
                    stagefix=((t.st_click - t.st_auto) > 0).to_numpy(int),
                    size_err_gt5=((t.d_expert3d - t.d_auto3d).abs() > 5).to_numpy(int))
    f_tr = tabs["train_oof"].index.map(folds).to_numpy()
    risk = {s: {} for s in tabs}
    for name, cols in sets.items():
        p_tr, p_va = lr_crossfit(X["train_oof"][cols].to_numpy(), Y["train_oof"]["fail05"], f_tr, X["val"][cols].to_numpy())
        risk["train_oof"][name], risk["val"][name] = p_tr, p_va
    for s, t in tabs.items():
        empty = t["empty"].astype(bool).to_numpy()
        k = int(np.ceil(TOP * len(t)))
        for name in sets:
            top = np.zeros(len(t), bool); top[order_by(risk[s][name], empty)[:k]] = True
            for tgt, y in Y[s].items():
                rows.append(dict(split=s, qc=name, target=tgt, n_pos=int(y.sum()), auroc=auroc(risk[s][name], y),
                                 precision_at_10=float(y[top].mean()), recall_at_10=float(y[top].sum() / max(y.sum(), 1))))
        rv = t.risk_baseline.to_numpy(float).copy(); rv[~np.isfinite(rv)] = np.nanmax(rv[np.isfinite(rv)]) + 1
        top = np.zeros(len(t), bool); top[qcp[s][:k]] = True
        for tgt, y in Y[s].items():
            rows.append(dict(split=s, qc="V1_QC_S3n (reference)", target=tgt, n_pos=int(y.sum()), auroc=auroc(rv, y),
                             precision_at_10=float(y[top].mean()), recall_at_10=float(y[top].sum() / max(y.sum(), 1))))
    QC = pd.DataFrame(rows); QC.to_csv(out / "fm_qc.csv", index=False)
    yt = Y["train_oof"]["fail05"]
    g1 = dict(auc_tab=auroc(risk["train_oof"]["TAB"], yt), auc_tabfm=auroc(risk["train_oof"]["TAB+FM"], yt),
              ci95=boot_auc_diff(risk["train_oof"]["TAB+FM"], risk["train_oof"]["TAB"], yt))
    g1["holds_train"] = bool(g1["ci95"][0] > 0)
    yv = Y["val"]["fail05"]
    g1["val_diff"] = auroc(risk["val"]["TAB+FM"], yv) - auroc(risk["val"]["TAB"], yv)
    g1["val_same_sign"] = bool(g1["val_diff"] > 0)

    # self-repair outcomes (vs expert, R3D, as S6e)
    claims = dict(G1=g1)
    rep_rows = []
    for s, t in tabs.items():
        e = m5a[(m5a.split == s) & (m5a["mask"] == "expert")].set_index("cache_id").reindex(t.index)
        d = fmm.set_index("cache_id").reindex(t.index)
        ok = {}
        arms = ["auto", "fm", "union"] + (["fmsep"] if "fmsep_dice" in d else [])
        v2arms = ["box", "boxunion"] if "box_dice" in d else []
        for arm in arms + v2arms:
            mm = pd.DataFrame(dict(volume_ml=d[f"{arm}_volume_ml"], diameter_mm=d[f"{arm}_diameter_mm"],
                                   t_stage=d[f"{arm}_t_stage"], n_lesions=d[f"{arm}_n_lesions"], side=d[f"{arm}_side"]),
                              index=t.index)
            g = C.fields_ok(mm, e, e.diameter_mm.astype(float), e.t_stage)
            ok[arm] = dict(st=g.stage.to_numpy(float), all=g.min(axis=1).to_numpy(float),
                           dice=d[f"{arm}_dice"].astype(float).to_numpy())
        empty = t["empty"].astype(bool).to_numpy()
        base = dict(st=t.st_auto.to_numpy(float), all=t.all_auto.to_numpy(float), dice=t.dice.fillna(0).to_numpy(float))
        for arm in [x for x in arms + v2arms if x != "auto"]:      # no FM mask (empty automatic mask): keep the automatic outcome
            bad = empty | np.isnan(ok[arm]["dice"])
            for key in ("st", "all", "dice"):
                ok[arm][key] = np.where(bad, base[key], ok[arm][key])
        k = int(np.ceil(TOP * len(t)))
        top = np.zeros(len(t), bool); top[order_by(risk[s]["TAB+FM"], empty)[:k]] = True
        agree = d.agree_dice.astype(float).fillna(1.0).to_numpy()
        fm_ok = (d.fm_empty.fillna(1).astype(float).to_numpy() == 0)
        for arm in [x for x in arms if x != "auto"]:
            sel = top & (agree < 0.5) & ~empty & fm_ok
            new = {q: np.where(sel, ok[arm][q], base[q]) for q in base}
            r = dict(split=s, repair={"fm": "replace_with_fm", "union": "union", "fmsep": "replace_with_fm_per_blob"}[arm],
                     n_repaired=int(sel.sum()),
                     dice=float(new["dice"].mean()), t_stage=float(new["st"].mean()), all_fields=float(new["all"].mean()),
                     auto_dice=float(base["dice"].mean()), auto_t_stage=float(base["st"].mean()),
                     auto_all_fields=float(base["all"].mean()))
            rep_rows.append(r)
            r.update(helped_all=int((new["all"] > base["all"]).sum()), hurt_all=int((new["all"] < base["all"]).sum()),
                     helped_stage=int((new["st"] > base["st"]).sum()), hurt_stage=int((new["st"] < base["st"]).sum()),
                     dice_up=int((new["dice"] > base["dice"] + 0.05).sum()),
                     dice_down=int((new["dice"] < base["dice"] - 0.05).sum()))
            if arm == "fm":
                pa = paired(new["all"], base["all"]); pdice = paired(new["dice"], base["dice"])
                claims[f"G2_{s}"] = dict(all_fields=pa, dice=pdice,
                                         holds=bool(pa["ci95"][0] > 0 and pdice["diff"] >= -0.005))
                # G3: repair, then QC clicks with the S6e budget
                S = int(np.ceil(V.BUDGET_FRAC * len(t))) * V.CLICK_S
                n_click = int(S / V.CLICK_S)
                ord_fm = [i for i in order_by(risk[s]["TAB+FM"], empty) if not sel[i]]   # skip repaired patients
                click = np.zeros(len(t), bool); click[ord_fm[:n_click]] = True
                g3_all = np.where(click, t.all_click, new["all"]); g3_st = np.where(click, t.st_click, new["st"])
                ref_click = np.zeros(len(t), bool); ref_click[qcp[s][:n_click]] = True
                r_all = np.where(ref_click, t.all_click, t.all_auto); r_st = np.where(ref_click, t.st_click, t.st_auto)
                pg = paired(g3_all, r_all)
                claims[f"G3_{s}"] = dict(all_fields=pg, t_stage=paired(g3_st, r_st), holds=bool(pg["ci95"][0] > 0))
                # descriptive: repair on true failures vs good masks
                for g, gm in (("dice<0.5", t.dice.to_numpy() < 0.5), ("dice>=0.5", t.dice.to_numpy() >= 0.5)):
                    m2 = sel & gm
                    rep_rows.append(dict(split=s, repair=f"replace_with_fm | {g}", n_repaired=int(m2.sum()),
                                         dice=float((ok["fm"]["dice"][m2] - base["dice"][m2]).mean()) if m2.any() else np.nan))
        # ---- V2a / V2b (fm_rule_v2.json)
        if v2arms:
            box_ok = (d.box_empty.fillna(1).astype(float).to_numpy() == 0)
            ag_box = d.agree_dice_box.astype(float).fillna(1.0).to_numpy()
            vol_ok = (d.box_volume_ml.astype(float) <= 3 * d.auto_volume_ml.astype(float)).fillna(False).to_numpy()
            for key, arm, sel in (("V2a", "box", top & (ag_box < 0.5) & ~empty & box_ok),
                                  ("V2b", "boxunion", top & ~empty & box_ok & vol_ok)):
                new = {q: np.where(sel, ok[arm][q], base[q]) for q in base}
                pa = paired(new["all"], base["all"]); pdice = paired(new["dice"], base["dice"])
                claims[f"{key}_{s}"] = dict(all_fields=pa, dice=pdice, t_stage=paired(new["st"], base["st"]),
                                            n_repaired=int(sel.sum()),
                                            holds=bool(pa["ci95"][0] > 0 and pdice["diff"] >= -0.005))
                rep_rows.append(dict(split=s, repair=f"{key} {arm}", n_repaired=int(sel.sum()),
                                     dice=float(new["dice"].mean()), t_stage=float(new["st"].mean()),
                                     all_fields=float(new["all"].mean()), auto_dice=float(base["dice"].mean()),
                                     auto_t_stage=float(base["st"].mean()), auto_all_fields=float(base["all"].mean()),
                                     helped_all=int((new["all"] > base["all"]).sum()),
                                     hurt_all=int((new["all"] < base["all"]).sum()),
                                     helped_stage=int((new["st"] > base["st"]).sum()),
                                     hurt_stage=int((new["st"] < base["st"]).sum()),
                                     dice_up=int((new["dice"] > base["dice"] + 0.05).sum()),
                                     dice_down=int((new["dice"] < base["dice"] - 0.05).sum())))
    R = pd.DataFrame(rep_rows); R.to_csv(out / "fm_repair.csv", index=False)
    if (out / "fm_candidates.csv").exists():
        claims["V2c"] = jury_fm(a, out)
    (out / "fm_claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 220)
    print("masks: train OOF from out-of-fold SegResNet candidates (S3g cases) + S3k B0_rad; val from S3f cases")
    print("FM agreement Dice (non-empty): train median",
          float(fmm[fmm.split == "train_oof"].agree_dice.median()), "| val median",
          float(fmm[fmm.split == "val"].agree_dice.median()))
    print("\nQC models (AUROC, precision / recall in top 10%):")
    print(QC.round(3).to_string(index=False))
    print("\nself-repair (top 10% by TAB+FM risk, agreement Dice < 0.5; 0 clinician seconds):")
    print(R.round(3).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


def candidate_table(t, cf, err_ids=()):
    t = t.merge(cf[["cache_id", "k"] + CAND_RAW], on=["cache_id", "k"], how="left")
    real = t.k >= 0
    miss = t.loc[real, CAND_RAW].isna().any(axis=1)
    if err_ids:
        ok_err = t.loc[real].cache_id.isin(err_ids).to_numpy()
        miss = miss & ~ok_err                    # failed patients: no FM features -> 0 (counted in the claims)
    if miss.any():
        raise SystemExit(f"fm_candidates.csv lacks {int(miss.sum())} candidates (e.g. "
                         f"{t.loc[real][miss.to_numpy()].cache_id.iloc[0]}): run --step fm")
    t[CAND_RAW] = t[CAND_RAW].fillna(0.0)
    t["rel_fm_agree_pt"] = 0.0
    t.loc[real, "rel_fm_agree_pt"] = (t.loc[real, "cand_fm_agree_pt"] -
                                      t[real].groupby("cache_id").cand_fm_agree_pt.transform("max"))
    return t


def jury_fm(a, out):
    """V2c: S3k B0_rad vs B0_rad + candidate FM features, identical folds / seeds / grid / threshold rule."""
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as Jt
    import s3k_radiomics_matched as K
    from cids.radiomics import RAD_ALL
    C = json.loads(Path(a.jury_config).expanduser().read_text())
    FB = list(C["finder_features"]) + RAD_ALL + K.REL2
    arms = {"B0_rad": FB, "B0_rad_fm": FB + CAND_FM}
    cf = pd.read_csv(out / "fm_candidates.csv").drop_duplicates(["cache_id", "k"], keep="last")
    err_ids = fm_errors(out)
    s3k = Path(a.s3k).expanduser()
    pats = {}
    for split in ("train_oof", "val"):
        f = out / f"v2c_{split}_table.csv"
        candidate_table(pd.read_csv(s3k / f"{split}_table.csv"), cf, err_ids).to_csv(f, index=False)
        pats[split] = Jt.load_patients(f, FB + CAND_FM, C["forbidden_features"])
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    dec = {s: {n: {} for n in arms} for s in pats}
    sco = {s: {n: {} for n in arms} for s in pats}

    def apply(split, ps, fitted):
        for n, (arm, model, t) in fitted.items():
            for p in ps:
                dec[split][n][p["cid"]] = Jt.decide_threshold(arm, model, p, t)
                sco[split][n][p["cid"]] = arm.scores(model, p) if p["K"] > 0 else np.zeros(0)
    train = pats["train_oof"]
    for f in range(C["outer_folds"]):
        tr = [p for p in train if folds[p["cid"]] != f]; te = [p for p in train if folds[p["cid"]] == f]
        seed = C["seed"] + 101 * (f + 1)
        apply("train_oof", te, {n: K.fit_arm(n, cols, tr, C, seed)[:3] for n, cols in arms.items()})
        print(f"  V2c outer fold {f} done", flush=True)
    apply("val", pats["val"], {n: K.fit_arm(n, cols, train, C, C["seed"])[:3] for n, cols in arms.items()})
    res, per = {}, []
    ref = pd.read_csv(s3k / "per_patient.csv").set_index(["split", "cache_id"]).B0_rad_dice
    for split, ps in pats.items():
        rows = {n: Jt.summarise(ps, dec[split][n], split, n) for n in arms}
        d = {n: np.array([S.dice_counts(p["tgt"], dec[split][n][p["cid"]]) for p in ps]) for n in arms}
        c = S.compare("B0_rad_fm", "B0_rad", d["B0_rad_fm"], d["B0_rad"], C, "all")
        lo, hi = K.auc_diff_boot(ps, sco[split]["B0_rad"], sco[split]["B0_rad_fm"])
        refd = np.array([ref.get((split, p["cid"]), np.nan) for p in ps], float)
        r = dict(rows={n: {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                           for k, v in rows[n].items()} for n in rows},
                 paired=dict(mean_diff=float(c["mean_diff"]), ci95=[float(c["ci95_lo"]), float(c["ci95_hi"])],
                             better=int(c["better"]), worse=int(c["worse"])),
                 candidate_auc=dict(B0_rad=K.candidate_auc(ps, sco[split]["B0_rad"]),
                                    B0_rad_fm=K.candidate_auc(ps, sco[split]["B0_rad_fm"]), ci95=[lo, hi]),
                 parity_B0_rad_max_abs_diff=float(np.nanmax(np.abs(refd - d["B0_rad"]))) if np.isfinite(refd).any()
                 else None)
        if split == "train_oof":
            r["rule"] = K.rule_check(rows["B0_rad"], rows["B0_rad_fm"], c["ci95_lo"])
            r["holds"] = bool(r["rule"]["radiomics_qualify"])        # S3k rule: 'B qualifies over A'
        res[split] = r
        for i, p in enumerate(ps):
            per.append(dict(split=split, cache_id=p["cid"], K=p["K"], B0_rad_dice=d["B0_rad"][i],
                            B0_rad_fm_dice=d["B0_rad_fm"][i],
                            B0_rad_subset=S.mask_str(p, dec[split]["B0_rad"][p["cid"]]),
                            B0_rad_fm_subset=S.mask_str(p, dec[split]["B0_rad_fm"][p["cid"]])))
    pd.DataFrame(per).to_csv(out / "v2c_per_patient.csv", index=False)
    res["fm_error_patients"] = sorted(err_ids)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["fm", "analyse"], required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6j_fm_opinion"))
    for k, v in (("s5a", "s5a_answers"), ("s5d", "s5d_rescue"), ("s6b", "s6b_caliper_realism"),
                 ("s6d", "s6d_synoptic_report"), ("s3k", "s3k_radiomics")):
        ap.add_argument(f"--{k}", default=str(ROOT / "outputs" / v))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--nni_model", default="~/models/nnInteractive/nnInteractive_v1.0")
    ap.add_argument("--tta", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fm_input", choices=["post1", "sub"], default="post1",
                    help="post1 = V1 as frozen; sub = post1 - pre (pre-registered V2 input, see fm_rule_v2.json)")
    ap.add_argument("--jury_config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "fm_rule.json").exists():
        (out / "fm_rule.json").write_text(json.dumps(RULE, indent=1))             # frozen before anything is scored
    if not (out / "fm_rule_v2.json").exists():
        (out / "fm_rule_v2.json").write_text(json.dumps(dict(RULE_V2, fm_input=a.fm_input), indent=1))
    if a.step == "fm":
        info = out / "fm_input.txt"
        if info.exists() and info.read_text().strip() != a.fm_input:
            raise SystemExit(f"{out} was started with --fm_input {info.read_text().strip()}; use another --out")
        info.write_text(a.fm_input)
    dict(fm=step_fm, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()
