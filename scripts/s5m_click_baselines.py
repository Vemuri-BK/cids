"""S5m: one-click baselines -- is the Version 1 one-click rescue better than existing click tools given the SAME click?

Development data only (train OOF + val); the test split is refused.
Patients: the Version 1 QC review queue (top 10% by S3n risk, empty masks first; same order as S5a/S5d) by default,
or every patient with --population all. Click: the S3v 'deep' simulated click (click_xyz), exactly the one S5d used.

Tools (one positive click each; answers measured exactly as S5a)
    v1_rescue   OURS, from S5d rescue_measures.csv (nearest blob or F_max, chosen by the tool-choice agent)
    fmax, cn    S5d's two tools, reported for reference
    sam_zs      SAM-Med3D-turbo ZERO-SHOT: same image encoder, same 128^3 / 1.5 mm crop centred on the click,
                ORIGINAL decoder (no LoRA), zero mask prompt, P > 0.5, 26-connected component at the click
    sam_s2b     our fine-tuned SAM (S2b LoRA decoder; out-of-fold decoder for train) ALONE, same rule, no fusion
    nni_post1   nnInteractive v1.0 (Isensee et al. 2025), one positive point, whole post-contrast volume on the 1 mm
                cache grid; raw output (the tool's own mask, no post-processing)
    nni_sub     same on the subtraction image (post1 - pre); EXPLORATORY
Frozen claims (click_rule.json written before any model call; train OOF queue decides, val reported)
    B1  V1 rescue vs SAM-Med3D-turbo zero-shot: mean Dice on the queue, paired bootstrap 95% CI lower bound > 0
    B2  V1 rescue vs nnInteractive (post1): mean Dice on the queue; 'better' if CI lower > 0, 'not worse' if
        CI lower > -0.05, else 'worse'
    Also reported: Dice < 0.1 / < 0.5 counts, answer acceptability (S5f thresholds) and seconds per click.

Steps (separate environments)
    --step sam      vlm env, GPU: sam_zs, sam_s2b                     -> click_measures_sam.csv
    --step nni      nnInteractive env, GPU: nni_post1, nni_sub        -> click_measures_nni.csv
    --step analyse  any env, CPU                                      -> click_summary.csv, click_claims.json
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
import s5a_answers as A  # noqa: E402

BUDGET = 0.10
QUESTIONS = ["mask", "stage", "size", "volume", "lesions", "side"]
CLAIM_Q = ["stage", "size", "volume", "lesions"]
TOOLS = ["v1_rescue", "fmax", "cn", "sam_s2b", "sam_zs", "nni_post1", "nni_sub"]
RULE = dict(
    B1="queue (top 10% QC), train OOF: mean Dice(v1_rescue) - mean Dice(sam_zs), paired bootstrap CI lower > 0",
    B2="queue, train OOF: mean Dice(v1_rescue) - mean Dice(nni_post1): better if CI lower > 0; not worse if CI "
       "lower > -0.05; else worse",
    click="S3v deep click (click_xyz), identical for every tool", bootstrap=dict(n=5000, seed=0),
    notes="nnInteractive gets the 1 mm cache volume (percentile-scaled, resampled); its README asks for raw "
          "intensities -- deviation reported. nnInteractive's training data may include public breast MRI.")


# ----------------------------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------------------------
def component_at(mask, p):
    """26-connected component containing p; else the nearest one; empty if mask empty (= s3u.component_at)."""
    from scipy import ndimage
    if not mask.any():
        return np.zeros_like(mask, bool)
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    k = lab[tuple(p)]
    if k == 0:
        idx = np.argwhere(lab > 0)
        k = lab[tuple(idx[np.argmin(((idx - np.asarray(p)) ** 2).sum(1))])]
    return lab == k


def patients(a):
    """[(split, cache_id, cache_path, click)] for the chosen population, in a fixed order."""
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    oc = pd.read_csv(Path(a.s3v_out).expanduser() / "outcomes.csv")
    oc = oc[oc.click == "deep"].drop_duplicates(["split", "cache_id"]).set_index(["split", "cache_id"])
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    out = []
    for split, cs, qc in (("train_oof", "train", a.qc_train), ("val", "val", a.qc_val)):
        paths = dict(require_cases(sp, root, cs))
        ids = [c for c in paths if (split, c) in oc.index]
        if a.population == "queue":
            order = A.qc_order(qc, pd.Index(ids))
            ids = list(order[:int(np.ceil(BUDGET * len(ids)))])
        for c in sorted(ids):
            out.append((split, c, paths[c], tuple(int(v) for v in json.loads(oc.loc[(split, c), "click_xyz"]))))
    if a.limit:
        out = [x for s in ("train_oof", "val") for x in [q for q in out if q[0] == s][:a.limit]]
    return out


def lr_axis(a):
    return int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])


def run_tools(a, out, fname, tools_fn, setup):
    """Loop over patients, append one row per (patient, tool); resumable."""
    from cids.data.cache import load_case
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "click_rule.json").exists():
        (out / "click_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any model call
    pats, ax = patients(a), lr_axis(a)
    f = out / fname
    done = set(map(tuple, pd.read_csv(f)[["split", "cache_id"]].drop_duplicates().values)) if f.exists() else set()
    todo = [q for q in pats if (q[0], q[1]) not in done]
    print(f"S5m {fname} | {len(pats)} patients ({len(pats) - len(todo)} done) | population {a.population}", flush=True)
    ctx, t0 = setup(), time.time()
    for i, (split, cid, path, p) in enumerate(todo):
        img, gt = load_case(path)
        gt = gt > 0; body = img[1] > 0
        rows = []
        for name, m, sec in tools_fn(ctx, img, p, split, cid):
            rows.append(dict(split=split, cache_id=cid, mask=name, seconds=sec, click_in_gt=bool(gt[p]),
                             dice=A.dice(m, gt), **A.answers(m, body, ax)))
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"-> {f}")


# ----------------------------------------------------------------------------------------------
# step sam (vlm env)
# ----------------------------------------------------------------------------------------------
def step_sam(a, out):
    def setup():
        import s3a_seg2sam as s3
        import s3m_contour_study as M
        zs = s3.load_sam_med3d(str(Path(a.turbo_ckpt).expanduser()), s3.DEV)       # original decoder, no LoRA
        zs.to(s3.DEV).eval()
        ctx = dict(zs=M.SamRunner(zs, None, s3.DEV, s3.DEV == "cuda"),
                   s2b=M.load_runner(str(Path(a.sam_ckpt).expanduser()), str(Path(a.turbo_ckpt).expanduser()), False),
                   fold_of=dict(pd.read_csv(Path(a.folds).expanduser()).values), folds={})
        return ctx

    def tools(ctx, img, p, split, cid):
        import s3m_contour_study as M
        import s3z_fusion as Z
        if split == "train_oof":
            k = ctx["fold_of"][cid]
            if k not in ctx["folds"]:
                ctx["folds"][k] = M.load_runner(str(Path(a.sam_fold_ckpt.format(fold=k)).expanduser()),
                                                str(Path(a.turbo_ckpt).expanduser()), False)
            s2b = ctx["folds"][k]
        else:
            s2b = ctx["s2b"]
        res = []
        for name, rn in (("sam_zs", ctx["zs"]), ("sam_s2b", s2b)):
            t = time.time()
            prob = Z.sam_prob(img, p, rn)
            res.append((name, component_at(prob > 0.5, p), time.time() - t))
        return res

    run_tools(a, out, "click_measures_sam.csv", tools, setup)


# ----------------------------------------------------------------------------------------------
# step nni (nnInteractive env)
# ----------------------------------------------------------------------------------------------
def nni_mask(session, vol, p):
    """One positive point on one volume; returns the tool's own binary mask (bool, same shape)."""
    import torch
    import inspect
    x = np.ascontiguousarray(vol[None].astype(np.float32))
    if "image_properties" in inspect.signature(session.set_image).parameters:
        session.set_image(x, {"spacing": [1.0, 1.0, 1.0]})                # the cache grid is 1 mm isotropic
    else:
        session.set_image(x)
    buf = torch.zeros(vol.shape, dtype=torch.uint8)
    session.set_target_buffer(buf)
    session.add_point_interaction(tuple(int(v) for v in p), include_interaction=True)
    m = session.target_buffer.clone().cpu().numpy() > 0
    session.reset_interactions()
    return m


def step_nni(a, out):
    def setup():
        import os
        import torch
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        import inspect
        want = dict(device=torch.device("cuda:0"), use_torch_compile=False, verbose=False,
                    torch_n_threads=os.cpu_count(), do_autozoom=True, use_pinned_memory=True)
        sig = inspect.signature(nnInteractiveInferenceSession.__init__).parameters
        kw = {k: v for k, v in want.items() if k in sig}          # the constructor changed across versions
        print(f"  nnInteractive session args: {sorted(kw)} (dropped: {sorted(set(want) - set(kw))})", flush=True)
        s = nnInteractiveInferenceSession(**kw)
        s.initialize_from_trained_model_folder(str(Path(a.nni_model).expanduser()))
        return s

    def tools(session, img, p, split, cid):
        res = []
        for name, vol in (("nni_post1", img[1]), ("nni_sub", img[1].astype(np.float32) - img[0].astype(np.float32))):
            t = time.time()
            res.append((name, nni_mask(session, vol, p), time.time() - t))
        return res

    run_tools(a, out, "click_measures_nni.csv", tools, setup)


# ----------------------------------------------------------------------------------------------
# step analyse (CPU)
# ----------------------------------------------------------------------------------------------
def acceptable(m, e):
    m = m.reindex(e.index)
    vol_ok = (np.abs(m.volume_ml - e.volume_ml) / np.maximum(e.volume_ml, 1e-6)) <= 0.20
    return pd.DataFrame(dict(mask=m.dice >= 0.5, stage=m.t_stage == e.t_stage,
                             size=(m.diameter_mm - e.diameter_mm).abs() <= 5.0, volume=vol_ok,
                             lesions=m.n_lesions == e.n_lesions, side=m.side == e.side), index=e.index).astype(float)


def paired(x, y, B=5000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def load_all(a, out):
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv").rename(columns={"mask": "tool"})
    s5d = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv").rename(columns={"mask": "tool"})
    parts = [m5a[m5a.tool.isin(["expert", "auto"])], s5d]
    for fn in ("click_measures_sam.csv", "click_measures_nni.csv"):
        if (out / fn).exists():
            parts.append(pd.read_csv(out / fn).rename(columns={"mask": "tool"}))
    return pd.concat(parts, ignore_index=True)


def summarise(df, split, ids):
    d = df[(df.split == split) & df.cache_id.isin(ids)]
    e = d[d.tool == "expert"].set_index("cache_id").reindex(ids)
    present = [t for t in ["auto"] + TOOLS if t in set(d.tool)]
    get = {t: d[d.tool == t].set_index("cache_id").reindex(ids) for t in present}
    keep = [t for t in present if get[t].dice.notna().all()]
    rows, ok = [], {}
    for t in keep:
        x = get[t]; ok[t] = acceptable(x, e)
        rows.append(dict(split=split, tool=t, n=len(ids), dice=x.dice.mean(), dice_median=x.dice.median(),
                         dice_lt_0_1=int((x.dice < 0.1).sum()), dice_lt_0_5=int((x.dice < 0.5).sum()),
                         **{f"ok_{q}": ok[t][q].mean() for q in QUESTIONS}, ok_mean_4=ok[t][CLAIM_Q].mean(axis=1).mean(),
                         size_mae_mm=(x.diameter_mm - e.diameter_mm).abs().mean(),
                         seconds=float(x.seconds.mean()) if "seconds" in x and x.seconds.notna().any() else np.nan))
    comp = []
    if "v1_rescue" in keep:
        for t in keep:
            if t == "v1_rescue":
                continue
            dd, cd = paired(get["v1_rescue"].dice, get[t].dice)
            dm, cm = paired(ok["v1_rescue"][CLAIM_Q].mean(axis=1), ok[t][CLAIM_Q].mean(axis=1))
            comp.append(dict(split=split, versus=t, dice_diff=dd, dice_ci_lo=cd[0], dice_ci_hi=cd[1],
                             mean4_diff=dm, mean4_ci_lo=cm[0], mean4_ci_hi=cm[1]))
    return pd.DataFrame(rows), pd.DataFrame(comp)


def step_analyse(a, out):
    df = load_all(a, out)
    have = set(map(tuple, df[df.tool.isin(["sam_zs", "nni_post1"])][["split", "cache_id"]].values))
    summ, comps, claims = [], [], {}
    for split in ("train_oof", "val"):
        ids = sorted({c for s, c in have if s == split})
        if not ids:
            continue
        s, c = summarise(df, split, pd.Index(ids))
        summ.append(s); comps.append(c)
        if split == "train_oof" and len(c):
            c = c.set_index("versus")
            if "sam_zs" in c.index:
                r = c.loc["sam_zs"]
                claims["B1_v1_vs_sam_zero_shot"] = dict(dice_diff=float(r.dice_diff), ci95=[float(r.dice_ci_lo),
                                                        float(r.dice_ci_hi)], holds=bool(r.dice_ci_lo > 0))
            if "nni_post1" in c.index:
                r = c.loc["nni_post1"]
                verdict = "better" if r.dice_ci_lo > 0 else ("not worse" if r.dice_ci_lo > -0.05 else "worse")
                claims["B2_v1_vs_nninteractive"] = dict(dice_diff=float(r.dice_diff), ci95=[float(r.dice_ci_lo),
                                                        float(r.dice_ci_hi)], verdict=verdict)
    S, C = pd.concat(summ), pd.concat(comps)
    S.to_csv(out / "click_summary.csv", index=False); C.to_csv(out / "click_comparisons.csv", index=False)
    (out / "click_claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 230)
    print(f"population: {a.population} (patients with baseline masks)")
    print(S[["split", "tool", "n", "dice", "dice_median", "dice_lt_0_1", "dice_lt_0_5", "ok_stage", "ok_size",
             "ok_volume", "ok_lesions", "ok_mean_4", "size_mae_mm", "seconds"]].round(3).to_string(index=False))
    print("\nV1 rescue minus each tool (paired bootstrap):")
    print(C.round(4).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["sam", "nni", "analyse"], required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s5m_click_baselines"))
    ap.add_argument("--population", choices=["queue", "all"], default="queue")
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3v_out", default=str(ROOT / "outputs" / "s3v_review_agent_oof"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue_answers"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--sam_ckpt", default="~/CIDS/checkpoints/sam_s2b_best.pt")
    ap.add_argument("--turbo_ckpt", default="~/CIDS/checkpoints/sam_med3d_turbo.pth")
    ap.add_argument("--sam_fold_ckpt", default="~/CIDS/checkpoints/s2b_folds/f{fold}/best.pt")
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--nni_model", default="~/models/nnInteractive/nnInteractive_v1.0")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    for f in (a.s3v_out, a.s5d, a.cache_root):
        if "test" in Path(f).name.lower():
            raise SystemExit("development study: test files are refused")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dict(sam=step_sam, nni=step_nni, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()
