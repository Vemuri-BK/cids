"""S5d: does the Version 1 one-click rescue (nearest blob or F_max = SAM u SegResNet) fix clinical ANSWERS,
and how close does it get to a radiologist's caliper check? Development data only (train OOF + val). Test refused.

Masks at the Version 1 simulated click (S3v 'deep' click, click_xyz in s3v outcomes.csv; same out-of-fold SAM-S2b
decoders, same F_max rule as S3z: largest-probability fusion, 26-connected component at the click)
    cn          nearest SegResNet blob to the click (S3v Cn)
    fmax        F_max = component at the click of max(P_sam, P_seg) > 0.5 (grows into tumour SegResNet missed)
    v1_rescue   Version 1: the tool-choice agent's pick (S3v tool2: 'S' -> F_max (S3z-b rule), else Cn)
Answers measured exactly as S5a (s5a_answers.answers, same left-right axis from S5a geometry.json).

Human actions compared at the same QC-ranked budget b (Version 1 QC, S3n risk_baseline; empty masks first)
    click_cn / click_fmax / click_v1   one click, repaired mask as above
    caliper                            radiologist measures the diameter: expert T-stage (upper bound, S5c)
Frozen claims (claims_rule.json written in the masks step, before any SAM call; train OOF decides, val reported)
    C5  at b = 10%: T-stage accuracy(click_v1) > automatic (paired bootstrap 95% CI lower bound > 0)
    C6  share of the caliper gain that the V1 click recovers at 10%: (acc_v1 - acc_auto) / (acc_caliper - acc_auto)
        (reported with bootstrap CI; no threshold)
    C7  simplification check: 'always F_max' vs the V1 tool-choice agent at 10%, T-stage accuracy and mean Dice
        (reported; the agent is kept unless always-F_max is not worse by > 0.005 in both)

Steps
    --step masks    GPU (SAM-S2b): masks + answers per patient -> rescue_measures.csv
                    takes the SAME arguments as s3z_fusion.py --step masks (plus --s5a)
    --step analyse  CPU: curves, claims -> rescue_curves.csv, rescue_claims.json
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

RULE = dict(C5="at b=10% QC review, T-stage accuracy(V1 one-click rescue) > automatic (paired bootstrap CI lower > 0)",
            C6="share of the caliper gain recovered by the V1 click at 10% (reported with CI)",
            C7="always-F_max vs V1 tool-choice agent at 10% (T-stage acc, mean Dice); agent kept unless always-F_max "
               "is within 0.005 or better in both",
            click="S3v deep click (click_xyz); out-of-fold S2b decoders for train, all-train decoder for val",
            data="train OOF decides; val reported", bootstrap=dict(n=5000, seed=0))
ACTIONS = ["click_cn", "click_fmax", "click_v1", "caliper"]


# ----------------------------------------------------------------------------------------------
# masks (GPU)
# ----------------------------------------------------------------------------------------------
def step_masks(a, out):
    import s3m_contour_study as M
    import s3u_click_biomarkers as U
    import s3z_fusion as Z
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    (out / "claims_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any SAM call
    s3v = Path(a.s3v_out).expanduser()
    oc = pd.read_csv(s3v / "outcomes.csv")
    if "sam_decoder" not in oc or not oc[oc.split == "train_oof"].sam_decoder.astype(str).str.startswith("fold").all():
        raise SystemExit("--s3v_out must be the OUT-OF-FOLD S3v run (outputs/s3v_review_agent_oof)")
    oc = oc[oc.click == "deep"]
    tool = {}
    for split in ("train_oof", "val"):
        ch = pd.read_csv(s3v / f"choices_{split}_deep.csv")
        tool.update({(split, c): t for c, t in zip(ch.cache_id, ch.tool2)})
    lr_axis = json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"]
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    sp = pd.read_csv(a.splits)
    paths, cdirs = {}, {}
    for split, cs, cdir in (("train_oof", "train", a.train_cases), ("val", "val", a.val_cases)):
        d = Path(cdir).expanduser()
        d = d if any(d.glob("*.npz")) else next(d.rglob("*.npz")).parent
        for cid, path in require_cases(sp, root, cs):
            paths[(split, cid)], cdirs[(split, cid)] = path, d
    runner = M.load_runner(a.sam_ckpt, a.turbo_ckpt, False)
    fold_of = dict(pd.read_csv(Path(a.folds).expanduser()).values)
    fold_runner = {k: M.load_runner(str(Path(a.sam_fold_ckpt.format(fold=k)).expanduser()), a.turbo_ckpt, False)
                   for k in sorted(set(fold_of.values()))}
    pats = oc[["split", "cache_id"]].drop_duplicates().values.tolist()
    if a.limit:
        pats = [x for s in ("train_oof", "val") for x in [q for q in pats if q[0] == s][:a.limit]]
    f = out / "rescue_measures.csv"
    done = set(map(tuple, pd.read_csv(f)[["split", "cache_id"]].drop_duplicates().values)) if f.exists() else set()
    todo = [q for q in pats if tuple(q) not in done]
    print(f"S5d masks | {len(pats)} patients ({len(pats) - len(todo)} done) | lr_axis {lr_axis}", flush=True)
    t0, par = time.time(), []
    for i, (split, cid) in enumerate(todo):
        img, gt = load_case(paths[(split, cid)])
        gt = gt > 0
        body = img[1] > 0
        z = np.load(cdirs[(split, cid)] / f"{cid}.npz")
        p_seg, lab = z["seg"].astype(np.float32) / 255.0, z["lab"]
        r = oc[(oc.split == split) & (oc.cache_id == cid)].iloc[0]
        p = tuple(int(v) for v in json.loads(r.click_xyz))
        rn = fold_runner[fold_of[cid]] if split == "train_oof" else runner
        fm = Z.fuse(Z.sam_prob(img, p, rn), p_seg, p)["FM"]
        cn, _ = U.nearest_blob(lab, p)
        v1 = fm if tool.get((split, cid)) == "S" else cn
        rows = []
        for name, m in (("cn", cn), ("fmax", fm), ("v1_rescue", v1)):
            rows.append(dict(split=split, cache_id=cid, mask=name, tool2=tool.get((split, cid)), dice=A.dice(m, gt),
                             **A.answers(m, body, lr_axis)))
        par.append(abs(rows[0]["dice"] - float(r.Cn_dice)))
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} | {(time.time() - t0) / 60:.1f} min | parity Cn Dice vs S3v: "
                  f"max |diff| {max(par):.4f}", flush=True)
    if par and max(par) > 1e-6:
        print("WARNING: nearest-blob Dice differs from S3v's Cn_dice -- check the click / candidate maps")
    print(f"-> {f}")


# ----------------------------------------------------------------------------------------------
# analysis (CPU)
# ----------------------------------------------------------------------------------------------
def outcome_table(m5a, mres):
    """Per patient: T-stage correctness / Dice / volume / diameter for auto and every action."""
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id")
    def get(df, name):
        return df[df["mask"] == name].set_index("cache_id").reindex(e.index)
    au = get(m5a, "auto")
    src = dict(click_cn=get(mres, "cn"), click_fmax=get(mres, "fmax"), click_v1=get(mres, "v1_rescue"))
    t = pd.DataFrame(index=e.index)
    t["t_expert"] = e.t_stage
    t["ok_auto"], t["dice_auto"], t["vol_auto"], t["diam_auto"] = (au.t_stage == e.t_stage), au.dice, au.volume_ml, au.diameter_mm
    for k, x in src.items():
        t[f"ok_{k}"], t[f"dice_{k}"], t[f"vol_{k}"], t[f"diam_{k}"] = (x.t_stage == e.t_stage), x.dice, x.volume_ml, x.diameter_mm
    t["ok_caliper"], t["dice_caliper"] = True, np.nan
    t["vol_true"], t["diam_true"] = e.volume_ml, e.diameter_mm
    t["has_rescue"] = src["click_v1"].dice.notna()
    return t


def apply_budget(t, order, n, action):
    """Reviewed patients (top n by QC, with a rescue available) get the action; others keep the automatic answer."""
    rev = pd.Series(False, index=t.index); rev[order[:n]] = True
    if action != "caliper":
        rev &= t.has_rescue
    r = rev.to_numpy()
    ok = np.where(r, t[f"ok_{action}"], t.ok_auto).astype(float)
    if action == "caliper":                                 # caliper fixes the stated diameter, not the mask
        return ok, t.dice_auto.to_numpy(float), t.vol_auto.to_numpy(float), np.where(r, t.diam_true, t.diam_auto).astype(float)
    pick = lambda c: np.where(r, t[f"{c}_{action}"], t[f"{c}_auto"]).astype(float)   # noqa: E731
    return ok, pick("dice"), pick("vol"), pick("diam")


def analyse(m5a, mres, qc_csv, split, B):
    t = outcome_table(m5a, mres)
    order = A.qc_order(qc_csv, t.index)
    rng = np.random.default_rng(B["seed"])
    curves = []
    for b in A.BUDGETS:
        n = int(np.ceil(b * len(t)))
        for act in ACTIONS:
            ok, dice, vol, diam = apply_budget(t, order, n, act)
            curves.append(dict(split=split, action=act, budget=b, n_reviewed=n, t_stage_acc=ok.mean(),
                               mean_dice=(float(np.nanmean(dice)) if act != "caliper" else np.nan),
                               volume_ccc=A.ccc(vol, t.vol_true), diameter_mae_mm=float(np.mean(np.abs(diam - t.diam_true)))))
    n10 = int(np.ceil(0.10 * len(t)))
    v = {act: apply_budget(t, order, n10, act) for act in ACTIONS}
    a0 = t.ok_auto.astype(float).to_numpy()
    idx = rng.integers(0, len(t), (B["n"], len(t)))
    def ci(x):
        bs = x[idx].mean(1); return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    d5 = v["click_v1"][0] - a0
    gain_c = (v["caliper"][0] - a0)[idx].mean(1)
    share = np.where(gain_c > 0, (v["click_v1"][0] - a0)[idx].mean(1) / np.maximum(gain_c, 1e-9), np.nan)
    d7t = v["click_fmax"][0] - v["click_v1"][0]
    d7d = v["click_fmax"][1] - v["click_v1"][1]
    claims = dict(
        C5=dict(diff=float(d5.mean()), ci95=ci(d5), holds=bool(ci(d5)[0] > 0)),
        C6=dict(share=float(d5.mean() / max((v["caliper"][0] - a0).mean(), 1e-9)),
                ci95=[float(np.nanpercentile(share, 2.5)), float(np.nanpercentile(share, 97.5))]),
        C7=dict(t_acc_fmax_minus_agent=float(d7t.mean()), t_ci95=ci(d7t),
                dice_fmax_minus_agent=float(np.nanmean(d7d)), dice_ci95=ci(np.nan_to_num(d7d)),
                always_fmax_ok=bool(d7t.mean() >= -0.005 and np.nanmean(d7d) >= -0.005)))
    return curves, claims, t


def step_analyse(a, out):
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(out / "rescue_measures.csv")
    allc, allcl = [], {}
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        ms, mr = m5a[m5a.split == split], mres[mres.split == split]
        if not len(mr):
            continue
        c, cl, t = analyse(ms, mr, qc, split, RULE["bootstrap"])
        allc += c; allcl[split] = cl
        t.to_csv(out / f"rescue_table_{split}.csv")
    cur = pd.DataFrame(allc)
    cur.to_csv(out / "rescue_curves.csv", index=False)
    (out / "rescue_claims.json").write_text(json.dumps(allcl, indent=1, default=bool))
    pd.set_option("display.width", 220)
    print("T-stage accuracy (QC-ranked review, Version 1 QC):")
    print(cur.pivot_table(index=["split", "budget"], columns="action", values="t_stage_acc").round(3).to_string())
    print("\nmean Dice / volume CCC / diameter MAE at 10%:")
    print(cur[cur.budget == 0.10][["split", "action", "mean_dice", "volume_ccc", "diameter_mae_mm"]].round(3).to_string(index=False))
    print("\nclaims:", json.dumps(allcl, indent=1, default=bool))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["masks", "analyse"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    # same as s3z_fusion.py --step masks
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3v_out", default="")
    ap.add_argument("--train_cases", default="")
    ap.add_argument("--val_cases", default="")
    ap.add_argument("--sam_ckpt", default="")
    ap.add_argument("--turbo_ckpt", default="")
    ap.add_argument("--sam_fold_ckpt", default="")
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    for f in (a.train_cases, a.val_cases, a.s3v_out):
        if f and "test" in Path(f).name.lower():
            raise SystemExit("development study: test files are refused")
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if a.step == "masks":
        need = dict(s3v_out=a.s3v_out, train_cases=a.train_cases, val_cases=a.val_cases, sam_ckpt=a.sam_ckpt,
                    turbo_ckpt=a.turbo_ckpt, sam_fold_ckpt=a.sam_fold_ckpt)
        miss = [k for k, v in need.items() if not v]
        if miss:
            raise SystemExit(f"missing arguments (copy them from your s3z_fusion.py command): {miss}")
        step_masks(a, out)
    else:
        step_analyse(a, out)


if __name__ == "__main__":
    main()
