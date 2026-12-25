"""S15d (pre-registered, development data): does naming the breast fix the jury's other-breast failures?

Clinical context, not an automatic method: the request usually states the breast ("size of the LEFT breast cancer").
Here that hint is SIMULATED from the expert mask (side of the expert tumour centre), exactly as the one-click
review simulates the click from the expert mask. It is reported next to the click as cheap clinician context.

Who is affected: only images showing both breasts (clinical table: bilateral_mri = 1; DUKE, part of ISPY2), and not
patients with bilateral cancer (bilateral_breast_cancer = 1: the hint would be 'both'). Everyone else is unchanged.
Side of a point: left or right of the body midline in that axial slice (body outline on the pre-contrast image, the
S15c code). Hint rule (no model, nothing trained):
    1. keep the jury's kept candidates (B0_rad, S3k) that lie on the stated side
    2. if none is left, keep the stated-side candidate with the highest SegResNet mean probability
    3. if no candidate lies on the stated side, keep the jury's result unchanged
Dice from the candidate table exactly as S3k (checked against S3k per_patient B0_rad_dice before scoring).

Pre-registered (decision_rule.json written before scoring). Primary group: train out-of-fold patients with two-breast
images and no bilateral cancer. PASS if
    (1) #Dice<0.1 (hint) <= 0.75 * #Dice<0.1 (jury) in the primary group
    (2) mean Dice difference (hint - jury) 95% CI lower bound > -0.002 in the primary group
All 1,080 train patients, val (120) and the 36 dropped-by-jury failures are reported; val has no role in the decision.
Outputs (<out>): sides.csv (cached), per_patient.csv, summary.csv, decision_rule.json, decision_rule_check.json
Usage (server, cids env)
    OMP_NUM_THREADS=1 python -u scripts/s15d_side_hint.py --cache_root ~/data --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s15b_neighbour_merge as NB  # noqa: E402  (dice, kept_ids, boot)
import s15c_anatomy_jury as AN  # noqa: E402     (body_mask)

SI_AX = 2
RULE = dict(primary_group="train OOF, bilateral_mri == 1 and bilateral_breast_cancer != 1",
            hint="side of the expert tumour centre (simulated clinician statement)",
            pass_if=["#Dice<0.1 hint <= 0.75 * #Dice<0.1 jury (primary group)",
                     "mean Dice diff (hint - jury) 95% CI lower > -0.002 (primary group)"],
            fallback="if no kept candidate on the stated side: stated-side candidate with highest seg_prob_mean; "
                     "if no candidate on that side: jury result unchanged",
            bootstrap=dict(n=5000, seed=0))


def side_of(body, x, z):
    """-1 / +1 = which side of the body midline (axis 0) point x lies, in axial slice z; 0 if undecidable."""
    z = int(np.clip(round(z), 0, body.shape[SI_AX] - 1))
    xs = np.where(body[:, :, z].any(axis=1))[0]
    if not len(xs):
        xs = np.where(body.any(axis=(1, 2)))[0]
    if not len(xs):
        return 0, np.nan
    mid = (xs.min() + xs.max()) / 2.0
    return int(np.sign(x - mid)), float(x - mid)


def sides_job(job):
    from cids.data.cache import load_case
    cid, path, cands = job
    img, lab = load_case(Path(path))
    body = AN.body_mask(img[0])
    out = []
    if lab.any():
        c = np.argwhere(lab > 0).mean(0)
        s, off = side_of(body, c[0], c[2])
        out.append(dict(cache_id=cid, k=-99, side=s, offset_mm=off))        # k = -99: the expert tumour
    for k, cx, cy, cz in cands:
        s, off = side_of(body, cx, cz)
        out.append(dict(cache_id=cid, k=int(k), side=s, offset_mm=off))
    return out


def apply_hint(kept, cands, tumour_side):
    """kept: jury ids; cands: DataFrame (index k) with side, seg_prob_mean. Returns (new ids, action)."""
    if tumour_side == 0:
        return list(kept), "no_hint"
    on = cands[cands.side == tumour_side]
    if on.empty:
        return list(kept), "no_candidate_on_side"
    keep = [k for k in kept if k in on.index]
    if keep:
        return keep, ("unchanged" if len(keep) == len(kept) else "dropped_other_side")
    return [int(on.seg_prob_mean.idxmax())], "fallback_best_prob"


def main(argv=None):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--clinical", default="~/data/clinical_and_imaging_info.xlsx")
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics" / "per_patient.csv"))
    ap.add_argument("--train", default=str(O / "s3g_oof_masks" / "train_features.csv"))
    ap.add_argument("--val", default=str(O / "s3f_jury_masks" / "s3f_jury" / "val_features.csv"))
    ap.add_argument("--train_rad", default=str(O / "s3k_radiomics" / "train_oof_radiomics.csv"))
    ap.add_argument("--val_rad", default=str(O / "s3k_radiomics" / "val_radiomics.csv"))
    ap.add_argument("--s11a", default=str(O / "s11a_failure_audit" / "failures.csv"))
    ap.add_argument("--out", default=str(O / "s15d_side_hint"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    clin = pd.read_excel(Path(a.clinical).expanduser(), sheet_name="dataset_info")
    clin["cache_id"] = clin.patient_id.str.lower()
    clin = clin.set_index("cache_id")[["dataset", "bilateral_mri", "bilateral_breast_cancer"]]
    pp = pd.read_csv(Path(a.s3k).expanduser())
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    rows = []
    for split, tf, rf, name in (("train_oof", a.train, a.train_rad, "train"), ("val", a.val, a.val_rad, "val")):
        tab = pd.read_csv(Path(tf).expanduser())[["cache_id", "k", "size_vox", "inter_vox", "gt_vox", "seg_prob_mean"]]
        rad = pd.read_csv(Path(rf).expanduser())[["cache_id", "k", "cx", "cy", "cz"]]
        tab = tab.merge(rad, on=["cache_id", "k"], how="left")
        S = pp[pp.split == split].set_index("cache_id")
        two = [c for c in S.index if c in clin.index and clin.loc[c, "bilateral_mri"] == 1]
        sf = out / f"sides_{split}.csv"
        if sf.exists():
            sides = pd.read_csv(sf)
            print(f"{split}: using cached {sf.name}", flush=True)
        else:
            paths = dict(require_cases(sp, Path(root), name))
            real = tab[tab.k >= 0]
            jobs = [(c, str(paths[c]), real[real.cache_id == c][["k", "cx", "cy", "cz"]].to_numpy(float).tolist())
                    for c in two]
            res = []
            if a.workers > 1:
                from multiprocessing import Pool
                with Pool(a.workers) as pool:
                    for i, r in enumerate(pool.imap_unordered(sides_job, jobs, chunksize=4)):
                        res.extend(r)
                        if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                            print(f"  {split} sides: {i + 1}/{len(jobs)}", flush=True)
            else:
                res = [r for j in jobs for r in sides_job(j)]
            sides = pd.DataFrame(res, columns=["cache_id", "k", "side", "offset_mm"])
            sides.to_csv(sf, index=False)
        sd = {c: g.set_index("k") for c, g in sides.groupby("cache_id")}
        for cid in S.index:
            g = tab[(tab.cache_id == cid) & (tab.k >= 0)].set_index("k")
            if g.empty:
                g = pd.DataFrame(dict(size_vox=[0], inter_vox=[0], gt_vox=[tab[tab.cache_id == cid].gt_vox.max()],
                                      seg_prob_mean=[0.0]), index=[-1])
            kept = NB.kept_ids(S.loc[cid, "B0_rad_subset"])
            info = clin.loc[cid] if cid in clin.index else None
            two_b = bool(info is not None and info.bilateral_mri == 1)
            bil_ca = bool(info is not None and info.bilateral_breast_cancer == 1)
            new, action, tside = list(kept), "one_breast_image" if not two_b else "bilateral_cancer", 0
            if two_b and not bil_ca and cid in sd:
                s = sd[cid]
                tside = int(s.loc[-99, "side"]) if -99 in s.index else 0
                cands = g.join(s[["side"]], how="left")
                new, action = apply_hint(kept, cands, tside)
            rows.append(dict(split=split, cache_id=cid, collection=(info.dataset if info is not None else cid.split("_")[0].upper()),
                             two_breast=two_b, bilateral_cancer=bil_ca, primary=two_b and not bil_ca,
                             tumour_side=tside, action=action, ref=float(S.loc[cid, "B0_rad_dice"]),
                             dice_jury=NB.dice(g, kept), dice_hint=NB.dice(g, new),
                             kept_jury="+".join(map(str, kept)), kept_hint="+".join(map(str, new))))
    P = pd.DataFrame(rows)
    P.to_csv(out / "per_patient.csv", index=False)
    gap = float((P.dice_jury - P.ref).abs().max())
    if gap > 1e-6:
        raise SystemExit(f"parity FAIL: recomputed jury Dice differs from S3k by up to {gap:.2e}; nothing scored")
    print(f"parity OK: jury Dice matches S3k (max diff {gap:.1e})", flush=True)
    B = RULE["bootstrap"]
    summ = []
    groups = [("train_oof", "primary (two-breast, no bilateral cancer)", lambda d: d.primary),
              ("train_oof", "all", lambda d: d.primary | ~d.primary),
              ("val", "primary (two-breast, no bilateral cancer)", lambda d: d.primary),
              ("val", "all", lambda d: d.primary | ~d.primary)]
    for split, gname, f in groups:
        d = P[(P.split == split)]
        d = d[f(d)]
        if d.empty:
            continue
        j, h = d.dice_jury.to_numpy(), d.dice_hint.to_numpy()
        md, lo, hi, p = NB.boot(h - j, B["n"], B["seed"])
        summ.append(dict(split=split, group=gname, n=len(d), changed=int((np.abs(h - j) > 1e-9).sum()),
                         mean_jury=j.mean(), mean_hint=h.mean(), diff=md, ci_lo=lo, ci_hi=hi, p_boot=p,
                         fail01_jury=int((j < 0.1).sum()), fail01_hint=int((h < 0.1).sum()),
                         rescued=int(((j < 0.1) & (h >= 0.1)).sum()), new_fail=int(((j >= 0.1) & (h < 0.1)).sum()),
                         fail05_jury=int((j < 0.5).sum()), fail05_hint=int((h < 0.5).sum())))
    Sm = pd.DataFrame(summ)
    Sm.to_csv(out / "summary.csv", index=False)
    pr = Sm[(Sm.split == "train_oof") & Sm.group.str.startswith("primary")].iloc[0]
    c1 = bool(pr.fail01_hint <= 0.75 * pr.fail01_jury)
    c2 = bool(pr.ci_lo > -0.002)
    chk = dict(n=int(pr.n), fail01=[int(pr.fail01_jury), int(pr.fail01_hint)],
               fail01_max=int(np.floor(0.75 * pr.fail01_jury + 1e-9)), c1=c1, ci_lo=float(pr.ci_lo), c2=c2,
               verdict="PASS" if c1 and c2 else "FAIL")
    (out / "decision_rule_check.json").write_text(json.dumps(chk, indent=1))
    pd.set_option("display.width", 230)
    tr = P[P.split == "train_oof"]
    print("\npatients (train OOF): " + json.dumps(tr.groupby("collection").two_breast.agg(["size", "sum"]).astype(int)
                                                    .rename(columns={"size": "n", "sum": "two_breast"}).to_dict("index")))
    print("hint actions (train OOF, primary): " + json.dumps(tr[tr.primary].action.value_counts().to_dict()))
    print("\n" + Sm.round(4).to_string(index=False))
    print("\nby collection (train OOF, primary): mean Dice jury -> hint, failures jury -> hint")
    for coll, g in tr[tr.primary].groupby("collection"):
        print(f"  {coll:6s} n={len(g):4d}  {g.dice_jury.mean():.4f} -> {g.dice_hint.mean():.4f}   "
              f"{int((g.dice_jury < 0.1).sum())} -> {int((g.dice_hint < 0.1).sum())}")
    f = Path(a.s11a).expanduser()
    if f.exists():
        fa = pd.read_csv(f)
        ids = set(fa[fa.cause == "dropped_by_jury"].cache_id)
        dj = tr[tr.cache_id.isin(ids)]
        print(f"\n36 dropped-by-jury: two-breast images {int(dj.two_breast.sum())}, rescued by the hint "
              f"{int(((dj.dice_jury < 0.1) & (dj.dice_hint >= 0.1)).sum())}/{len(dj)}")
    print(f"\nPRIMARY: Dice<0.1 {chk['fail01'][0]} -> {chk['fail01'][1]} (<= {chk['fail01_max']}: {c1}); "
          f"CI lower {chk['ci_lo']:.4f} (> -0.002: {c2}) -> {chk['verdict']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
