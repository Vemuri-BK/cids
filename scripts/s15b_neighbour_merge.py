"""S15b (pre-registered, development data): does 'also keep candidates touching the kept blob' fix jury failures?

Motivation (S15a visual audit): in ~8 of the 36 'dropped by jury' failures the jury kept a blob right next to the
tumour and dropped the tumour piece itself. A simple post-rule could rescue these: after the radiomics jury (B0_rad,
S3k) picks its candidates, ALSO keep every other SegResNet candidate whose nearest voxel is within d mm (surface to
surface, 1 mm grid) of a kept blob. One round only (no chaining). The jury itself is unchanged; no model is trained.
The rule can also harm: adding a neighbouring false blob to a correct tumour lowers Dice. Both are measured.

Dice is computed from the candidate table exactly as S3k does (candidates are disjoint):
    Dice = 2 * sum(inter_vox) / (gt_vox + sum(size_vox)) over kept candidates   (0 if nothing kept)
and the jury Dice is checked against S3k per_patient B0_rad_dice before anything is scored (stop on mismatch).
Distances come from the S3g / S3f component maps (lab == k), checked against size_vox.

Pre-registered (decision_rule.json is written BEFORE scoring):
    primary d = 5 mm on train out-of-fold (1,080 patients); d in {1, 2, 10, 20} reported as sensitivity only
    PASS if  (1) rescued - new failures (Dice < 0.1) >= 3
             (2) mean Dice difference (merge - jury) 95% CI lower bound > -0.002   (no meaningful harm)
             (3) #Dice<0.5 (merge) <= 1.10 * #Dice<0.5 (jury)
    val (120) reported separately; no role in the decision. Official test never read.
Outputs (<out>): pair_dist.csv (cached), per_patient.csv, summary.csv, dropped_by_jury.csv, decision_rule.json,
    decision_rule_check.json
Usage (server, cids env)
    OMP_NUM_THREADS=1 python -u scripts/s15b_neighbour_merge.py --workers 4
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
DS = [1, 2, 5, 10, 20]
PRIMARY = 5
RULE = dict(primary_d_mm=PRIMARY, sensitivity_d_mm=[d for d in DS if d != PRIMARY],
            pass_if=["rescued - new failures (Dice<0.1) >= 3",
                     "mean Dice diff (merge - jury) 95% CI lower > -0.002",
                     "#Dice<0.5 merge <= 1.10 * #Dice<0.5 jury"],
            evaluated_on="train out-of-fold 1,080; val reported separately", bootstrap=dict(n=5000, seed=0),
            one_round=True, distance="nearest voxel to nearest voxel, Euclidean, 1 mm grid")


def kept_ids(s):
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() in ("", "nan"):
        return []
    return [int(float(x)) for x in str(s).split("+")]


def case_dir(p: Path) -> Path:
    return p if any(p.glob("*.npz")) else next(p.rglob("*.npz")).parent


def pair_dists(job):
    """Pairwise surface distances (mm) between all candidates of one patient + size check."""
    from scipy.ndimage import distance_transform_edt
    cid, path, ks, sizes = job
    lab = np.load(path)["lab"]
    out = []
    for k, s in zip(ks, sizes):
        if int((lab == k).sum()) != int(s):
            raise RuntimeError(f"{cid}: label {k} has {(lab == k).sum()} voxels, table says {s}")
    if len(ks) < 2:
        return out
    idx = np.argwhere(np.isin(lab, ks))
    lo, hi = np.maximum(idx.min(0) - 2, 0), np.minimum(idx.max(0) + 3, lab.shape)
    sub = lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    for a in ks:
        dt = distance_transform_edt(sub != a)
        for b in ks:
            if b != a:
                out.append(dict(cache_id=cid, a=a, b=b, dist_mm=float(dt[sub == b].min())))
    return out


def dice(g, kept):
    if not len(kept):
        return 0.0
    return float(2.0 * g.loc[kept, "inter_vox"].sum() / (g.gt_vox.iloc[0] + g.loc[kept, "size_vox"].sum()))


def merged(kept, pdist, d):
    if not kept or pdist is None or pdist.empty:
        return list(kept)
    add = pdist[pdist.a.isin(kept) & ~pdist.b.isin(kept) & (pdist.dist_mm <= d)].b.unique().tolist()
    return sorted(set(kept) | set(int(x) for x in add))


def boot(x, n, seed):
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi), float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics" / "per_patient.csv"))
    ap.add_argument("--train", default=str(O / "s3g_oof_masks" / "train_features.csv"))
    ap.add_argument("--train_cases", default=str(O / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val", default=str(O / "s3f_jury_masks" / "s3f_jury" / "val_features.csv"))
    ap.add_argument("--val_cases", default=str(O / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--s11a", default=str(O / "s11a_failure_audit" / "failures.csv"))
    ap.add_argument("--out", default=str(O / "s15b_neighbour_merge"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    pp = pd.read_csv(Path(a.s3k).expanduser())
    splits = dict(train_oof=(a.train, a.train_cases), val=(a.val, a.val_cases))
    rows, summ = [], []
    for split, (tf, cdir) in splits.items():
        tab = pd.read_csv(Path(tf).expanduser())
        tab = tab[["cache_id", "k", "size_vox", "inter_vox", "gt_vox"]]
        sp = pp[pp.split == split].set_index("cache_id")
        pf = out / f"pair_dist_{split}.csv"
        if pf.exists():
            pdist = pd.read_csv(pf)
            print(f"{split}: using cached {pf.name}", flush=True)
        else:
            cd = case_dir(Path(cdir).expanduser())
            real = tab[tab.k >= 0]
            jobs = [(cid, str(cd / f"{cid}.npz"), g.k.astype(int).tolist(), g.size_vox.astype(int).tolist())
                    for cid, g in real.groupby("cache_id", sort=True) if cid in sp.index]
            res = []
            if a.workers > 1:
                from multiprocessing import Pool
                with Pool(a.workers) as pool:
                    for i, r in enumerate(pool.imap_unordered(pair_dists, jobs, chunksize=8)):
                        res.extend(r)
                        if (i + 1) % 200 == 0:
                            print(f"  {split}: {i + 1}/{len(jobs)}", flush=True)
            else:
                for j in jobs:
                    res.extend(pair_dists(j))
            pdist = pd.DataFrame(res, columns=["cache_id", "a", "b", "dist_mm"])
            pdist.to_csv(pf, index=False)
        byp = {c: g for c, g in pdist.groupby("cache_id")}
        gt = tab.groupby("cache_id").gt_vox.first()
        for cid in sp.index:
            g = tab[(tab.cache_id == cid) & (tab.k >= 0)].set_index("k")
            if g.empty:
                g = pd.DataFrame(dict(size_vox=[], inter_vox=[], gt_vox=[]))
                g.loc[-1] = [0, 0, gt.get(cid, 1)]
            kept = kept_ids(sp.loc[cid, "B0_rad_subset"])
            r = dict(split=split, cache_id=cid, dice_jury=dice(g, kept), n_kept=len(kept),
                     ref=float(sp.loc[cid, "B0_rad_dice"]))
            for d in DS:
                m = merged(kept, byp.get(cid), d)
                r[f"dice_d{d}"], r[f"added_d{d}"] = dice(g, m), len(m) - len(kept)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_patient.csv", index=False)
    gap = float((df.dice_jury - df.ref).abs().max())
    if gap > 1e-6:
        raise SystemExit(f"parity FAIL: recomputed jury Dice differs from S3k by up to {gap:.2e}; nothing scored")
    print(f"parity OK: jury Dice matches S3k per_patient (max diff {gap:.1e})", flush=True)
    for split, s in df.groupby("split", sort=False):
        j = s.dice_jury.to_numpy()
        for d in DS:
            m = s[f"dice_d{d}"].to_numpy()
            md, lo, hi, p = boot(m - j, RULE["bootstrap"]["n"], RULE["bootstrap"]["seed"])
            summ.append(dict(split=split, d_mm=d, n=len(s), changed=int((s[f"added_d{d}"] > 0).sum()),
                             mean_jury=j.mean(), mean_merge=m.mean(), diff=md, ci_lo=lo, ci_hi=hi, p_boot=p,
                             fail01_jury=int((j < 0.1).sum()), fail01_merge=int((m < 0.1).sum()),
                             rescued=int(((j < 0.1) & (m >= 0.1)).sum()), new_fail=int(((j >= 0.1) & (m < 0.1)).sum()),
                             fail05_jury=int((j < 0.5).sum()), fail05_merge=int((m < 0.5).sum()),
                             better=int((m - j > 0.01).sum()), worse=int((j - m > 0.01).sum())))
    S = pd.DataFrame(summ)
    S.to_csv(out / "summary.csv", index=False)
    pr = S[(S.split == "train_oof") & (S.d_mm == PRIMARY)].iloc[0]
    c1 = bool(pr.rescued - pr.new_fail >= 3)
    c2 = bool(pr.ci_lo > -0.002)
    c3 = bool(pr.fail05_merge <= 1.10 * pr.fail05_jury)
    chk = dict(net_rescued=int(pr.rescued - pr.new_fail), c1=c1, ci_lo=float(pr.ci_lo), c2=c2,
               fail05=[int(pr.fail05_jury), int(pr.fail05_merge)], c3=c3, verdict="PASS" if c1 and c2 and c3 else "FAIL")
    (out / "decision_rule_check.json").write_text(json.dumps(chk, indent=1))
    f = Path(a.s11a).expanduser()
    if f.exists():
        fa = pd.read_csv(f)
        ids = set(fa[fa.cause == "dropped_by_jury"].cache_id)
        dj = df[(df.split == "train_oof") & df.cache_id.isin(ids)]
        dj.to_csv(out / "dropped_by_jury.csv", index=False)
        print(f"\n36 dropped-by-jury patients: rescued (Dice>=0.1) at d = "
              + ", ".join(f"{d} mm: {int((dj[f'dice_d{d}'] >= 0.1).sum())}/{len(dj)}" for d in DS))
    pd.set_option("display.width", 220)
    cols = ["split", "d_mm", "changed", "mean_jury", "mean_merge", "diff", "ci_lo", "ci_hi", "fail01_jury",
            "fail01_merge", "rescued", "new_fail", "fail05_jury", "fail05_merge", "better", "worse"]
    print("\n" + S[cols].round(4).to_string(index=False))
    print(f"\nPRIMARY d={PRIMARY} mm (train OOF): net rescued {chk['net_rescued']} (>=3: {c1}); "
          f"CI lower {chk['ci_lo']:.4f} (> -0.002: {c2}); Dice<0.5 {chk['fail05']} (<=+10%: {c3}) -> {chk['verdict']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
