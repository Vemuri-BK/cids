"""S15c (pre-registered, development data): does an anatomical-position clue fix the jury's distant distractors?

Motivation (S15a / S15b): the radiomics jury (B0_rad, S3k) fails mostly by keeping a distant, bright, confident blob
(chest wall / axilla, other breast, far away in the same breast) and dropping the tumour. The jury has no absolute
position information (its only position clue is the distance to the most confident blob). S15b showed a merge rule
cannot help. Here three position clues are added per candidate, computed from a body outline on the pre-contrast
image (cache channel 0; no label, no model):
    anat_skin_depth_mm  distance (mm) from the candidate centre to the body surface (inside the body; 0 outside)
    anat_ap_rel         front-to-back position in that axial slice: 0 = front-most body voxel, 1 = back-most
    anat_lr_rel         side-to-side distance from the body midline in that slice / half the body width (0 middle,
                        1 body edge); relative to the patient's own body, so one- and two-breast fields of view work
Body outline: Otsu threshold of the pre-contrast image, axial hole filling, largest 3D component.
Cache is canonical RAS at 1 mm: axis 0 = left-right, axis 1 = posterior->anterior, axis 2 = inferior->superior.

Design: exactly the S3k recipe and code (same tables, same folds, same seeds, same inner selection, same pass
routes). Arm A = B0_rad (refit; must reproduce S3k per_patient exactly, else stop), arm B = B0_rad + 3 anatomy clues.
Pre-registered rule = S3k rule with A = B0_rad, B = B0_rad_anat (decision_rule.json written before any fitting):
    route 1: CI lower of mean Dice (B - A) > 0 and #Dice<0.1(B) <= #Dice<0.1(A)
    route 2: #Dice<0.1(B) <= 0.75 * #Dice<0.1(A) and mean Dice(B) >= mean Dice(A) - 0.005
    both:    #Dice<0.5(B) <= 1.10 * #Dice<0.5(A);  PASS (anatomy qualifies) if route 1 or route 2
Train OOF (1,080) decides; val (120) reported separately. Official test never read.
Outputs (<out>): anatomy_{train_oof,val}.csv (cached), {split}_table.csv, arms_summary.csv, paired_comparison.csv,
    per_patient.csv, dropped_by_jury.csv, decision_rule.json, decision_rule_check.json, provenance.json
Usage (server, cids env)
    OMP_NUM_THREADS=1 python -u scripts/s15c_anatomy_jury.py --cache_root ~/data --workers 4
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
ANAT = ["anat_skin_depth_mm", "anat_ap_rel", "anat_lr_rel"]
LR_AX, AP_AX, SI_AX = 0, 1, 2


def otsu(v, bins=256):
    """Otsu threshold (numpy; same idea as skimage.filters.threshold_otsu)."""
    h, e = np.histogram(v, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))])


def body_mask(pre):
    from scipy import ndimage as ndi
    v = pre[::2, ::2, ::2].ravel()
    t = otsu(v)
    m = pre > t
    m = ndi.binary_opening(m, iterations=1)
    for z in range(m.shape[SI_AX]):
        m[:, :, z] = ndi.binary_fill_holes(m[:, :, z])
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    return m


def anatomy_rows(cid, body, cands):
    """cands: rows with k, cx, cy, cz (voxel centre). Returns per-candidate anatomy clues."""
    from scipy.ndimage import distance_transform_edt
    dt = distance_transform_edt(body)
    sh = np.array(body.shape)
    out = []
    for k, cx, cy, cz in cands:
        c = np.clip(np.round([cx, cy, cz]).astype(int), 0, sh - 1)
        sl = body[:, :, c[2]]
        if not sl.any():
            out.append(dict(cache_id=cid, k=int(k), anat_skin_depth_mm=0.0, anat_ap_rel=np.nan, anat_lr_rel=np.nan))
            continue
        xs, ys = np.where(sl)
        y_front, y_back = ys.max(), ys.min()
        x_lo, x_hi = xs.min(), xs.max()
        ap = (y_front - cy) / max(y_front - y_back, 1)
        mid, half = (x_lo + x_hi) / 2.0, max((x_hi - x_lo) / 2.0, 1)
        out.append(dict(cache_id=cid, k=int(k), anat_skin_depth_mm=float(dt[tuple(c)]),
                        anat_ap_rel=float(ap), anat_lr_rel=float(abs(cx - mid) / half)))
    return out


def anatomy_job(job):
    from cids.data.cache import load_case
    cid, path, cands = job
    img, _ = load_case(Path(path))                  # the label is NOT used
    return anatomy_rows(cid, body_mask(img[0]), cands)


def kept_ids(s):
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() in ("", "nan"):
        return []
    return [int(float(x)) for x in str(s).split("+")]


def main(argv=None):
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    from cids.radiomics import RAD_ALL, RAD_VERSION
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--train", default=str(O / "s3g_oof_masks" / "train_features.csv"))
    ap.add_argument("--val", default=str(O / "s3f_jury_masks" / "s3f_jury" / "val_features.csv"))
    ap.add_argument("--train_rad", default=str(O / "s3h_radiomics" / "train_radiomics.csv"))
    ap.add_argument("--val_rad", default=str(O / "s3h_radiomics" / "val_radiomics.csv"))
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics" / "per_patient.csv"))
    ap.add_argument("--s11a", default=str(O / "s11a_failure_audit" / "failures.csv"))
    ap.add_argument("--out", default=str(O / "s15c_anatomy_jury"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    C = json.loads(Path(a.config).read_text())
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    rule = dict(K.RULE, A="B0_rad (S3k, refit)", B="B0_rad + " + " + ".join(ANAT),
                evaluated_on="train out-of-fold (1,080); val reported separately")
    (out / "decision_rule.json").write_text(json.dumps(rule, indent=1))            # frozen before any fitting
    FA = list(C["finder_features"]) + RAD_ALL + K.REL2
    FB = FA + ANAT
    S.check_whitelist(FB, C["forbidden_features"])
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    tables = {}
    for split, csv, radf, name in (("train_oof", a.train, a.train_rad, "train"), ("val", a.val, a.val_rad, "val")):
        csv, radf = Path(csv).expanduser(), Path(radf).expanduser()
        if not radf.exists():
            raise SystemExit(f"{split}: radiomics table not found: {radf}  (find ~/CIDS/outputs -name '*_radiomics.csv')")
        mf = radf.with_name(radf.name.replace(".csv", ".manifest.json"))
        if mf.exists():
            m = json.loads(mf.read_text())
            if int(m.get("rad_version", -1)) != int(RAD_VERSION):
                raise SystemExit(f"{split}: radiomics version {m.get('rad_version')} != code {RAD_VERSION}")
        df = pd.read_csv(csv)
        t = K.assemble(df, pd.read_csv(radf))
        paths = dict(require_cases(sp, Path(root), name))
        af = out / f"anatomy_{split}.csv"
        if af.exists():
            anat = pd.read_csv(af)
            print(f"{split}: using cached {af.name}", flush=True)
        else:
            real = t[t.k >= 0]
            jobs = [(cid, str(paths[cid]), g[["k", "cx", "cy", "cz"]].to_numpy(float).tolist())
                    for cid, g in real.groupby("cache_id", sort=True)]
            res = []
            if a.workers > 1:
                from multiprocessing import Pool
                with Pool(a.workers) as pool:
                    for i, r in enumerate(pool.imap_unordered(anatomy_job, jobs, chunksize=4)):
                        res.extend(r)
                        if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                            print(f"  {split} anatomy: {i + 1}/{len(jobs)}", flush=True)
            else:
                res = [r for j in jobs for r in anatomy_job(j)]
            anat = pd.DataFrame(res, columns=["cache_id", "k"] + ANAT)
            anat.to_csv(af, index=False)
        t = t.merge(anat, on=["cache_id", "k"], how="left", validate="one_to_one")
        t.loc[t.k < 0, ANAT] = 0.0
        t.to_csv(out / f"{split}_table.csv", index=False)
        tables[split] = J.load_patients(out / f"{split}_table.csv", FB, C["forbidden_features"])
    train, val = tables["train_oof"], tables["val"]
    print(f"S15c | train {len(train)} | val {len(val)} | A: {len(FA)} clues | B: {len(FB)} clues", flush=True)

    folds = S.assign_folds([p["cid"] for p in train], C["outer_folds"], C["seed"])
    arms = {"B0_rad": FA, "B0_rad_anat": FB}
    dec = {s: {n: {} for n in arms} for s in ("train_oof", "val")}

    def apply(split, pats, fitted):
        for n, (arm, model, t) in fitted.items():
            for p in pats:
                dec[split][n][p["cid"]] = J.decide_threshold(arm, model, p, t)

    sel = []
    for f in range(C["outer_folds"]):
        tr = [p for p in train if folds[p["cid"]] != f]
        te = [p for p in train if folds[p["cid"]] == f]
        seed = C["seed"] + 101 * (f + 1)
        fitted, log = {}, {}
        for n, cols in arms.items():
            arm, model, t, lg = K.fit_arm(n, cols, tr, C, seed)
            fitted[n], log[n] = (arm, model, t), lg
        apply("train_oof", te, fitted)
        sel.append(dict(fold=f, **log))
        print(f"outer fold {f}: " + " | ".join(f"{n} t={v['threshold']}" for n, v in log.items()), flush=True)
    fitted, log = {}, {}
    for n, cols in arms.items():
        arm, model, t, lg = K.fit_arm(n, cols, train, C, C["seed"])
        fitted[n], log[n] = (arm, model, t), lg
    apply("val", val, fitted)
    sel.append(dict(fold="final_for_val", **log))

    ref = pd.read_csv(Path(a.s3k).expanduser()).set_index(["split", "cache_id"]).B0_rad_dice
    summ, comp, pp, verdict = [], [], [], None
    for split, pats in (("train_oof", train), ("val", val)):
        d = {n: np.array([S.dice_counts(p["tgt"], dec[split][n][p["cid"]]) for p in pats]) for n in arms}
        r0 = np.array([ref.get((split, p["cid"]), np.nan) for p in pats])
        gap = float(np.nanmax(np.abs(d["B0_rad"] - r0))) if np.isfinite(r0).any() else np.inf
        if not np.isfinite(r0).all() or gap > 1e-9:
            raise SystemExit(f"parity FAIL ({split}): refit B0_rad differs from S3k (max {gap:.2e}, "
                             f"missing {int((~np.isfinite(r0)).sum())}); nothing scored")
        print(f"parity OK ({split}): refit B0_rad reproduces S3k exactly", flush=True)
        rows = {n: J.summarise(pats, dec[split][n], split, n) for n in arms}
        summ += list(rows.values())
        c = S.compare("B0_rad_anat", "B0_rad", d["B0_rad_anat"], d["B0_rad"], C, "all")
        c["split"] = split
        comp.append(c)
        for i, p in enumerate(pats):
            pp.append(dict(split=split, cache_id=p["cid"], collection=p["coll"], K=p["K"],
                           dice_rad=d["B0_rad"][i], dice_anat=d["B0_rad_anat"][i],
                           subset_rad=S.mask_str(p, dec[split]["B0_rad"][p["cid"]]),
                           subset_anat=S.mask_str(p, dec[split]["B0_rad_anat"][p["cid"]])))
        if split == "train_oof":
            verdict = K.rule_check(rows["B0_rad"], rows["B0_rad_anat"], c["ci95_lo"])
            verdict["anatomy_qualifies"] = verdict.pop("radiomics_qualify")
    P = pd.DataFrame(pp)
    pd.DataFrame(summ).to_csv(out / "arms_summary.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "paired_comparison.csv", index=False)
    P.to_csv(out / "per_patient.csv", index=False)
    (out / "decision_rule_check.json").write_text(json.dumps(verdict, indent=1))
    (out / "selected_thresholds.json").write_text(json.dumps(sel, indent=1, default=float))
    (out / "provenance.json").write_text(json.dumps(dict(script="scripts/s15c_anatomy_jury.py", config=C, rule=rule,
                                                         features_A=FA, features_B=FB, rad_version=RAD_VERSION),
                                                    indent=1, default=float))
    pd.set_option("display.width", 220)
    cols = ["split", "policy", "dice", "dice_median", "dice_lt_0_1", "dice_lt_0_5", "kept_n"]
    print("\n" + pd.DataFrame(summ)[[c for c in cols if c in pd.DataFrame(summ)]].round(4).to_string(index=False))
    print("\npaired B0_rad_anat - B0_rad (patient bootstrap):")
    print(pd.DataFrame(comp)[["split", "mean_diff", "ci95_lo", "ci95_hi", "better", "worse",
                              "new_fail_lt_0.1", "rescued_lt_0.1"]].round(4).to_string(index=False))
    tr = P[P.split == "train_oof"]
    print("\nby collection (train OOF): mean Dice rad -> anat, failures rad -> anat")
    for coll, g in tr.groupby("collection"):
        print(f"  {coll:6s} n={len(g):4d}  {g.dice_rad.mean():.4f} -> {g.dice_anat.mean():.4f}   "
              f"{int((g.dice_rad < 0.1).sum())} -> {int((g.dice_anat < 0.1).sum())}")
    f = Path(a.s11a).expanduser()
    if f.exists():
        fa = pd.read_csv(f)
        ids = set(fa[fa.cause == "dropped_by_jury"].cache_id)
        dj = tr[tr.cache_id.isin(ids)]
        dj.to_csv(out / "dropped_by_jury.csv", index=False)
        print(f"\n36 dropped-by-jury patients: rescued (Dice >= 0.1) by the anatomy jury {int((dj.dice_anat >= 0.1).sum())}/{len(dj)}")
    print("\nfrozen rule (train OOF):", json.dumps(verdict, indent=1))
    print(f"\nVERDICT: {'ANATOMY QUALIFIES' if verdict['anatomy_qualifies'] else 'keep B0_rad (anatomy does not qualify)'}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
