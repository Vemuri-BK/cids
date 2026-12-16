"""S6d (E6a): the synoptic report -- what the system hands to the clinician, and how often each field is right.
CPU, development data only (train OOF 1,080 + val 120); the test split is never read.

Report (deterministic; every number comes from the automatic mask = SegResNet candidates + radiomics jury, S3k B0_rad)
    QC header        Version 1 QC risk (S3n), tier HIGH = top 10% of the split (empty masks first), else LOW
    burden           side, lesion count (components >= 0.1 ml), unifocal / multifocal
    index lesion     3D longest diameter; longest AXIAL-slice diameter (+ slice); index and total volume
    T-stage          by 3D diameter and by axial diameter (AJCC size cut-offs 20 / 50 mm); flags: the two conventions
                     disagree; diameter within +-25% of a cut-off (the S5e router rule)
    provenance       every field 'automatic' (no clinician edit in this experiment)
    not assessed     T4 (chest wall / skin), axillary nodes, enhancement pattern -> radiologist
Each field is graded against the same quantity measured on the expert mask (S5f thresholds: size within 5 mm,
volume within 20%, stage exact, lesion count exact, side exact).
    All-Fields-Correct (3D)  side, lesions, 3D size, volume, 3D stage all acceptable
    All-Fields-Correct (2D)  side, lesions, axial size, volume, axial stage all acceptable
DESCRIPTIVE (report_rule.json written before scoring): field accuracy per split, and stratified by QC tier and by the
two flags, with patient-bootstrap 95% CIs (n 5000, seed 0). No pre-registered claim.

Steps (vlm env)
    python -u scripts/s6d_synoptic_report.py --step build --cache_root ~/data
    python -u scripts/s6d_synoptic_report.py --step evaluate --examples duke_123
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5a_answers as A  # noqa: E402
import s5e_routing as R  # noqa: E402
import s6b_caliper_realism as C  # noqa: E402

SIDE = {1: "right", -1: "left", 0: "none"}          # cache is RAS+ (index increases towards the patient's right)
FIELDS_3D = ["side", "lesions", "size_3d", "volume", "stage_3d"]
FIELDS_2D = ["side", "lesions", "size_axial", "volume", "stage_axial"]
QC_TOP = 0.10
RULE = dict(kind="descriptive", mask="S3k B0_rad (SegResNet candidates + radiomics jury)",
            fields_3d=FIELDS_3D, fields_2d=FIELDS_2D, tolerances=dict(size_mm=5.0, volume_rel=0.20),
            qc_tier=f"HIGH = top {QC_TOP:.0%} of the split by S3n risk (empty first)", near_cutoff="S5e router rule",
            bootstrap=dict(n=5000, seed=0), data="train OOF + val; test never read")


# ----------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------
def describe(mask, body, lr):
    """Report numbers of one mask (automatic or expert)."""
    r = A.answers(mask, body, lr)
    comps = A.components(mask)
    if comps:
        ax, sl = C.plane_diameters(comps[0], C.AXIAL_AXIS)
        idx_ml = float(comps[0].sum()) / 1000
    else:
        ax, sl, idx_ml = 0.0, -1, 0.0
    return dict(volume_ml=r["volume_ml"], index_ml=idx_ml, diameter_mm=r["diameter_mm"], axial_mm=ax,
                axial_slice=sl, t_stage=r["t_stage"], t_stage_axial=("T0" if not comps else A.t_stage(ax)),
                n_lesions=r["n_lesions"], side=r["side"])


def _build(job):
    from cids.data.cache import load_case
    cid, split, img_path, lab_path, kept, lr = job
    img, gt = load_case(img_path)
    gt = gt > 0; body = img[1] > 0
    lab = np.load(lab_path)["lab"]
    auto = np.isin(lab, kept) if kept else np.zeros(lab.shape, bool)
    row = dict(split=split, cache_id=cid, dice=A.dice(auto, gt))
    row.update({f"auto_{k}": v for k, v in describe(auto, body, lr).items()})
    row.update({f"expert_{k}": v for k, v in describe(gt, body, lr).items()})
    return row


def step_build(a, out):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    sp = pd.read_csv(a.splits)
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    jobs = []
    for split, cs, cdir in (("train_oof", "train", a.train_cases), ("val", "val", a.val_cases)):
        cd = Path(cdir).expanduser()
        cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
        q = pp[pp.split == split].set_index("cache_id")
        for cid, path in require_cases(sp, root, cs):
            s = q.loc[cid, "B0_rad_subset"] if cid in q.index else ""
            kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
            jobs.append((cid, split, path, cd / f"{cid}.npz", kept, lr))
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"S6d build | {len(jobs)} development patients | lr_axis {lr}", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_build, jobs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    ref = m5a[m5a["mask"] == "auto"].set_index(["split", "cache_id"]).diameter_mm
    d = (df.set_index(["split", "cache_id"]).auto_diameter_mm - ref.reindex(df.set_index(["split", "cache_id"]).index))
    print(f"parity automatic 3D diameter vs S5a: max |diff| {d.abs().max():.3f} mm")
    if d.abs().max() > 0.01:
        raise SystemExit("automatic diameters do not reproduce S5a: stop")
    df.to_csv(out / "report_fields.csv", index=False)
    print(f"-> {out / 'report_fields.csv'}")


# ----------------------------------------------------------------------------------------------
# evaluate
# ----------------------------------------------------------------------------------------------
def grade(df):
    vol = (np.abs(df.auto_volume_ml - df.expert_volume_ml) / np.maximum(df.expert_volume_ml, 1e-6)) <= 0.20
    g = pd.DataFrame(dict(side=df.auto_side == df.expert_side, lesions=df.auto_n_lesions == df.expert_n_lesions,
                          size_3d=(df.auto_diameter_mm - df.expert_diameter_mm).abs() <= 5.0,
                          size_axial=(df.auto_axial_mm - df.expert_axial_mm).abs() <= 5.0, volume=vol,
                          stage_3d=df.auto_t_stage == df.expert_t_stage,
                          stage_axial=df.auto_t_stage_axial == df.expert_t_stage_axial), index=df.index).astype(float)
    g["all_fields_3d"] = g[FIELDS_3D].min(axis=1)
    g["all_fields_2d"] = g[FIELDS_2D].min(axis=1)
    return g


def add_flags(df, qc_csv):
    order = list(A.qc_order(qc_csv, pd.Index(df.cache_id)))
    n = int(np.ceil(QC_TOP * len(order)))
    risk = pd.read_csv(Path(qc_csv).expanduser()).set_index("cache_id").risk_baseline
    df = df.copy()
    df["qc_risk"] = df.cache_id.map(risk).astype(float)
    df["qc_rank"] = df.cache_id.map({c: i + 1 for i, c in enumerate(order)})
    df["qc_tier"] = np.where(df.cache_id.isin(order[:n]), "HIGH", "LOW")
    df["near_cutoff"] = R.route(df.auto_diameter_mm, df.auto_volume_ml <= 0) == "caliper"
    df["conventions_disagree"] = df.auto_t_stage != df.auto_t_stage_axial
    return df


def boot_ci(x, B=5000, seed=0):
    x = np.asarray(x, float)
    if not len(x):
        return [np.nan, np.nan]
    bs = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def render(r, n_split):
    """Plain-text synoptic report for one patient row (with flags)."""
    split = "train (out-of-fold)" if r.split == "train_oof" else "validation"
    agree = "disagree -- state the convention used" if r.conventions_disagree else "agree"
    lines = [
        "SYNOPTIC BREAST DCE-MRI TUMOUR REPORT  (automatic; research use, not for diagnosis)",
        f"Patient: {r.cache_id}    Set: {split}",
        "",
        "QC",
        f"  Risk score {r.qc_risk:.3f} (rank {int(r.qc_rank)} of {n_split})  ->  {r.qc_tier} RISK"
        + ("  (would be sent for one-click review)" if r.qc_tier == "HIGH" else ""),
        "  Clinician help in this report: none",
        "",
        "TUMOUR BURDEN",
        f"  Side: {SIDE.get(int(r.auto_side), '?')}    Lesions (>= 0.1 ml): {int(r.auto_n_lesions)}    "
        f"Focality: {'multifocal' if r.auto_n_lesions >= 2 else ('unifocal' if r.auto_n_lesions == 1 else 'none found')}",
        "",
        "INDEX LESION (largest)",
        f"  Longest diameter, 3D:          {r.auto_diameter_mm:6.1f} mm",
        f"  Longest axial-slice diameter:  {r.auto_axial_mm:6.1f} mm  (axial slice {int(r.auto_axial_slice)})",
        f"  Volume: index {r.auto_index_ml:.1f} ml    total {r.auto_volume_ml:.1f} ml",
        "",
        "IMAGING T-STAGE (size only; AJCC cut-offs 20 / 50 mm)",
        f"  By 3D diameter: {r.auto_t_stage}    By axial diameter: {r.auto_t_stage_axial}    Conventions {agree}",
        f"  Diameter near a cut-off (within 25%): {'YES -- caliper check advised' if r.near_cutoff else 'no'}",
        "",
        "PROVENANCE",
        "  All fields: automatic (SegResNet candidates + radiomics jury); no clinician edit",
        "",
        "NOT ASSESSED BY THE SYSTEM",
        "  Radiologist to verify chest-wall / skin invasion (T4), axillary lymph nodes and enhancement pattern.",
        "",
        "-- reference (expert mask, for this study only) --",
        f"  3D {r.expert_diameter_mm:.1f} mm, axial {r.expert_axial_mm:.1f} mm, volume {r.expert_volume_ml:.1f} ml, "
        f"lesions {int(r.expert_n_lesions)}, stage {r.expert_t_stage} (3D) / {r.expert_t_stage_axial} (axial); "
        f"Dice {r.dice:.3f}",
    ]
    return "\n".join(lines) + "\n"


def step_evaluate(a, out):
    df = pd.read_csv(out / "report_fields.csv")
    df = df[df.split != "test"]
    parts = []
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        d = df[df.split == split]
        if len(d):
            parts.append(add_flags(d, qc))
    df = pd.concat(parts, ignore_index=True)
    g = grade(df)
    cols = FIELDS_3D + ["size_axial", "stage_axial", "all_fields_3d", "all_fields_2d"]
    rows = []
    for split in sorted(df.split.unique()):
        for strat in ("all", "qc_tier", "near_cutoff", "conventions_disagree"):
            groups = [("all", df.split == split)] if strat == "all" else \
                [(str(v), (df.split == split) & (df[strat] == v)) for v in sorted(df[strat].unique())]
            for name, sel in groups:
                for c in cols:
                    x = g.loc[sel, c]
                    rows.append(dict(split=split, stratum=strat, group=name, n=int(sel.sum()), field=c,
                                     accuracy=float(x.mean()) if len(x) else np.nan, ci_lo=boot_ci(x)[0],
                                     ci_hi=boot_ci(x)[1]))
    S = pd.DataFrame(rows)
    S.to_csv(out / "report_accuracy.csv", index=False)
    pd.concat([df, g.add_prefix("ok_")], axis=1).to_csv(out / "report_graded.csv", index=False)
    rdir = out / "reports"; rdir.mkdir(exist_ok=True)
    n_split = df.split.value_counts().to_dict()
    ex = [c for c in a.examples.split(",") if c]
    for split in df.split.unique():                       # also the riskiest patient and a multifocal one per split
        d = df[df.split == split]
        ex.append(d.sort_values("qc_rank").cache_id.iloc[0])
        mf = d[d.auto_n_lesions >= 2]
        if len(mf):
            ex.append(mf.cache_id.iloc[0])
    for cid in dict.fromkeys(ex):
        r = df[df.cache_id == cid]
        if not len(r):
            print(f"example {cid}: not a development patient, skipped"); continue
        r = r.iloc[0]
        (rdir / f"{cid}.txt").write_text(render(r, n_split[r.split]))
    with open(out / "reports.jsonl", "w") as f:
        for r in df.itertuples(index=False):
            f.write(json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in r._asdict().items()}) + "\n")
    pd.set_option("display.width", 200)
    for split in sorted(df.split.unique()):
        s = S[S.split == split]
        print(f"\n[{split}] field accuracy (all patients):")
        print(s[s.stratum == "all"].set_index("field")[["n", "accuracy", "ci_lo", "ci_hi"]].round(3).to_string())
        for strat in ("qc_tier", "near_cutoff", "conventions_disagree"):
            x = s[(s.stratum == strat) & s.field.isin(["all_fields_3d", "stage_3d", "size_3d", "lesions"])]
            print(f"\n[{split}] by {strat}:")
            print(x.pivot_table(index=["group", "n"], columns="field", values="accuracy").round(3).to_string())
    print(f"\nexample reports -> {rdir}")
    for cid in list(dict.fromkeys(ex))[:1]:
        p = rdir / f"{cid}.txt"
        if p.exists():
            print("\n" + p.read_text())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["build", "evaluate"], required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6d_synoptic_report"))
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--examples", default="duke_123")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "report_rule.json").exists():
        (out / "report_rule.json").write_text(json.dumps(RULE, indent=1))
    dict(build=step_build, evaluate=step_evaluate)[a.step](a, out)


if __name__ == "__main__":
    main()
