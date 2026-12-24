"""S11H (EXPLORATORY): is the one-click rescue robust to imperfect clicks? CPU part. Official test never read.

So far every simulated click was perfect: the deepest point of the expert tumour (S3v 'deep'). Here the click moves:
    deep         the S3v click (parity: must reproduce S3v Cn Dice exactly)
    interior     a random voxel of the largest expert component
    off2/off5/off10   the deep click moved 2 / 5 / 10 mm in a random 3D direction (may land outside the tumour)
    boundary     a random voxel on the surface of the largest expert component
Random variants: 5 repeats per patient, seeded by crc32(cache_id | variant | repeat).
Rescue = the 5 mm rule (E1a): click within 5 mm of a SegResNet candidate -> that candidate (Cn); otherwise
nnInteractive. nnInteractive with a moved click needs the GPU (busy until ~28 Dec), so here it is bounded:
    pessimistic  the patient keeps the automatic mask (no correction)
    optimistic   the patient gets the result of the perfect (deep) click, Cn or saved nnInteractive (S5m), as if
                 nnInteractive were robust to the moved click
The deep variant uses the saved nnInteractive mask in both (it is that click). Patients routed to nnInteractive
by a moved click are listed (needs_gpu.csv) for S11H part 2.
Queues: current, D, dual_max (S11E.2 10% queues, 108 each); everyone else keeps the automatic mask; all 1,080.
Measurements: paper definition (S11M) = longest 3D diameter of the largest component, S5a feret_diameter (+1 voxel
extent) for Cn, S5a for automatic / expert, S5m for nnInteractive. Size category T1 <= 20 < T2 <= 50 < T3; empty T0.
Endpoints per queue x variant (mean over repeats): mean Dice, Dice < 0.1, Dice < 0.5, category correct, click on
the right blob (Cn touches the expert tumour, among Cn rescues), routed to nnInteractive, harmful clicks (final
Dice < automatic Dice - 0.05 among the 108).
Pre-registered (decision_rule.json, written before any S11H metric):
    R1 robust: for each queue, Dice < 0.1 at off5 (pessimistic) <= deep + 5
    R2 ordering kept: dual_max Dice < 0.1 <= current at every variant (pessimistic)
Steps
    --step clicks   needs the cache + S3g case maps (CPU, ~10-20 min): clicks.csv; resumable
                    (clicks.partial.csv every 5 patients); run with OMP_NUM_THREADS=1 (as S5a)
    --step analyse  pandas only: summary.csv, needs_gpu.csv, verdict.json
Usage (server, cids env)
    OMP_NUM_THREADS=1 python -u scripts/s11h_click_robustness.py --step clicks --cache_root ~/data
    python -u scripts/s11h_click_robustness.py --step analyse
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s5a_answers as A  # noqa: E402

D_MM = 5.0
QUEUES = ["current", "D", "dual_max"]
VARIANTS = ["deep", "interior", "off2", "off5", "off10", "boundary"]
REPEATS = 5
HARM = 0.05
STRUCT = np.ones((3, 3, 3), bool)
RULE = dict(R1="each queue: Dice<0.1 at off5 (pessimistic) <= deep + 5",
            R2="dual_max Dice<0.1 <= current at every variant (pessimistic)",
            variants=VARIANTS, repeats=REPEATS, d_mm=D_MM, harm=HARM, label="EXPLORATORY",
            note="pre-registered 24 Dec 2026 before any S11H metric")


# ------------------------------------------------------------------------------------------ pure functions
def largest(gt):
    lab, n = ndimage.label(gt, structure=STRUCT)
    if n == 0:
        return np.zeros(gt.shape, bool)
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def make_click(variant, gt_big, p0, rng):
    """One click (voxel index tuple) for a variant; p0 = the deep click."""
    p0 = np.asarray(p0, int)
    if variant == "deep":
        return tuple(int(v) for v in p0)
    if variant in ("interior", "boundary"):
        pool = gt_big if variant == "interior" else gt_big & ~ndimage.binary_erosion(gt_big, structure=STRUCT)
        idx = np.argwhere(pool)
        return tuple(int(v) for v in idx[rng.integers(len(idx))])
    r = float(variant[3:])
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    p = np.clip(np.rint(p0 + r * u), 0, np.asarray(gt_big.shape) - 1).astype(int)
    return tuple(int(v) for v in p)


def nearest_blob(lab, p):
    """Same as s3u.nearest_blob: candidate under the click, else the nearest (Euclidean, voxels = mm)."""
    k = int(lab[tuple(p)])
    if k > 0:
        return lab == k, 0.0
    idx = np.argwhere(lab > 0)
    if not len(idx):
        return np.zeros(lab.shape, bool), np.nan
    d = np.sqrt(((idx - np.asarray(p)) ** 2).sum(1))
    j = int(np.argmin(d))
    return lab == lab[tuple(idx[j])], float(d[j])


def dice(m, g):
    s = int(m.sum()) + int(g.sum())
    return 0.0 if s == 0 else 2.0 * int((m & g).sum()) / s


def candidate_stats(lab, gt):
    """Per candidate k (computed once per patient): Dice, ml, diameter (S5a Feret), touches the tumour."""
    out = {}
    for k in np.unique(lab[lab > 0]).astype(int):
        m = lab == k
        out[k] = dict(cn_dice=dice(m, gt), cn_ml=float(m.sum()) / 1000, cn_diam=A.feret_diameter(m),
                      cn_touch=int(bool((m & gt).any())))
    return out


def click_row(lab, gt, p, stats=None):
    stats = candidate_stats(lab, gt) if stats is None else stats
    cn, dist = nearest_blob(lab, p)
    if not cn.any():
        return dict(inside=int(bool(gt[tuple(p)])), cn_k=0, cn_dist_mm=np.nan, cn_dice=0.0, cn_ml=0.0,
                    cn_diam=np.nan, cn_touch=0)
    k = int(lab[tuple(np.argwhere(cn)[0])])
    return dict(inside=int(bool(gt[tuple(p)])), cn_k=k, cn_dist_mm=dist, **stats[k])


def category(d):
    d = np.asarray(d, float)
    return np.where(np.isnan(d), "T0", np.where(d <= 20, "T1", np.where(d <= 50, "T2", "T3")))


# ------------------------------------------------------------------------------------------ steps
def step_clicks(a, out):
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    q = pd.read_csv(a.queues, index_col=0)
    need = set(q.index[(q[QUEUES] == 1).any(axis=1)])
    oc = pd.read_csv(a.s3v)
    oc = oc[(oc.split == "train_oof") & (oc.click == "deep")].drop_duplicates("cache_id").set_index("cache_id")
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    cases = dict(require_cases(pd.read_csv(a.splits), root, "train"))
    cdir = Path(a.train_cases).expanduser()
    cdir = cdir if any(cdir.glob("*.npz")) else next(cdir.rglob("*.npz")).parent
    part = out / "clicks.partial.csv"
    rows = pd.read_csv(part).to_dict("records") if part.exists() else []
    done = {r["cache_id"] for r in rows}
    todo = [c for c in sorted(need) if c not in done]
    print(f"S11H clicks | {len(need)} queue patients ({len(done)} already done)", flush=True)
    t0 = time.time()
    for i, cid in enumerate(todo):
        _, gt = load_case(cases[cid])
        gt = gt > 0
        lab = np.load(cdir / f"{cid}.npz")["lab"]
        big = largest(gt)
        stats = candidate_stats(lab, gt)
        p0 = json.loads(str(oc.loc[cid, "click_xyz"]))
        for v in VARIANTS:
            for rep in range(1 if v == "deep" else REPEATS):
                rng = np.random.default_rng(zlib.crc32(f"{cid}|{v}|{rep}".encode()))
                p = make_click(v, big, p0, rng)
                r = click_row(lab, gt, p, stats)
                if v == "deep" and abs(r["cn_dice"] - float(oc.loc[cid, "Cn_dice"])) > 1e-6:
                    raise SystemExit(f"PARITY FAILED {cid}: Cn Dice {r['cn_dice']} vs S3v {oc.loc[cid, 'Cn_dice']}")
                rows.append(dict(cache_id=cid, variant=v, rep=rep, click_xyz=json.dumps(list(p)), **r))
        if (i + 1) % 5 == 0 or i + 1 == len(todo):
            pd.DataFrame(rows).to_csv(part, index=False)
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} patients | {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(out / "clicks.csv", index=False)
    if part.exists():
        part.unlink()
    print(f"PARITY OK (deep click reproduces S3v) -> {out / 'clicks.csv'}")


def base_table(a):
    oc = pd.read_csv(a.s3v)
    oc = oc[(oc.split == "train_oof") & (oc.click == "deep")].drop_duplicates("cache_id").set_index("cache_id")
    q = pd.read_csv(a.queues, index_col=0)
    t = pd.DataFrame(index=q.index)
    t["B_dice"], t["B_ml"] = oc.B_dice.reindex(t.index), oc.B_ml.reindex(t.index)
    m = pd.read_csv(a.s5a)
    m = m[m.split == "train_oof"] if "split" in m else m
    for name, tag in (("auto", "A"), ("expert", "X")):
        s = m[m["mask"] == name].drop_duplicates("cache_id").set_index("cache_id").reindex(t.index)
        t[f"{tag}_diam"] = s.diameter_mm.astype(float).where((s.volume_ml > 0) & (s.n_lesions > 0))
    n = pd.read_csv(a.s5m)
    n = n[(n["mask"] == "nni_post1") & (n.split == "train_oof")].drop_duplicates("cache_id").set_index("cache_id")
    t["nni_dice"] = n.dice.reindex(t.index)
    t["nni_diam"] = n.diameter_mm.reindex(t.index).where(n.volume_ml.reindex(t.index) > 0)
    return t, q


def deep_rescue(t, ck):
    """Per patient, the outcome of the perfect (deep) click: Cn if within 5 mm, else the saved nnInteractive mask."""
    c = ck[ck.variant == "deep"].set_index("cache_id").reindex(t.index)
    cn = (c.cn_dist_mm <= D_MM).fillna(False).to_numpy()
    return pd.DataFrame(dict(dice=np.where(cn, c.cn_dice, t.nni_dice), diam=np.where(cn, c.cn_diam, t.nni_diam),
                             via_cn=cn), index=t.index)


def evaluate(t, q, ck, deep, queue, variant, rep, mode):
    """Final per-patient Dice / diameter for one queue, click variant, repeat and nnInteractive bound.
    A moved click that misses every blob: pessimistic -> automatic mask; optimistic -> the deep-click rescue."""
    sel = q[queue].to_numpy() == 1
    c = ck[(ck.variant == variant) & (ck.rep == rep)].set_index("cache_id").reindex(t.index)
    cn = sel & (c.cn_dist_mm <= D_MM).fillna(False).to_numpy()
    nn = sel & ~cn
    fb = nn if (mode == "optimistic" or variant == "deep") else np.zeros(len(t), bool)
    if fb.any() and deep.dice[fb].isna().any():
        raise SystemExit(f"{queue}/{variant}: {int(deep.dice[fb].isna().sum())} patients lack a saved "
                         "nnInteractive mask")
    d = np.where(cn, c.cn_dice, np.where(fb, deep.dice, t.B_dice)).astype(float)
    diam = np.where(cn, c.cn_diam, np.where(fb, deep.diam, t.A_diam)).astype(float)
    ok = category(diam) == category(t.X_diam)
    harm = sel & (d < t.B_dice.to_numpy() - HARM)
    return dict(mean_dice=float(d.mean()), fail01=int((d < 0.1).sum()), fail05=int((d < 0.5).sum()),
                cat_ok=float(ok.mean()), right_blob=float(c.cn_touch[cn].mean()) if cn.any() else np.nan,
                n_cn=int(cn.sum()), n_nni=int(nn.sum()), harmful=int(harm.sum())), nn


def step_analyse(a, out):
    t, q = base_table(a)
    ck = pd.read_csv(out / "clicks.csv")
    deep = deep_rescue(t, ck)
    rows, gpu = [], []
    for queue in QUEUES:
        for v in VARIANTS:
            for mode in ("pessimistic", "optimistic"):
                reps = [evaluate(t, q, ck, deep, queue, v, r, mode) for r in range(1 if v == "deep" else REPEATS)]
                res = pd.DataFrame([x[0] for x in reps]).mean()
                rows.append(dict(queue=queue, variant=v, nni_bound=mode, **res.to_dict()))
                if mode == "pessimistic" and v != "deep":
                    for r, (_, nn) in enumerate(reps):
                        gpu += [dict(cache_id=c, variant=v, rep=r) for c in t.index[nn]]
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    g = pd.DataFrame(gpu).drop_duplicates()
    g.to_csv(out / "needs_gpu.csv", index=False)
    p = s[s.nni_bound == "pessimistic"].set_index(["queue", "variant"])
    r1 = {qq: bool(p.loc[(qq, "off5"), "fail01"] <= p.loc[(qq, "deep"), "fail01"] + 5) for qq in QUEUES}
    r2 = {v: bool(p.loc[("dual_max", v), "fail01"] <= p.loc[("current", v), "fail01"]) for v in VARIANTS}
    ver = dict(label=RULE["label"], R1=r1, R1_holds=all(r1.values()), R2=r2, R2_holds=all(r2.values()),
               needs_gpu_patient_clicks=int(len(g)), needs_gpu_patients=int(g.cache_id.nunique()) if len(g) else 0)
    (out / "verdict.json").write_text(json.dumps(ver, indent=1))
    pd.set_option("display.width", 200)
    print(f"S11H click robustness (exploratory) | {len(t)} patients | queues of {int(q[QUEUES[0]].sum())}\n")
    for mode in ("pessimistic", "optimistic"):
        print(f"[{mode}: moved clicks that miss every blob -> "
              f"{'automatic mask kept' if mode == 'pessimistic' else 'deep-click result'}]")
        x = s[s.nni_bound == mode].drop(columns="nni_bound")
        print(x.round(4).to_string(index=False), "\n")
    print("verdict:", json.dumps(ver, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["clicks", "analyse"], required=True)
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--s3v", default=str(ROOT / "outputs" / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers" / "measures.csv"))
    ap.add_argument("--s5m", default=str(ROOT / "outputs" / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--queues", default=str(ROOT / "outputs" / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11h_click_robustness"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if a.step == "clicks":
        (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
        step_clicks(a, out)
    else:
        if not (out / "decision_rule.json").exists() or not (out / "clicks.csv").exists():
            raise SystemExit("clicks.csv missing: run (or resume) --step clicks first")
        step_analyse(a, out)


if __name__ == "__main__":
    main()
