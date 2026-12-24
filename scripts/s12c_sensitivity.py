"""S12c (A8, descriptive): are the results sensitive to the three fixed settings? Pandas / CPU only.

1,080 SegResNet out-of-fold training patients; official test never read. No model is refitted.
    (a) jury retention threshold: global t in 0.20 ... 0.70 applied to the out-of-fold jury scores (S3n
        jury_scores.csv), versus the per-fold thresholds chosen by inner CV (reference; must reproduce B0_rad).
        Keep rule as the jury: K = 1 -> keep it; no candidate >= t -> keep the highest score. Mask Dice from the
        candidate overlap counts (S3k train_oof_table.csv: inter_vox, size_vox, gt_vox).
    (b) QC review budget 5 / 10 / 15 / 20 / 30% for the current, D and dual_max risks (S11E.2 risks.csv; same
        ordering as S11E.2, parity: the 10% queues must reproduce queues.csv), one click each (5 mm rule).
    (c) click-routing radius R = 0 / 3 / 5 / 8 / 10 / 15 mm and 'always the nearest blob' at the 10% budget.
    One-click outcomes: Cn from S3v (deep click, all patients); nnInteractive from S5m where saved. A patient routed
    to nnInteractive without a saved mask keeps the automatic mask (pessimistic) and is counted (nni_missing).
Endpoints: mean Dice, Dice < 0.1, Dice < 0.5.
Outputs (<out>): threshold.csv, budget.csv, radius.csv
Usage (server, cids env)
    python -u scripts/s12c_sensitivity.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.30]
RADII = [0.0, 3.0, 5.0, 8.0, 10.0, 15.0, np.inf]
ARMS = ["current", "D", "dual_max"]


def review(risk, cid, frac):
    """As s11e_qc_rejection.review: top round(frac N) by risk, ties by cache_id."""
    n = int(round(frac * len(risk)))
    order = np.lexsort((np.asarray(cid), -np.asarray(risk, float)))
    sel = np.zeros(len(risk), bool)
    sel[order[:n]] = True
    return sel


def jury_dice(cand, t=None):
    """Per patient Dice with threshold t (None -> the stored per-fold 'kept' flags)."""
    out = {}
    for cid, g in cand.groupby("cache_id", sort=True):
        g = g[g.k >= 0]
        G = float(cand.loc[cand.cache_id == cid, "gt_vox"].iloc[0])
        if len(g) == 0:
            out[cid] = 0.0
            continue
        if t is None:
            keep = g.kept.astype(bool).to_numpy()
        elif len(g) == 1:
            keep = np.ones(1, bool)
        else:
            s = g.score.to_numpy(float)
            keep = s >= t
            if not keep.any():
                keep = np.zeros(len(g), bool); keep[int(np.argmax(s))] = True
        inter, size = g.inter_vox.to_numpy(float)[keep].sum(), g.size_vox.to_numpy(float)[keep].sum()
        out[cid] = 0.0 if size + G == 0 else 2.0 * inter / (size + G)
    return pd.Series(out)


def summary(d):
    d = np.asarray(d, float)
    return dict(mean_dice=float(d.mean()), fail01=int((d < 0.1).sum()), fail05=int((d < 0.5).sum()))


def final_dice(df, sel, radius):
    cn = sel & (df.cn_dist_mm <= radius).fillna(False).to_numpy()
    nn = sel & ~cn
    have = df.nni_dice.notna().to_numpy()
    d = np.where(cn, df.Cn_dice, np.where(nn & have, df.nni_dice, df.B_dice)).astype(float)
    return d, int((nn & ~have).sum()), int(cn.sum()), int(nn.sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--s3n", default=str(O / "s3n_qc"))
    ap.add_argument("--s3v", default=str(O / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5m", default=str(O / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--risks", default=str(O / "s11e2_dual_qc" / "risks.csv"))
    ap.add_argument("--queues", default=str(O / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--out", default=str(O / "s12c_sensitivity"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    s3k = Path(a.s3k).expanduser()

    # ---- (a) jury threshold
    tab = pd.read_csv(s3k / "train_oof_table.csv")[["cache_id", "k", "inter_vox", "size_vox", "gt_vox"]]
    js = pd.read_csv(Path(a.s3n).expanduser() / "jury_scores.csv")
    js = js[js.split == "train_oof"][["cache_id", "k", "score", "kept"]]
    cand = tab.merge(js, on=["cache_id", "k"], how="left")
    if cand[cand.k >= 0].score.isna().any():
        raise SystemExit("some candidates have no out-of-fold jury score")
    ref = pd.read_csv(s3k / "per_patient.csv")
    ref = ref[ref.split == "train_oof"].set_index("cache_id").B0_rad_dice
    base = jury_dice(cand)
    par = float((base - ref.reindex(base.index)).abs().max())
    print(f"(a) parity per-fold thresholds vs S3k B0_rad: max |Dice diff| {par:.2e}", flush=True)
    if par > 1e-6:
        raise SystemExit("jury threshold parity failed")
    rows = [dict(threshold="per-fold (inner CV)", **summary(base))]
    for t in THRESHOLDS:
        rows.append(dict(threshold=f"{t:.2f}", **summary(jury_dice(cand, t))))
    th = pd.DataFrame(rows)
    th.to_csv(out / "threshold.csv", index=False)

    # ---- (b), (c) QC budget and click radius
    oc = pd.read_csv(a.s3v)
    oc = oc[(oc.split == "train_oof") & (oc.click == "deep")].drop_duplicates("cache_id").set_index("cache_id")
    rk = pd.read_csv(a.risks, index_col=0)
    q10 = pd.read_csv(a.queues, index_col=0).reindex(rk.index)
    df = oc.reindex(rk.index)
    nni = pd.read_csv(a.s5m)
    nni = nni[(nni["mask"] == "nni_post1") & (nni.split == "train_oof")].drop_duplicates("cache_id").set_index("cache_id")
    df["nni_dice"] = nni.dice.reindex(df.index)
    cid = rk.index.to_numpy()
    for arm in ARMS:
        if (review(rk[arm].to_numpy(float), cid, 0.10) != (q10[arm].to_numpy() == 1)).any():
            raise SystemExit(f"queue parity failed for {arm}")
    print("(b) parity: 10% queues reproduce S11E.2 queues.csv", flush=True)
    brows = [dict(arm="none", budget=0.0, **summary(df.B_dice), n_cn=0, n_nni=0, nni_missing=0)]
    for arm in ARMS:
        for b in BUDGETS:
            sel = review(rk[arm].to_numpy(float), cid, b)
            d, miss, ncn, nnn = final_dice(df, sel, 5.0)
            brows.append(dict(arm=arm, budget=b, **summary(d), n_cn=ncn, n_nni=nnn, nni_missing=miss))
    bu = pd.DataFrame(brows)
    bu.to_csv(out / "budget.csv", index=False)
    rrows = []
    for arm in ARMS:
        sel = q10[arm].to_numpy() == 1
        for r in RADII:
            d, miss, ncn, nnn = final_dice(df, sel, r)
            rrows.append(dict(arm=arm, radius_mm="always nearest blob" if np.isinf(r) else r, **summary(d),
                              n_cn=ncn, n_nni=nnn, nni_missing=miss))
    ra = pd.DataFrame(rrows)
    ra.to_csv(out / "radius.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nS12c sensitivity (A8, descriptive) | {len(df)} patients\n")
    print("(a) jury retention threshold:\n" + th.round(4).to_string(index=False))
    print("\n(b) QC budget (one click, 5 mm rule):\n" + bu.round(4).to_string(index=False))
    print("\n(c) click routing radius (10% queue):\n" + ra.round(4).to_string(index=False))
    print("\nnni_missing = routed to nnInteractive but no saved mask -> automatic mask kept (pessimistic)")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
