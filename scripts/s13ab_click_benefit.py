"""S13A + S13B (descriptive / gate): who actually benefits from one click, and is there room to choose patients by
benefit instead of by failure risk? Pandas / CPU only. 1,080 SegResNet out-of-fold patients; official test never read.

S13A  per patient: Dice before (automatic jury mask) and after one click with the final rule (5 mm: SegResNet blob Cn
      from S3v, else the saved nnInteractive mask from S5m; neither saved -> after unknown), gain = after - before;
      outcome beneficial (gain > +0.05), neutral, harmful (gain < -0.05), unknown. By failure mechanism (S11E.2):
      persistent (raw SegResNet < 0.1 and jury < 0.1), jury-created (raw >= 0.1, jury < 0.1), other. Spearman
      correlation of each QC risk (current, rejection-aware = D, dual-risk) with the gain.
S13B  10% queues (108), final mean Dice / Dice < 0.1 / Dice < 0.5 over all 1,080:
          current, D, dual_max (S11E.2 queues); oracle lowest Dice (S11G); oracle max Dice gain; oracle max severe
          rescue (rescued Dice < 0.1 first, then gain). Unknown 'after' counts as no gain (pessimistic; counted).
Pre-registered gate (decision_rule.json before any S13 metric): build a benefit model (S13C) only if the better
benefit oracle beats the rejection-aware QC (D) by >= 0.010 mean Dice OR >= 5 fewer Dice < 0.1.
Outputs (<out>): decision_rule.json, per_patient.csv, mechanism.csv, queues.csv, verdict.json
Usage (server, cids env)
    python -u scripts/s13ab_click_benefit.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_Q = 108
EPS = 0.05
RULE = dict(gate="best benefit oracle vs D at 10%: mean Dice >= D + 0.010 OR Dice<0.1 <= D - 5 -> build S13C",
            click="5 mm rule: Cn (S3v) else saved nnInteractive (S5m); unknown after = no gain (pessimistic)",
            label="GATE (descriptive)", note="pre-registered 24 Dec 2026 before any S13 metric")


def build(a):
    oc = pd.read_csv(a.s3v)
    oc = oc[(oc.split == "train_oof") & (oc.click == "deep")].drop_duplicates("cache_id").set_index("cache_id")
    rk = pd.read_csv(a.risks, index_col=0)
    df = pd.DataFrame(index=rk.index)
    df["before"] = oc.B_dice.reindex(df.index).astype(float)
    nn = pd.read_csv(a.s5m)
    nn = nn[(nn["mask"] == "nni_post1") & (nn.split == "train_oof")].drop_duplicates("cache_id").set_index("cache_id")
    cn = (oc.cn_dist_mm.reindex(df.index) <= 5.0).fillna(False).to_numpy()
    nni = nn.dice.reindex(df.index).to_numpy(float)
    df["route"] = np.where(cn, "blob", np.where(np.isfinite(nni), "nnInteractive", "unknown"))
    df["after"] = np.where(cn, oc.Cn_dice.reindex(df.index), nni)
    df.loc[df.route == "unknown", "after"] = np.nan
    df["gain"] = df.after - df.before
    df["outcome"] = np.select([df.gain.isna(), df.gain > EPS, df.gain < -EPS], ["unknown", "beneficial", "harmful"],
                              "neutral")
    df["mechanism"] = np.where(rk.persistent == 1, "persistent", np.where(rk.jury_created == 1, "jury-created", "other"))
    for c in ("current", "D", "dual_max"):
        df[f"risk_{c}"] = rk[c].astype(float)
    if df.before.isna().any():
        raise SystemExit("S3v does not cover every patient")
    if (df.before < 0.1).sum() != int(rk.fail01.sum()):
        raise SystemExit("parity: S3v failures differ from S11E.2 fail01")
    q = pd.read_csv(a.queues, index_col=0).reindex(df.index)
    return df, q


def final(df, sel):
    g = df.gain.fillna(0.0).to_numpy()
    d = df.before.to_numpy() + np.where(sel, g, 0.0)
    return dict(mean_dice=float(d.mean()), fail01=int((d < 0.1).sum()), fail05=int((d < 0.5).sum()),
                unknown_in_queue=int((sel & (df.route == "unknown").to_numpy()).sum()),
                harmful_in_queue=int((sel & (df.outcome == "harmful").to_numpy()).sum()))


def top(score, cid, n=None):
    n = N_Q if n is None else n
    order = np.lexsort((np.asarray(cid), -np.asarray(score, float)))
    sel = np.zeros(len(score), bool); sel[order[:n]] = True
    return sel


def main(argv=None):
    from scipy.stats import spearmanr
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3v", default=str(O / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5m", default=str(O / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--risks", default=str(O / "s11e2_dual_qc" / "risks.csv"))
    ap.add_argument("--queues", default=str(O / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--out", default=str(O / "s13ab_click_benefit"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    df, q = build(a)
    df.to_csv(out / "per_patient.csv")
    cid = df.index.to_numpy()

    mech = []
    for m, g in [("all", df)] + list(df.groupby("mechanism")):
        k = g[g.route != "unknown"]
        mech.append(dict(mechanism=m, n=len(g), known=len(k), unknown=int((g.route == "unknown").sum()),
                         via_blob=int((g.route == "blob").sum()), via_nnInteractive=int((g.route == "nnInteractive").sum()),
                         beneficial=int((g.outcome == "beneficial").sum()), neutral=int((g.outcome == "neutral").sum()),
                         harmful=int((g.outcome == "harmful").sum()), mean_gain_known=float(k.gain.mean()) if len(k) else np.nan,
                         rescued=int(((g.before < 0.1) & (g.after >= 0.1)).sum()),
                         severe=int((g.before < 0.1).sum())))
    mech = pd.DataFrame(mech)
    mech.to_csv(out / "mechanism.csv", index=False)
    k = df[df.route != "unknown"]
    corr = {c: float(spearmanr(k[f"risk_{c}"].replace(np.inf, 1e9), k.gain).correlation) for c in ("current", "D", "dual_max")}

    rows = [dict(queue="no click", **final(df, np.zeros(len(df), bool)))]
    for c in ("current", "D", "dual_max"):
        rows.append(dict(queue=c, **final(df, q[c].to_numpy() == 1)))
    g0 = df.gain.fillna(0.0).to_numpy()
    rows.append(dict(queue="oracle lowest Dice", **final(df, top(-df.before.to_numpy(), cid))))
    rows.append(dict(queue="oracle max gain", **final(df, top(g0, cid))))
    rescue = ((df.before < 0.1) & (df.after >= 0.1)).to_numpy().astype(float)
    rows.append(dict(queue="oracle max rescue", **final(df, top(rescue * 10 + g0, cid))))
    rows.append(dict(queue="everyone (1,080)", **final(df, np.ones(len(df), bool))))
    qt = pd.DataFrame(rows)
    qt.to_csv(out / "queues.csv", index=False)
    d = qt.set_index("queue").loc["D"]
    best = qt[qt.queue.isin(["oracle max gain", "oracle max rescue"])].sort_values("mean_dice", ascending=False).iloc[0]
    go = bool(best.mean_dice >= d.mean_dice + 0.010 or best.fail01 <= d.fail01 - 5)
    ver = dict(label=RULE["label"], D=d.to_dict(), best_oracle=best.to_dict(), dice_headroom=float(best.mean_dice - d.mean_dice),
               fail01_headroom=int(d.fail01 - best.fail01), spearman_risk_vs_gain=corr,
               decision="GO: build S13C benefit model" if go else "NO-GO: no room for a benefit model")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))

    pd.set_option("display.width", 200)
    print(f"S13A/B click benefit | {len(df)} patients | queue {N_Q}\n")
    print("S13A outcome of one click by failure mechanism (gain = Dice after - before; +-0.05 bands):")
    print(mech.round(4).to_string(index=False))
    print("\nSpearman correlation of QC risk with click gain (known patients):", json.dumps({k_: round(v, 3) for k_, v in corr.items()}))
    print("\nS13B final results over 1,080 (unknown after = no gain):")
    print(qt.round(4).to_string(index=False))
    print("\nverdict:", json.dumps({k_: v for k_, v in ver.items() if k_ not in ("D", "best_oracle")}, indent=1, default=float))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
