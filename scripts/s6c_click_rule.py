"""S6c (E1a): can a ONE-LINE rule replace the tool-choice agent and the fine-tuned SAM? CPU, development only.

Version 1 one-click rescue: a gradient-boosting agent (200 trees, 7 post-click clues) chooses between the nearest
SegResNet candidate (Cn) and F_max (fine-tuned SAM-Med3D fused with SegResNet's probability).
Simplified rule (no training, no SAM):
    click inside or within D = 5 mm of a candidate blob  -> keep that blob (Cn)
    otherwise (or no candidate at all)                    -> frozen nnInteractive v1.0, one positive point (nni_post1)
Same patients and the same simulated click as S5m (Version 1 QC review queue, S3v 'deep' click); every mask was
already measured (S5d: cn, fmax, v1_rescue; S5m: nni_post1), so this step only re-combines existing rows.

Frozen claim (click_rule_rule.json written before anything is scored; train OOF queue decides, val reported;
paired patient bootstrap n 5000, seed 0)
    R1  mean Dice(rule) - mean Dice(v1_rescue): 95% CI lower bound > -0.02  ("not worse by more than 0.02")
Reported: Dice < 0.1 / < 0.5, answer acceptability (S5f thresholds), All-Fields-Correct, size error, share sent to
nnInteractive; reference arms auto / always_cn / always_nni / rule with F_max instead of nnInteractive;
EXPLORATORY: the rule at D = 0, 2, 10, 20 mm (labelled, not used for the claim).
Usage (any env with pandas)
    python -u scripts/s6c_click_rule.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

D_MM = 5.0
D_EXPLORE = [0.0, 2.0, 10.0, 20.0]
MARGIN = 0.02
QUESTIONS = ["mask", "stage", "size", "volume", "lesions", "side"]
CLAIM_Q = ["stage", "size", "volume", "lesions"]
REPORT_Q = ["side", "lesions", "size", "volume", "stage"]
RULE = dict(rule=f"click within {D_MM} mm of a candidate blob (S3v cn_dist_mm <= {D_MM}) -> that blob (Cn); "
                 "else, or no candidate -> nnInteractive post1 (S5m nni_post1)",
            R1=f"train OOF queue: mean Dice(rule) - mean Dice(v1_rescue), paired bootstrap 95% CI lower bound > -{MARGIN}",
            population="S5m patients (Version 1 QC queue) that have an nni_post1 mask", click="S3v deep click",
            exploratory=f"rule at D in {D_EXPLORE} mm", bootstrap=dict(n=5000, seed=0))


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


def load(a):
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv").rename(columns={"mask": "tool"})
    s5d = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv").rename(columns={"mask": "tool"})
    nni = pd.read_csv(Path(a.s5m).expanduser() / "click_measures_nni.csv").rename(columns={"mask": "tool"})
    oc = pd.read_csv(Path(a.s3v_out).expanduser() / "outcomes.csv")
    oc = oc[oc.click == "deep"].drop_duplicates(["split", "cache_id"]).set_index(["split", "cache_id"])
    df = pd.concat([m5a[m5a.tool.isin(["expert", "auto"])], s5d, nni[nni.tool == "nni_post1"]], ignore_index=True)
    df = df[df.split != "test"]                                                       # development data only
    return df, oc


def rule_choice(dist, d_mm):
    """'cn' if the click is within d_mm of a candidate, else 'nni' (also when there is no candidate: NaN)."""
    dist = np.asarray(dist, float)
    return np.where(np.isfinite(dist) & (dist <= d_mm), "cn", "nni")


def arms_for_split(df, oc, split):
    d = df[df.split == split]
    ids = sorted(set(d[d.tool == "nni_post1"].cache_id))
    if not ids:
        return None
    ids = pd.Index(ids, name="cache_id")
    get = {t: d[d.tool == t].set_index("cache_id").reindex(ids) for t in
           ("expert", "auto", "cn", "fmax", "v1_rescue", "nni_post1")}
    for t in ("cn", "fmax", "v1_rescue", "nni_post1"):
        if get[t].dice.isna().any():
            raise SystemExit(f"{split}: {int(get[t].dice.isna().sum())} queue patients have no '{t}' row")
    dist = oc.loc[[(split, c) for c in ids], "cn_dist_mm"].to_numpy(float)
    cols = get["cn"].columns.intersection(get["nni_post1"].columns)

    def pick(choice, other):
        out = get["cn"][cols].copy()
        sel = choice != "cn"
        out.loc[sel, cols] = get[other].loc[sel, cols].to_numpy()
        return out

    arms = {"auto": get["auto"], "v1_rescue": get["v1_rescue"], "always_cn": get["cn"],
            "always_nni": get["nni_post1"], "always_fmax": get["fmax"]}
    ch = rule_choice(dist, D_MM)
    arms["rule5_nni"] = pick(ch, "nni_post1")
    arms["rule5_fmax"] = pick(ch, "fmax")
    for dm in D_EXPLORE:
        arms[f"explore_rule{int(dm)}_nni"] = pick(rule_choice(dist, dm), "nni_post1")
    share = {n: float((rule_choice(dist, dm) == "nni").mean()) for n, dm in
             [("rule5_nni", D_MM), ("rule5_fmax", D_MM)] + [(f"explore_rule{int(x)}_nni", x) for x in D_EXPLORE]}
    return ids, get["expert"], arms, share


def summarise(split, ids, e, arms, share):
    rows, ok = [], {}
    for n, x in arms.items():
        ok[n] = acceptable(x, e)
        rows.append(dict(split=split, arm=n, n=len(ids), dice=x.dice.mean(), dice_median=x.dice.median(),
                         lt_0_1=int((x.dice < 0.1).sum()), lt_0_5=int((x.dice < 0.5).sum()),
                         **{f"ok_{q}": ok[n][q].mean() for q in QUESTIONS},
                         mean_4=ok[n][CLAIM_Q].mean(axis=1).mean(), all_fields=ok[n][REPORT_Q].min(axis=1).mean(),
                         size_mae_mm=(x.diameter_mm - e.diameter_mm).abs().mean(), share_to_nni=share.get(n, np.nan)))
    comp = []
    for n in arms:
        if n == "v1_rescue":
            continue
        dd, cd = paired(arms[n].dice, arms["v1_rescue"].dice)
        dm, cm = paired(ok[n][CLAIM_Q].mean(axis=1), ok["v1_rescue"][CLAIM_Q].mean(axis=1))
        dt, ct = paired(ok[n]["stage"], ok["v1_rescue"]["stage"])
        comp.append(dict(split=split, arm=n, dice_diff=dd, dice_ci_lo=cd[0], dice_ci_hi=cd[1], stage_diff=dt,
                         stage_ci_lo=ct[0], stage_ci_hi=ct[1], mean4_diff=dm, mean4_ci_lo=cm[0], mean4_ci_hi=cm[1]))
    return rows, comp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6c_click_rule"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--s5m", default=str(ROOT / "outputs" / "s5m_click_baselines"))
    ap.add_argument("--s3v_out", default=str(ROOT / "outputs" / "s3v_review_agent_oof"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "click_rule_rule.json").exists():
        (out / "click_rule_rule.json").write_text(json.dumps(RULE, indent=1))       # frozen before scoring
    df, oc = load(a)
    rows, comps, claims = [], [], {}
    for split in ("train_oof", "val"):
        r = arms_for_split(df, oc, split)
        if r is None:
            continue
        s, c = summarise(split, *r)
        rows += s; comps += c
        if split == "train_oof":
            x = next(z for z in c if z["arm"] == "rule5_nni")
            claims["R1_rule_vs_v1_rescue"] = dict(dice_diff=x["dice_diff"], ci95=[x["dice_ci_lo"], x["dice_ci_hi"]],
                                                  margin=-MARGIN, holds=bool(x["dice_ci_lo"] > -MARGIN))
    S, C = pd.DataFrame(rows), pd.DataFrame(comps)
    S.to_csv(out / "rule_summary.csv", index=False); C.to_csv(out / "rule_comparisons.csv", index=False)
    (out / "rule_claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 230)
    print(S[["split", "arm", "n", "dice", "dice_median", "lt_0_1", "lt_0_5", "ok_stage", "ok_size", "ok_volume",
             "ok_lesions", "mean_4", "all_fields", "size_mae_mm", "share_to_nni"]].round(3).to_string(index=False))
    print("\neach arm minus v1_rescue (paired bootstrap):")
    print(C.round(4).to_string(index=False))
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
