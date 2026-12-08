"""S5f: question-aware help -- the right human help depends on what the clinician asked for.
CPU only. Development data only (train OOF + val). Test refused.

Questions (same patients, same masks)
    mask     "Provide the tumour segmentation mask"      acceptable: Dice >= 0.5
    stage    "What is the imaging T-stage?"              acceptable: T-stage equal to the expert-mask stage
    size     "What is the longest diameter?"             acceptable: |d - d_expert| <= 5 mm
    volume   "What is the tumour volume?"                acceptable: |v - v_expert| / v_expert <= 20%
Help actions and what they change (from S5a / S5d; caliper simulated as the expert-mask diameter)
    none     automatic Version 1 answer
    click    Version 1 one-click rescue mask (S5d v1_rescue): changes mask, volume, diameter, stage
    caliper  radiologist diameter: fixes size and stage; mask and volume unchanged
Label per patient x question: the cheapest acceptable action (none 0 s < click 5 s < caliper 30 s);
'none' if no action makes the answer acceptable (help would waste time).

Policies (each gives an action and a priority score per patient x question; budget enforced by priority)
    qc_rule   priority = Version 1 QC risk; action: mask/volume -> click; stage/size -> caliper if the automatic
              diameter is near a cut-off (S5e router, TAU 0.25), else click
    router_B  learned router: gradient boosting on pre-help features (QC risk, automatic diameter, volume,
              lesions, distance to cut-offs, empty, question) predicting the label; out-of-fold on the S3k
              outer folds (train), all-train fit (val)
    agents    any decision file from S5g (MedGemma zero-shot / informed / LoRA)
    router_B and agents: priority = expected benefit per clinician second, max(P(click)/5 s, P(caliper)/30 s);
              action = the argmax (a caliper costs 6x a click, so it must be 6x as likely to help)
Grading: answer acceptability per question at equal clinician MINUTES (1% budget steps by priority).

Frozen claim (questions_rule.json written before any policy is fitted or graded; train OOF decides)
    C10  at the clinician minutes used by qc_rule at a 10% QC budget (per question), the LoRA-trained MedGemma's
         acceptability, averaged over the four questions, exceeds qc_rule's (paired patient bootstrap CI > 0)
    reported: router_B, zero-shot and informed MedGemma under the same budget; per-question tables.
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
import s5a_answers as A  # noqa: E402
import s5e_routing as R  # noqa: E402

QUESTIONS = ["mask", "stage", "size", "volume"]
QUESTION_TEXT = dict(
    mask="Provide the tumour segmentation mask for this breast DCE-MRI.",
    stage="What is the imaging T-stage (T1, T2 or T3 by size) of the tumour in this breast DCE-MRI?",
    size="What is the longest diameter (mm) of the largest tumour lesion in this breast DCE-MRI?",
    volume="What is the total tumour volume (ml) in this breast DCE-MRI?")
ACTIONS = ["none", "click", "caliper"]
COST = dict(none=0.0, click=5.0, caliper=30.0)
SIZE_TOL_MM, VOL_TOL, DICE_OK = 5.0, 0.20, 0.5
RULE = dict(acceptable=dict(mask=f"Dice >= {DICE_OK}", stage="T-stage == expert", size=f"|d - d_expert| <= {SIZE_TOL_MM} mm",
                            volume=f"|v - v_expert| / v_expert <= {VOL_TOL}"),
            label="cheapest acceptable action (none < click < caliper); 'none' if no action is acceptable",
            cost_seconds=COST,
            C10="at the minutes used by qc_rule at a 10% QC budget (per question), LoRA MedGemma acceptability "
                "averaged over questions > qc_rule (paired patient bootstrap 95% CI lower bound > 0)",
            caliper="simulated: expert-mask diameter (upper bound)", bootstrap=dict(n=5000, seed=0))


# ----------------------------------------------------------------------------------------------
# outcomes and labels
# ----------------------------------------------------------------------------------------------
def outcomes(m5a, mres):
    """One row per patient x question: acceptable under none / click / caliper, plus pre-help features."""
    e = m5a[m5a["mask"] == "expert"].set_index("cache_id")
    au = m5a[m5a["mask"] == "auto"].set_index("cache_id").reindex(e.index)
    v1 = mres[mres["mask"] == "v1_rescue"].set_index("cache_id").reindex(e.index)
    v1 = v1.where(v1.notna(), au)                                         # no rescue available -> automatic
    vol_ok = lambda v: (np.abs(v - e.volume_ml) / np.maximum(e.volume_ml, 1e-6)) <= VOL_TOL   # noqa: E731
    acc = dict(
        mask=dict(none=au.dice >= DICE_OK, click=v1.dice >= DICE_OK, caliper=au.dice >= DICE_OK),
        stage=dict(none=au.t_stage == e.t_stage, click=v1.t_stage == e.t_stage, caliper=pd.Series(True, index=e.index)),
        size=dict(none=(au.diameter_mm - e.diameter_mm).abs() <= SIZE_TOL_MM,
                  click=(v1.diameter_mm - e.diameter_mm).abs() <= SIZE_TOL_MM, caliper=pd.Series(True, index=e.index)),
        volume=dict(none=vol_ok(au.volume_ml), click=vol_ok(v1.volume_ml), caliper=vol_ok(au.volume_ml)))
    d = np.maximum(au.diameter_mm.to_numpy(float), 1e-3)
    dist = np.min(np.abs(np.log(d[:, None] / np.asarray(A.T_CUTS)[None, :])), axis=1)
    rows = []
    for q in QUESTIONS:
        for a in ACTIONS:
            acc[q][a] = acc[q][a].astype(bool)
        lab = np.where(acc[q]["none"], "none", np.where(acc[q]["click"], "click", np.where(acc[q]["caliper"], "caliper", "none")))
        rows.append(pd.DataFrame(dict(
            cache_id=e.index, question=q, ok_none=acc[q]["none"].to_numpy(), ok_click=acc[q]["click"].to_numpy(),
            ok_caliper=acc[q]["caliper"].to_numpy(), label=lab, diam_auto=au.diameter_mm.to_numpy(float),
            vol_auto=au.volume_ml.to_numpy(float), n_lesions=au.n_lesions.to_numpy(float), dist_cut=dist,
            mask_empty=(au.volume_ml.to_numpy(float) <= 0))))
    return pd.concat(rows, ignore_index=True)


def add_qc(o, qc_csv):
    r = pd.read_csv(Path(qc_csv).expanduser()).set_index("cache_id")
    risk = np.nan_to_num(r.risk_baseline.reindex(o.cache_id).to_numpy(float), nan=0.0, posinf=1e6, neginf=-1e6)
    o = o.copy()
    o["qc_risk"] = np.clip(risk, 0, 1)
    o["qc_rank"] = pd.Series(risk, index=o.index).rank(pct=True).to_numpy()
    o.loc[o.mask_empty, "qc_rank"] = 1.0
    return o


# ----------------------------------------------------------------------------------------------
# policies -> (priority, action) per row
# ----------------------------------------------------------------------------------------------
def qc_rule(o):
    near = (o.dist_cut < R.TAU) & ~o.mask_empty
    act = np.where(o.question.isin(["mask", "volume"]), "click", np.where(near, "caliper", "click"))
    return pd.DataFrame(dict(priority=o.qc_rank.to_numpy() + 2.0 * o.mask_empty.to_numpy(), action=act), index=o.index)


FEATS = ["qc_risk", "qc_rank", "diam_auto", "vol_auto", "n_lesions", "dist_cut", "mask_empty", "q_mask", "q_stage", "q_size",
         "q_volume"]


def _X(o):
    X = o[["qc_risk", "qc_rank", "diam_auto", "vol_auto", "n_lesions", "dist_cut"]].astype(float).copy()
    X["mask_empty"] = o.mask_empty.astype(float)
    for q in QUESTIONS:
        X[f"q_{q}"] = (o.question == q).astype(float)
    return X[FEATS].to_numpy()


def _gb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0)


def _probs(model, X):
    P = np.zeros((len(X), 3))
    for j, c in enumerate(model.classes_):
        P[:, ACTIONS.index(c)] = model.predict_proba(X)[:, j]
    return P


def router_B(o_train, folds, o_val=None):
    """Out-of-fold probabilities for train (S3k folds), all-train model for val."""
    Xtr, ytr = _X(o_train), o_train.label.to_numpy()
    f = o_train.cache_id.map(folds).to_numpy()
    Ptr = np.zeros((len(o_train), 3))
    for k in sorted(set(f)):
        m = _gb().fit(Xtr[f != k], ytr[f != k])
        Ptr[f == k] = _probs(m, Xtr[f == k])
    out = [_policy_from_probs(o_train, Ptr)]
    if o_val is not None:
        m = _gb().fit(Xtr, ytr)
        out.append(_policy_from_probs(o_val, _probs(m, _X(o_val))))
    return out


def value_per_second(p_click, p_caliper):
    """Under a time budget, help where the expected benefit per clinician second is largest:
    priority = max(P(click helps) / 5 s, P(caliper helps) / 30 s); action = the argmax."""
    vc, vk = np.asarray(p_click, float) / COST["click"], np.asarray(p_caliper, float) / COST["caliper"]
    return np.maximum(vc, vk), np.where(vc >= vk, "click", "caliper")


def _policy_from_probs(o, P):
    pri, act = value_per_second(P[:, 1], P[:, 2])
    return pd.DataFrame(dict(priority=pri, action=act, p_none=P[:, 0], p_click=P[:, 1], p_caliper=P[:, 2]),
                        index=o.index)


def agent_policy(o, decisions):
    """decisions: rows split, cache_id, question, p_final, p_click, p_caliper (S5g)."""
    d = decisions.set_index(["cache_id", "question"]).reindex(pd.MultiIndex.from_arrays([o.cache_id, o.question]))
    pc, pk = d.p_click.fillna(0).to_numpy(), d.p_caliper.fillna(0).to_numpy()
    pri, act = value_per_second(pc, pk)
    return pd.DataFrame(dict(priority=pri, action=act), index=o.index)


# ----------------------------------------------------------------------------------------------
# grading at equal clinician minutes
# ----------------------------------------------------------------------------------------------
def apply(o, pol, n):
    """Help the top-n rows (by priority) with the policy's action; returns per-row acceptability and seconds."""
    order = pol.priority.sort_values(ascending=False, kind="mergesort").index[:n]
    act = pd.Series("none", index=o.index); act[order] = pol.action[order]
    ok = np.select([act == "click", act == "caliper"], [o.ok_click, o.ok_caliper], o.ok_none).astype(float)
    sec = act.map(COST).to_numpy(float)
    return ok, sec


def at_minutes(o, pol, minutes, step=0.01):
    """Best (largest-budget) acceptability without exceeding `minutes` (per question block)."""
    best_ok, best = None, -1
    for b in np.arange(0, 1.0 + 1e-9, step):
        n = int(np.ceil(b * len(o)))
        ok, sec = apply(o, pol, n)
        if sec.sum() / 60 <= minutes + 1e-9:
            best_ok, best = ok, n
        else:
            break
    return best_ok, best


def grade(o, policies, B=RULE["bootstrap"]):
    """Per question: budget = minutes used by qc_rule at 10%; every policy graded at that budget."""
    rows, vecs = [], {p: [] for p in policies}
    for q in QUESTIONS:
        oq = o[o.question == q]
        n10 = int(np.ceil(0.10 * len(oq)))
        _, sec = apply(oq, policies["qc_rule"].loc[oq.index], n10)
        mins = sec.sum() / 60
        r = dict(question=q, minutes=round(mins, 2), auto=float(oq.ok_none.mean()))
        for p, pol in policies.items():
            ok, n = at_minutes(oq, pol.loc[oq.index], mins)
            r[p], r[f"{p}_n_helped"] = float(ok.mean()), n
            vecs[p].append(ok)
        rows.append(r)
    tab = pd.DataFrame(rows)
    mean_row = dict(question="MEAN", minutes=tab.minutes.sum(), auto=tab.auto.mean(),
                    **{p: tab[p].mean() for p in policies})
    tab = pd.concat([tab, pd.DataFrame([mean_row])], ignore_index=True)
    claims = {}
    if "lora" in policies:
        rng = np.random.default_rng(B["seed"])
        n_pat = len(vecs["lora"][0])
        idx = rng.integers(0, n_pat, (B["n"], n_pat))
        d = np.mean([vecs["lora"][i] - vecs["qc_rule"][i] for i in range(len(QUESTIONS))], axis=0)
        bs = d[idx].mean(1)
        claims["C10"] = dict(diff=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             holds=bool(np.percentile(bs, 2.5) > 0))
    return tab, claims


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["labels", "grade"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--decisions", nargs="*", default=[], help="S5g decision files name=path (zeroshot, informed, lora)")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "questions_rule.json").exists():
        (out / "questions_rule.json").write_text(json.dumps(RULE, indent=1))       # frozen before fitting / grading
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    O = {}
    for split, qc in (("train_oof", a.qc_train), ("val", a.qc_val)):
        o = add_qc(outcomes(m5a[m5a.split == split], mres[mres.split == split]), qc)
        o.insert(0, "split", split)
        O[split] = o
    if a.step == "labels":
        lab = pd.concat(O.values(), ignore_index=True)
        lab.to_csv(out / "labels.csv", index=False)
        print(pd.crosstab([lab.split, lab.question], lab.label).to_string())
        print("\nacceptable without help:\n" + lab.groupby(["split", "question"]).ok_none.mean().round(3).to_string())
        print(f"-> {out / 'labels.csv'}")
        return
    folds = dict(pd.read_csv(Path(a.folds).expanduser()).values)
    pol_tr, pol_va = router_B(O["train_oof"], folds, O["val"])
    pols = {"train_oof": dict(qc_rule=qc_rule(O["train_oof"]), router_B=pol_tr),
            "val": dict(qc_rule=qc_rule(O["val"]), router_B=pol_va)}
    for spec in a.decisions:
        name, path = spec.split("=", 1)
        dec = pd.read_csv(Path(path).expanduser())
        for split in pols:
            pols[split][name] = agent_policy(O[split], dec[dec.split == split])
    allc = {}
    for split in ("train_oof", "val"):
        tab, cl = grade(O[split], pols[split])
        tab.to_csv(out / f"grade_{split}.csv", index=False)
        allc[split] = cl
        pd.set_option("display.width", 220)
        print(f"\n{split}: acceptable answers at the clinician minutes qc_rule uses at a 10% budget")
        print(tab.round(3).to_string(index=False))
    (out / "claims.json").write_text(json.dumps(allc, indent=1, default=bool))
    print("\nclaims:", json.dumps(allc, indent=1, default=bool))


if __name__ == "__main__":
    main()
