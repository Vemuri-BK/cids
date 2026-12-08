"""S5i: how much room is there? Oracle upper bounds for the question-aware help policies. CPU only. Development data.

EXPLORATORY (added after C10 failed; descriptive, no claim). Same data, same grading as S5f: acceptable answers per
question at the clinician minutes qc_rule uses at a 10% QC budget. Three oracles that know the S5f label
(the cheapest acceptable action) separate the two decisions a help policy makes:
    oracle_who    knows WHICH patients a help would fix; the help type is qc_rule's
    oracle_which  qc_rule's patient order; knows the right help TYPE for each patient
    oracle        knows both (help-fixable patients first, click before caliper: most fixes per second)
If the oracles are far above every real policy (qc_rule, router_B, MedGemma), the limit is what can be seen before
help is given, not the decision-maker.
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
import s5f_questions as F  # noqa: E402

NOTE = dict(status="EXPLORATORY, added after C10; descriptive upper bounds, no claim",
            oracle_who="priority: label != none first (ties by QC rank); action: qc_rule's",
            oracle_which="priority: qc_rule's; action: the label when help fixes the answer, else qc_rule's",
            oracle="priority: label click (1/5 s) > caliper (1/30 s) > none; action: the label",
            grading="as S5f: acceptability at the minutes qc_rule uses at a 10% budget, per question")


def oracles(o):
    rule = F.qc_rule(o)
    lab = o.label.to_numpy()
    helps = lab != "none"
    tie = 1e-6 * o.qc_rank.to_numpy()
    who = pd.DataFrame(dict(priority=helps.astype(float) + tie, action=rule.action.to_numpy()), index=o.index)
    which = pd.DataFrame(dict(priority=rule.priority.to_numpy(),
                              action=np.where(helps, lab, rule.action.to_numpy())), index=o.index)
    per_s = np.where(lab == "click", 1 / F.COST["click"], np.where(lab == "caliper", 1 / F.COST["caliper"], 0.0))
    both = pd.DataFrame(dict(priority=per_s + tie, action=lab), index=o.index)
    return dict(oracle_who=who, oracle_which=which, oracle=both)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--decisions", nargs="*", default=[], help="S5g decision files name=path")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "oracle_note.json").write_text(json.dumps(NOTE, indent=1))
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    O = {s: F.add_qc(F.outcomes(m5a[m5a.split == s], mres[mres.split == s]), qc)
         for s, qc in (("train_oof", a.qc_train), ("val", a.qc_val)) if (m5a.split == s).any()}
    folds = dict(pd.read_csv(Path(a.folds).expanduser()).values)
    rb = F.router_B(O["train_oof"], folds, O.get("val"))
    pols = {"train_oof": dict(qc_rule=F.qc_rule(O["train_oof"]), router_B=rb[0])}
    if "val" in O:
        pols["val"] = dict(qc_rule=F.qc_rule(O["val"]), router_B=rb[1])
    for spec in a.decisions:
        name, path = spec.split("=", 1)
        dec = pd.read_csv(Path(path).expanduser())
        for s in pols:
            pols[s][name] = F.agent_policy(O[s], dec[dec.split == s])
    pd.set_option("display.width", 220)
    for s in pols:
        pols[s].update(oracles(O[s]))
        tab, _ = F.grade(O[s], pols[s])
        tab.to_csv(out / f"oracle_{s}.csv", index=False)
        show = ["question", "minutes", "auto"] + list(pols[s])
        print(f"\n{s}: acceptable answers at the minutes qc_rule uses at a 10% budget (EXPLORATORY)")
        print(tab[show].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
