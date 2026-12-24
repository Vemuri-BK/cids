"""S14a (D1): per-answer 'needs review' flags from the QC and from segmenter disagreement. Pandas / CPU only.

1,080 SegResNet out-of-fold training patients; official test never read. Our answers come from the SegResNet + jury
mask (S5a 'auto'); the second opinion is nnU-Net out-of-fold + the SAME transferred jury (S12e nnunet_measures.csv).
Paper definitions (S11M): largest-component 3D diameter, whole-mask volume, components >= 0.1 ml.
Answers (fields) and when an answer is wrong (vs the expert mask):
    size      |d - d_expert| > 5 mm          category  T1 <= 20 < T2 <= 50 < T3 (empty -> T0) differs
    volume    |V - V_expert| / V_expert > 20% lesions   number of components differs
Flag scores per field (higher = review first; empty automatic masks always first):
    qc            the patient's QC risk (rejection-aware QC = D; the current QC reported too), same for every field
    disagree      field-specific SegResNet-vs-nnU-Net disagreement: size |d_S - d_N|; category: categories differ,
                  then |d_S - d_N|; volume |log(V_S / V_N)|; lesions |n_S - n_N|
    combined      max of the two percentile ranks (either source worried)
Evaluation per field at flag rates 5 / 10 / 15 / 20 / 30%: recall of wrong answers, precision, accuracy of the
unflagged answers; paired patient bootstrap (5000, seed 0) of combined - qc recall at 10%.
Pre-registered (decision_rule.json before any metric): D1 holds if, at 10% flagged, combined recall >= qc (D)
recall + 5 percentage points with CI lower bound > 0 for the CATEGORY field (primary); other fields descriptive.
Outputs (<out>): decision_rule.json, field_flags.csv, comparisons.csv, verdict.json
Usage (server, cids env, after s12e)
    python -u scripts/s14a_field_flags.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RATES = [0.05, 0.10, 0.15, 0.20, 0.30]
FIELDS = ["size", "category", "volume", "lesions"]
B, SEED = 5000, 0
RULE = dict(D1="10% flagged, category field: recall(combined) >= recall(qc D) + 0.05 with paired bootstrap CI lower > 0",
            second_opinion="nnU-Net out-of-fold + same transferred jury (S12e)", qc="rejection-aware QC (D)",
            label="EXPLORATORY", note="pre-registered 24 Dec 2026 before any S14a metric")


def category(d):
    d = np.asarray(d, float)
    return np.where(np.isnan(d) | (d <= 0), "T0", np.where(d <= 20, "T1", np.where(d <= 50, "T2", "T3")))


def pct(x):
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    out = np.full(len(x), 2.0)
    out[fin] = pd.Series(x[fin]).rank(pct=True, method="average").to_numpy()
    return out


def top(score, cid, frac):
    n = int(round(frac * len(score)))
    order = np.lexsort((np.asarray(cid), -np.asarray(score, float)))
    sel = np.zeros(len(score), bool); sel[order[:n]] = True
    return sel


def table(a):
    m = pd.read_csv(a.s5a)
    m = m[m.split == "train_oof"]
    e = m[m["mask"] == "expert"].drop_duplicates("cache_id").set_index("cache_id")
    s = m[m["mask"] == "auto"].drop_duplicates("cache_id").set_index("cache_id").reindex(e.index)
    nm = pd.read_csv(a.s12e)
    n = nm[nm.arm == "transfer"].drop_duplicates("cache_id").set_index("cache_id").reindex(e.index)
    rk = pd.read_csv(a.risks, index_col=0).reindex(e.index)
    if n.diameter_mm.isna().any() or rk.D.isna().any():
        raise SystemExit("S12e or S11E.2 risks do not cover every patient")
    t = pd.DataFrame(index=e.index)
    emp = lambda x: (x.volume_ml <= 0) | (x.n_lesions == 0)
    t["S_empty"] = emp(s).to_numpy()
    for tag, x in (("S", s), ("N", n), ("E", e)):
        t[f"{tag}_d"] = x.diameter_mm.astype(float).where(~emp(x))
        t[f"{tag}_v"] = x.volume_ml.astype(float)
        t[f"{tag}_n"] = x.n_lesions.astype(int)
    t["qc_D"], t["qc_current"] = rk.D.astype(float), rk.current.astype(float)
    return t


def wrong(t):
    return {"size": ~(np.abs(t.S_d - t.E_d) <= 5).to_numpy(),
            "category": category(t.S_d) != category(t.E_d),
            "volume": (np.abs(t.S_v - t.E_v) / np.maximum(t.E_v, 1e-6) > 0.20).to_numpy(),
            "lesions": (t.S_n != t.E_n).to_numpy()}


def disagree(t):
    dd = np.abs(t.S_d - t.N_d).to_numpy(float)
    dd = np.where(np.isnan(dd), 999.0, dd)                       # one side empty: maximal disagreement
    cat = (category(t.S_d) != category(t.N_d)).astype(float)
    lv = np.abs(np.log((t.S_v + 1e-3) / (t.N_v + 1e-3))).to_numpy(float)
    ln = np.abs(t.S_n - t.N_n).to_numpy(float)
    out = {"size": dd, "category": cat * 1000 + dd, "volume": lv, "lesions": ln + 1e-3 * dd}
    emp = t.S_empty.to_numpy()
    return {k: np.where(emp, np.inf, v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s5a", default=str(O / "s5a_answers" / "measures.csv"))
    ap.add_argument("--s12e", default=str(O / "s12e_gate_nnunet" / "nnunet_measures.csv"))
    ap.add_argument("--risks", default=str(O / "s11e2_dual_qc" / "risks.csv"))
    ap.add_argument("--out", default=str(O / "s14a_field_flags"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    t = table(a)
    cid = t.index.to_numpy()
    W, Dg = wrong(t), disagree(t)
    rows, sel10 = [], {}
    for f in FIELDS:
        scores = {"qc (current)": t.qc_current.to_numpy(float), "qc (D)": t.qc_D.to_numpy(float),
                  "disagree": Dg[f], "combined (D + disagree)": np.maximum(pct(t.qc_D), pct(Dg[f]))}
        for name, sc in scores.items():
            for r in RATES:
                sel = top(sc, cid, r)
                w = W[f]
                if r == 0.10:
                    sel10[(f, name)] = sel
                rows.append(dict(field=f, flag=name, rate=r, wrong_total=int(w.sum()), flagged=int(sel.sum()),
                                 recall=float((sel & w).sum() / max(w.sum(), 1)),
                                 precision=float((sel & w).sum() / max(sel.sum(), 1)),
                                 unflagged_accuracy=float((~w[~sel]).mean()), all_accuracy=float((~w).mean())))
    ff = pd.DataFrame(rows)
    ff.to_csv(out / "field_flags.csv", index=False)
    comp = []
    for f in FIELDS:
        w = W[f].astype(int)
        a_, b_ = sel10[(f, "combined (D + disagree)")], sel10[(f, "qc (D)")]
        d = (a_.astype(int) - b_.astype(int)) * w
        idx = np.random.default_rng(SEED).integers(0, len(d), (B, len(d)))
        tot = np.maximum(w[idx].sum(1), 1)
        bs = d[idx].sum(1) / tot
        pt = d.sum() / max(w.sum(), 1)
        comp.append(dict(field=f, comparison="combined - qc (D), recall at 10%", diff=float(pt),
                         lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "comparisons.csv", index=False)
    c = comp[comp.field == "category"].iloc[0]
    ok = bool(c["diff"] >= 0.05 and c.lo > 0)
    ver = dict(label=RULE["label"], D1=ok, verdict="PASS" if ok else "FAIL", category=c.to_dict())
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))
    pd.set_option("display.width", 200)
    print(f"S14a per-answer review flags (D1, exploratory) | {len(t)} patients\n")
    print(ff[ff.rate == 0.10].round(4).to_string(index=False))
    print("\nrecall by flag rate:")
    print(ff.pivot_table(index=["field", "flag"], columns="rate", values="recall").round(3).to_string())
    print("\ncombined - qc (D), recall at 10%, paired bootstrap 95% CI:")
    print(comp.round(4).to_string(index=False))
    print("\nverdict:", json.dumps(ver, indent=1, default=float))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
