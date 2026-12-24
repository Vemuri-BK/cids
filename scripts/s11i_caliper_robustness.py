"""S11I (EXPLORATORY): is a caliper still better than a click for the size question when the reader errs? Pandas only.

Same 10% queues as S11G / S11H (current, D, dual_max), all 1,080 SegResNet out-of-fold patients, paper measurement
definition (S11M: longest 3D diameter of the largest component, S5a). Official test never read.
For the 108 queue patients the clinician either
    click     the perfect one-click rescue (S11H deep: Cn within 5 mm, else saved nnInteractive); new mask, new size
    caliper   measures the expert tumour; only the size (and category) is replaced, the mask stays automatic
              type 2D: best axial slice in-plane diameter (S6b, as a radiologist measures)
              type 3D: the expert 3D diameter (an idealised 3D caliper)
              reader error N(bias, SD^2): SD 0 / 1 / 2 / 3 / 5 / 10 mm with bias 0; bias -3 / +3 mm with SD 3;
              200 repeats (rng seed 0) -> expected correctness per patient
Everyone else keeps the automatic answer. Reference: expert 3D diameter (R3D, paper); R2D (expert axial) descriptive.
Endpoints: size category correct (T1 <= 20 < T2 <= 50 < T3; empty T0), size within 5 mm; caliper - click paired
patient bootstrap (5000, seed 0) per queue / caliper type / error.
Pre-registered (decision_rule.json, before any S11I metric): K1 current queue, 2D caliper SD 3 bias 0, reference R3D:
category(caliper) - category(click) CI lower bound > 0. Everything else descriptive: break-even SD = largest SD at
which caliper - click CI lower bound > 0.
Inputs: S3v, S5a, S5m, S6b diameters.csv, S11E.2 queues, S11H clicks.csv.
Outputs (<out>): decision_rule.json, summary.csv, comparisons.csv, verdict.json
Usage (server, cids env, after s11h)
    python -u scripts/s11i_caliper_robustness.py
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
import s11h_click_robustness as H  # noqa: E402

QUEUES = ["current", "D", "dual_max"]
ERRORS = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (5.0, 0.0), (10.0, 0.0), (3.0, -3.0), (3.0, 3.0)]
TYPES = ["2D", "3D"]
REPEATS, SIZE_TOL = 200, 5.0
RULE = dict(K1="current queue, 2D caliper SD 3 bias 0, R3D: category(caliper) - category(click) CI lower > 0",
            errors=[dict(sd=s, bias=b) for s, b in ERRORS], types=TYPES, repeats=REPEATS, bootstrap=5000, seed=0,
            label="EXPLORATORY", note="pre-registered 24 Dec 2026 before any S11I metric")


def table(a):
    t, q = H.base_table(a)
    d = pd.read_csv(a.s6b)
    d = d[d.split == "train_oof"] if "split" in d else d
    d = d.drop_duplicates("cache_id").set_index("cache_id").reindex(t.index)
    if d.d_axial.isna().any():
        raise SystemExit(f"S6b diameters.csv misses {int(d.d_axial.isna().sum())} patients")
    t["X_ax"], t["X_3d"] = d.d_axial.astype(float), d.d3d.astype(float)
    ck = pd.read_csv(a.clicks)
    deep = H.deep_rescue(t, ck)
    t["click_diam"] = deep.diam
    return t, q


def expected_ok(pred, ref):
    """pred (R, N) or (N,), ref (N,) -> per-patient expected (category ok, size ok)."""
    pred = np.atleast_2d(pred)
    cat = (H.category(pred) == H.category(ref)[None]).mean(0)
    size = (np.abs(pred - ref[None]) <= SIZE_TOL).mean(0)
    return cat, size


def boot(x, y, B=5000, seed=0):
    d = np.asarray(x, float) - np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3v", default=str(O / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5a", default=str(O / "s5a_answers" / "measures.csv"))
    ap.add_argument("--s5m", default=str(O / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--s6b", default=str(O / "s6b_caliper_realism" / "diameters.csv"))
    ap.add_argument("--queues", default=str(O / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--clicks", default=str(O / "s11h_click_robustness" / "clicks.csv"))
    ap.add_argument("--out", default=str(O / "s11i_caliper_robustness"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    t, q = table(a)
    N = len(t)
    auto = t.A_diam.to_numpy(float)
    refs = {"R3D": t.X_diam.to_numpy(float), "R2D": t.X_ax.to_numpy(float)}
    noise = np.random.default_rng(RULE["seed"]).normal(0.0, 1.0, (REPEATS, N))

    rows, per = [], {}
    for rname, ref in refs.items():
        cat, size = expected_ok(auto, ref)
        per[(rname, "none", "-")] = (cat, size)
        rows.append(dict(reference=rname, queue="-", help="none", sd=np.nan, bias=np.nan, cat_ok=cat.mean(),
                         size_ok=size.mean()))
        for qu in QUEUES:
            sel = q[qu].to_numpy() == 1
            if t.click_diam[sel].isna().all() and sel.any():
                raise SystemExit(f"{qu}: no click results in clicks.csv")
            pred = np.where(sel, t.click_diam.to_numpy(float), auto)
            cat, size = expected_ok(pred, ref)
            per[(rname, qu, "click")] = (cat, size)
            rows.append(dict(reference=rname, queue=qu, help="click", sd=np.nan, bias=np.nan, cat_ok=cat.mean(),
                             size_ok=size.mean()))
            for ty in TYPES:
                true = (t.X_ax if ty == "2D" else t.X_3d).to_numpy(float)
                for sd, bias in ERRORS:
                    cal = np.maximum(true[None] + bias + sd * noise, 0.5)
                    pred = np.where(sel[None], cal, auto[None])
                    cat, size = expected_ok(pred, ref)
                    per[(rname, qu, f"caliper {ty} sd{sd:g} b{bias:+g}")] = (cat, size)
                    rows.append(dict(reference=rname, queue=qu, help=f"caliper {ty}", sd=sd, bias=bias,
                                     cat_ok=cat.mean(), size_ok=size.mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)

    comp = []
    for rname in refs:
        for qu in QUEUES:
            cc, cs = per[(rname, qu, "click")]
            for ty in TYPES:
                for sd, bias in ERRORS:
                    kc, ks = per[(rname, qu, f"caliper {ty} sd{sd:g} b{bias:+g}")]
                    c = boot(kc, cc); s = boot(ks, cs)
                    comp.append(dict(reference=rname, queue=qu, caliper=ty, sd=sd, bias=bias, cat_diff=c[0],
                                     cat_lo=c[1], cat_hi=c[2], size_diff=s[0], size_lo=s[1], size_hi=s[2]))
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "comparisons.csv", index=False)

    k1 = comp[(comp.reference == "R3D") & (comp.queue == "current") & (comp.caliper == "2D") & (comp.sd == 3)
              & (comp.bias == 0)].iloc[0]
    be = {}
    for (r, qu, ty), g in comp[comp.bias == 0].groupby(["reference", "queue", "caliper"]):
        ok = g[g.cat_lo > 0].sd
        be[f"{r}/{qu}/{ty}"] = float(ok.max()) if len(ok) else None
    ver = dict(label=RULE["label"], K1=dict(diff=k1.cat_diff, lo=k1.cat_lo, hi=k1.cat_hi),
               K1_holds=bool(k1.cat_lo > 0), break_even_sd=be)
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))

    pd.set_option("display.width", 200)
    print(f"S11I caliper robustness (exploratory) | {N} patients | queues of {int(q[QUEUES[0]].sum())}\n")
    for rname in refs:
        x = summ[summ.reference == rname].drop(columns="reference")
        print(f"[reference {rname}] category correct / size within 5 mm")
        print(x.round(4).to_string(index=False), "\n")
    cols = ["reference", "queue", "caliper", "sd", "bias", "cat_diff", "cat_lo", "cat_hi", "size_diff", "size_lo",
            "size_hi"]
    print("caliper - click, paired bootstrap 95% CI:")
    print(comp[cols].round(4).to_string(index=False))
    print("\nverdict:", json.dumps(ver, indent=1, default=float))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
