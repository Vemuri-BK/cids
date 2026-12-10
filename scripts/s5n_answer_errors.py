"""S5n: where do the answer errors come from? CPU, seconds. Reads S5k measures.csv. Development data only.

A  per-question comparison: each answer (mask, stage, size, volume, lesions, side) separately, B0_rad vs B0,
   largest, rel20, keep_all and perfect; paired patient bootstrap (5000, seed 0) 95% CI.
B  edge-error direction for B0_rad (and the perfect selection): signed diameter error (mask - expert, mm) and
   volume ratio (mask / expert), on masks that found the tumour (Dice >= 0.5; wrong-blob failures excluded, also
   reported on all). Under- vs over-estimation share, median with bootstrap CI, sign test, by expert T-stage;
   T-stage confusion (under-staged / over-staged).
   EXPLORATORY bias correction: the median diameter offset and median volume ratio are learned on train OOF
   (Dice >= 0.5) and applied to every val B0_rad answer; T-stage is re-derived from the corrected diameter.
   Size / volume / stage acceptability before vs after, val only. Not part of the frozen pipeline.

Usage (server)
    python -u scripts/s5n_answer_errors.py --s5k ~/CIDS/outputs/s5k_selection_answers --out ~/CIDS/outputs/s5n_answer_errors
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
from s5j_baseline_answers import acceptable, paired  # noqa: E402

QUESTIONS = ["mask", "stage", "size", "volume", "lesions", "side"]
VERSUS = ["B0", "largest", "rel20", "keep_all", "perfect"]
STAGES = ["T0", "T1", "T2", "T3"]


def tables(df, split, arm):
    d = df[df.split == split]
    e = d[d.arm == "expert"].set_index("cache_id")
    return d[d.arm == arm].set_index("cache_id").reindex(e.index), e


# ---------------------------------------------------------------------------------------------- A
def per_question(df):
    rows = []
    for split in ("train_oof", "val"):
        ref, e = tables(df, split, "B0_rad")
        ok_ref = acceptable(ref, e)
        for v in VERSUS:
            m, _ = tables(df, split, v)
            ok = acceptable(m, e)
            for q in QUESTIONS:
                d, ci = paired(ok_ref[q], ok[q])
                rows.append(dict(split=split, versus=v, question=q, B0_rad=ok_ref[q].mean(), other=ok[q].mean(),
                                 diff=d, ci_lo=ci[0], ci_hi=ci[1], significant=bool(ci[0] > 0 or ci[1] < 0)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- B
def boot_median(x, B=5000, seed=0):
    x = np.asarray(x, float)
    if not len(x):
        return [np.nan, np.nan]
    bs = np.median(x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))], axis=1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def sign_p(x):
    from scipy.stats import binomtest
    x = np.asarray(x, float); x = x[x != 0]
    return float(binomtest(int((x > 0).sum()), len(x), 0.5).pvalue) if len(x) else np.nan


def direction(df):
    rows, conf = [], []
    for split in ("train_oof", "val"):
        for arm in ("B0_rad", "perfect"):
            m, e = tables(df, split, arm)
            for subset, sel in (("found (Dice>=0.5)", m.dice >= 0.5), ("all", m.dice.notna())):
                ee, mm = e[sel], m[sel]
                dd = (mm.diameter_mm - ee.diameter_mm).to_numpy()
                vr = (mm.volume_ml / np.maximum(ee.volume_ml, 1e-6)).to_numpy()
                for grp, g in [("all stages", np.ones(len(ee), bool))] + [(s, (ee.t_stage == s).to_numpy()) for s in STAGES[1:]]:
                    if g.sum() < 3:
                        continue
                    rows.append(dict(split=split, arm=arm, patients=subset, expert_stage=grp, n=int(g.sum()),
                                     diam_err_median_mm=float(np.median(dd[g])), diam_err_ci=boot_median(dd[g]),
                                     diam_under_share=float((dd[g] < 0).mean()), diam_over_share=float((dd[g] > 0).mean()),
                                     diam_sign_p=sign_p(dd[g]),
                                     vol_ratio_median=float(np.median(vr[g])), vol_ratio_ci=boot_median(vr[g]),
                                     vol_under_share=float((vr[g] < 1).mean()), vol_sign_p=sign_p(vr[g] - 1)))
            if arm == "B0_rad":
                c = pd.crosstab(e.t_stage, m.t_stage).reindex(index=STAGES, columns=STAGES, fill_value=0)
                rank = {s: i for i, s in enumerate(STAGES)}
                d = m.t_stage.map(rank) - e.t_stage.map(rank)
                conf.append(dict(split=split, under_staged=int((d < 0).sum()), over_staged=int((d > 0).sum()),
                                 correct=int((d == 0).sum()), table=c.to_dict()))
    return pd.DataFrame(rows), conf


def correction(df):
    """EXPLORATORY: learn median diameter offset / volume ratio on train OOF found masks, apply to val B0_rad."""
    m, e = tables(df, "train_oof", "B0_rad")
    f = m.dice >= 0.5
    off = float(np.median(m.diameter_mm[f] - e.diameter_mm[f]))
    ratio = float(np.median(m.volume_ml[f] / np.maximum(e.volume_ml[f], 1e-6)))
    mv, ev = tables(df, "val", "B0_rad")
    corr = mv.copy()
    nz = corr.diameter_mm > 0
    corr.loc[nz, "diameter_mm"] = np.maximum(corr.diameter_mm[nz] - off, 0.0)
    corr.loc[nz, "volume_ml"] = corr.volume_ml[nz] / ratio
    corr["t_stage"] = [A.t_stage(d, empty=not z) for d, z in zip(corr.diameter_mm, nz)]
    before, after = acceptable(mv, ev), acceptable(corr, ev)
    rows = []
    for q in ("stage", "size", "volume"):
        d, ci = paired(after[q], before[q])
        rows.append(dict(question=q, before=before[q].mean(), after=after[q].mean(), diff=d, ci_lo=ci[0], ci_hi=ci[1]))
    return dict(learned_on="train_oof B0_rad, Dice>=0.5", diameter_offset_mm=off, volume_ratio=ratio), pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5k", default=str(ROOT / "outputs" / "s5k_selection_answers"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s5n_answer_errors"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.s5k).expanduser() / "measures.csv")
    if (df.split == "test").any():
        raise SystemExit("test rows found: refused")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

    pq = per_question(df); pq.to_csv(out / "A_per_question.csv", index=False)
    print("A. B0_rad minus each rule, share of acceptable answers per question (* = 95% CI excludes 0)")
    for split in ("train_oof", "val"):
        t = pq[pq.split == split].copy()
        t["cell"] = [f"{d:+.3f}{'*' if s else ' '} [{lo:+.3f},{hi:+.3f}]" for d, s, lo, hi in
                     zip(t["diff"], t.significant, t.ci_lo, t.ci_hi)]
        print(f"\n{split}  (B0_rad: " + ", ".join(f"{q} {v:.3f}" for q, v in
              t[t.versus == 'B0'].set_index('question').B0_rad.items()) + ")")
        print(t.pivot(index="versus", columns="question", values="cell").reindex(VERSUS)[QUESTIONS].to_string())

    dr, conf = direction(df); dr.to_csv(out / "B_direction.csv", index=False)
    (out / "B_stage_confusion.json").write_text(json.dumps(conf, indent=1))
    print("\nB. edge-error direction (signed diameter error = mask - expert; volume ratio = mask / expert)")
    cols = ["split", "arm", "patients", "expert_stage", "n", "diam_err_median_mm", "diam_err_ci", "diam_under_share",
            "diam_over_share", "diam_sign_p", "vol_ratio_median", "vol_ratio_ci", "vol_under_share", "vol_sign_p"]
    show = dr[cols].copy()
    for c in ("diam_err_ci", "vol_ratio_ci"):
        show[c] = show[c].map(lambda v: f"[{v[0]:.2f},{v[1]:.2f}]")
    print(show.round(3).to_string(index=False))
    print("\nT-stage errors of B0_rad:")
    for c in conf:
        print(f"  {c['split']}: correct {c['correct']} | under-staged {c['under_staged']} | over-staged {c['over_staged']}")
        print(pd.DataFrame(c["table"]).reindex(index=STAGES, columns=STAGES).rename_axis("expert \\ mask").to_string())

    info, cr = correction(df)
    cr.to_csv(out / "B_bias_correction_val.csv", index=False)
    (out / "B_bias_correction.json").write_text(json.dumps(info, indent=1))
    print(f"\nEXPLORATORY bias correction (learned on train OOF: diameter offset {info['diameter_offset_mm']:+.2f} mm, "
          f"volume ratio {info['volume_ratio']:.3f}; applied to val):")
    print(cr.round(3).to_string(index=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
