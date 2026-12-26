"""S15E (PRE-REGISTERED, simulation on development data): the 'blob prompt' - ask the clinician to CHOOSE, not to click.

For each patient in the self-check's 10% review queue (Model D, 108 of 1,080 SegResNet out-of-fold patients), the system
shows up to three options drawn from its own candidates:
    A  the jury's mask (kept blobs)           B  the best-scoring rejected blob      C  the second-best rejected blob
The clinician picks the option that shows the tumour, or answers 'none of these', and only then is asked for a click
(the final 5 mm click rule: SegResNet blob within 5 mm, else nnInteractive; outcomes from S13A/B with the 6 filled in
S13E). Compared with clicking every queued patient (S13B: D queue -> 21 complete failures, mean Dice 0.7774).
Simulated reader (no expert mask is used by the system; the reader stands for the clinician who can see the tumour):
    PRIMARY  picks the option with the highest Dice against the expert mask if that Dice >= 0.5 ('looks like the tumour'),
             otherwise says 'none' -> click.
    Secondary (descriptive): the same reader making a wrong choice with probability 10% / 20% (a random other answer,
             including 'none'), 200 repeats; two options only (A, B); acceptance cut 0.3 / 0.7; the current and dual-risk
             queues; budgets 5% / 20%.
Pre-registered rule (decision_rule.json, written before any S15E metric), D queue, 10%, primary reader:
    B1 not worse than clicking: complete failures (Dice < 0.1, all 1,080) <= click + 2 AND mean Dice >= click - 0.010
    B2 saves clicks:            >= 50% of the queued patients are resolved by a choice (no click needed)
    PASS if B1 and B2.
Data: SegResNet out-of-fold candidates (S3k table: per-candidate intersection / size / expert volume), out-of-fold jury
scores (S3n jury_scores.csv), queues (S11E.2), click outcomes (S13E filled S13A/B). CPU only; test never read.
Outputs (<out>): decision_rule.json, per_patient.csv, summary.csv, verdict.json
Usage (server, cids env):  python -u scripts/s15e_blob_prompt.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RULE = dict(primary=dict(queue="D", budget=0.10, reader="best option if Dice >= 0.5 else click", options="A,B,C"),
            B1="Dice<0.1 (all 1,080) <= click + 2 AND mean Dice >= click - 0.010",
            B2=">= 50% of queued patients resolved by a choice", passes="B1 and B2",
            label="PRE-REGISTERED (simulation)", note="written 26 Dec 2026 before any S15E metric")
NONE = "none"


# ------------------------------------------------------------------------------------------ pure functions
def subset_dice(I, V, G):
    s = float(np.sum(V)) + float(G)
    return 0.0 if s == 0 else 2.0 * float(np.sum(I)) / s


def options(c, G, n_opt=3):
    """c: one patient's candidates (inter_vox, size_vox, score, kept). Returns {name: Dice} for A, B, C."""
    out = {}
    kept, rej = c[c.kept], c[~c.kept].sort_values(["score", "k"], ascending=[False, True])
    out["A"] = subset_dice(kept.inter_vox, kept.size_vox, G) if len(kept) else 0.0
    for name, (_, r) in zip(["B", "C"][: n_opt - 1], rej.iterrows()):
        out[name] = subset_dice([r.inter_vox], [r.size_vox], G)
    return out


def choose(opts, cut, err=0.0, rng=None):
    """Reader: best option if its Dice >= cut, else 'none'; with probability err a random OTHER answer."""
    best = max(opts, key=lambda k: (opts[k], -ord(k[0])))
    right = best if opts[best] >= cut else NONE
    if err and rng is not None and rng.uniform() < err:
        others = [k for k in list(opts) + [NONE] if k != right]
        return others[rng.integers(len(others))]
    return right


def final_dice(pp, sel, picks, opt_tab):
    """pp: before / after (click) per patient; sel: queue mask; picks: answer per patient (None outside the queue)."""
    d = pp.before.to_numpy(float).copy()
    clicked = np.zeros(len(pp), bool)
    for i, (s, p) in enumerate(zip(sel, picks)):
        if not s:
            continue
        if p == NONE:
            d[i] = pp.after.iloc[i] if np.isfinite(pp.after.iloc[i]) else pp.before.iloc[i]
            clicked[i] = True
        else:
            d[i] = opt_tab[i][p]
    return d, clicked


def summarise(name, pp, sel, d, clicked):
    n = int(sel.sum())
    return dict(arm=name, queued=n, mean_dice=float(d.mean()), fail01=int((d < 0.1).sum()), fail05=int((d < 0.5).sum()),
                clicks=int(clicked.sum()), resolved_by_choice=float((n - clicked.sum()) / n) if n else float("nan"),
                harmed=int((sel & (d < pp.before.to_numpy() - 0.05)).sum()))


def verdict(blob, click):
    b1 = blob["fail01"] <= click["fail01"] + 2 and blob["mean_dice"] >= click["mean_dice"] - 0.010
    b2 = blob["resolved_by_choice"] >= 0.50
    return dict(rule=RULE, B1_holds=bool(b1), B2_holds=bool(b2), PASS=bool(b1 and b2),
                blob=blob, click=click)


def top_queue(risk, cid, frac):
    n = int(round(frac * len(risk)))
    order = np.lexsort((np.asarray(cid), -np.asarray(risk, float)))
    m = np.zeros(len(risk), bool); m[order[:n]] = True
    return m


# ------------------------------------------------------------------------------------------ main
def build(a):
    tab = pd.read_csv(a.table)
    js = pd.read_csv(a.scores)
    js = js[js.split == "train_oof"][["cache_id", "k", "score", "kept"]]
    G = tab.groupby("cache_id").gt_vox.first()
    cand = tab[tab.k >= 0][["cache_id", "k", "inter_vox", "size_vox"]].merge(js, on=["cache_id", "k"], how="left",
                                                                              validate="one_to_one")
    cand["kept"] = cand.kept.fillna(False).astype(bool)
    cand["score"] = cand.score.fillna(-1.0)
    pp = pd.read_csv(a.click, index_col=0)
    by = dict(tuple(cand.groupby("cache_id")))
    opt3 = [options(by[c], G[c], 3) if c in by else {"A": 0.0} for c in pp.index]
    opt2 = [options(by[c], G[c], 2) if c in by else {"A": 0.0} for c in pp.index]
    worst = max(abs(o["A"] - b) for o, b in zip(opt3, pp.before))
    if worst > 1e-6:
        raise SystemExit(f"PARITY FAILED: option A Dice differs from the jury Dice (max {worst:.2e})")
    return pp, opt3, opt2


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--table", default=str(O / "s3k_radiomics" / "train_oof_table.csv"))
    ap.add_argument("--scores", default=str(O / "s3n_qc" / "jury_scores.csv"))
    ap.add_argument("--click", default=str(O / "s13e_missing_nni" / "s13ab_filled" / "per_patient.csv"))
    ap.add_argument("--queues", default=str(O / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--risks", default=str(O / "s11e2_dual_qc" / "risks.csv"))
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--out", default=str(O / "s15e_blob_prompt"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "decision_rule.json").exists():
        (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any metric
    pp, opt3, opt2 = build(a)
    q = pd.read_csv(a.queues, index_col=0).reindex(pp.index)
    rk = pd.read_csv(a.risks, index_col=0).reindex(pp.index)
    print(f"S15E blob prompt | {len(pp)} patients | parity OK (option A = jury mask Dice)\n")

    rows, per = [], None
    nob = np.zeros(len(pp), bool)
    rows.append(summarise("no help", pp, nob, pp.before.to_numpy(float), nob))
    for qn in ("D", "current", "dual_max"):
        sel = q[qn].to_numpy() == 1
        d, ck = final_dice(pp, sel, [NONE if s else None for s in sel], opt3)
        click = summarise(f"{qn}: click everyone", pp, sel, d, ck); rows.append(click)
        for cut in (0.5, 0.3, 0.7):
            for nm, ot in (("A,B,C", opt3), ("A,B", opt2)):
                picks = [choose(o, cut) if s else None for o, s in zip(ot, sel)]
                d, ck = final_dice(pp, sel, picks, ot)
                r = summarise(f"{qn}: blob {nm} cut {cut}", pp, sel, d, ck); rows.append(r)
                if qn == "D" and cut == 0.5 and nm == "A,B,C":
                    primary, primary_click = r, click
                    per = pd.DataFrame(dict(queued=sel, before=pp.before, click_after=pp.after, final=d, clicked=ck,
                                            pick=picks, **{f"opt_{k}": [o.get(k, np.nan) for o in ot] for k in "ABC"}),
                                       index=pp.index)
        for err in (0.1, 0.2):
            res = []
            for r_ in range(a.repeats):
                rng = np.random.default_rng(1000 * r_ + int(err * 100))
                picks = [choose(o, 0.5, err, rng) if s else None for o, s in zip(opt3, sel)]
                d, ck = final_dice(pp, sel, picks, opt3)
                res.append(summarise("", pp, sel, d, ck))
            m = pd.DataFrame(res).drop(columns="arm").mean().to_dict()
            rows.append(dict(arm=f"{qn}: blob A,B,C cut 0.5, reader error {int(err * 100)}%", **m))
    for frac in (0.05, 0.20):
        sel = top_queue(rk["D"].to_numpy(float), pp.index.to_numpy(), frac)
        d, ck = final_dice(pp, sel, [NONE if s else None for s in sel], opt3)
        rows.append(summarise(f"D {int(frac * 100)}%: click everyone", pp, sel, d, ck))
        picks = [choose(o, 0.5) if s else None for o, s in zip(opt3, sel)]
        d, ck = final_dice(pp, sel, picks, opt3)
        rows.append(summarise(f"D {int(frac * 100)}%: blob A,B,C cut 0.5", pp, sel, d, ck))
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    per.to_csv(out / "per_patient.csv")
    v = verdict(primary, primary_click)
    (out / "verdict.json").write_text(json.dumps(v, indent=1))
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))
    qd = per[per.queued]
    print("\nD queue, primary reader - answers:", qd.pick.value_counts().to_dict())
    print(json.dumps({k: v[k] for k in ("B1_holds", "B2_holds", "PASS")}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
