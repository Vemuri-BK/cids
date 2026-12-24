"""S12e (A7, gate for part D): does a second segmenter's answer flag or fix our wrong answers? CPU only.

Ours: SegResNet + jury (S5a 'auto'). Alternative: nnU-Net out-of-fold blobs + the SAME transferred jury (S6k
'transfer'; 250-epoch nnU-Net models that never saw the patient). 1,080 training patients; official test never read.
Measurements with the paper definition (S5a answers(): largest-component 3D Feret diameter, volume, lesions).
    --step measure   needs the cache + S6k case maps (CPU, ~10-20 min, resumable): nnunet_measures.csv
                     parity: the nnU-Net transfer Dice must reproduce S6k per_patient.csv
    --step analyse   pandas: gate.csv, verdict.json
Per patient: size category correct for ours (S) and the alternative (N); disagreement flag = categories differ.
    headroom  oracle 'pick the better of S and N' category accuracy; N right where S is wrong
    flag      flag rate, recall of S's category errors, precision; vs the current QC (S3n risk) flagging the SAME
              number of patients
Pre-registered gate (decision_rule.json before any measurement): GO for part D only if BOTH
    G1  oracle pick-better category accuracy >= S + 3 percentage points
    G2  recall of S's category errors by the disagreement flag >= 1.2 x the current QC's recall at the same count
Usage (server, cids env)
    OMP_NUM_THREADS=1 python -u scripts/s12e_gate_nnunet.py --step measure --cache_root ~/data --workers 8
    python -u scripts/s12e_gate_nnunet.py --step analyse
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ARMS = ["transfer", "largest"]
RULE = dict(G1="oracle pick-better (S or N) size-category accuracy >= S + 0.03",
            G2="disagreement flag recall of S category errors >= 1.2 x current-QC recall at the same flag count",
            alternative="nnU-Net out-of-fold blobs + transferred jury (S6k transfer)", data="train OOF 1,080",
            label="GATE for part D", note="pre-registered 24 Dec 2026 before any S12e measurement")


def category(d):
    d = np.asarray(d, float)
    return np.where(np.isnan(d) | (d <= 0), "T0", np.where(d <= 20, "T1", np.where(d <= 50, "T2", "T3")))


def case_file(cdir, cid):
    f = cdir / f"{cid}.npz"
    if f.exists():
        return f
    hits = list(cdir.rglob(f"{cid}.npz"))
    if not hits:
        raise SystemExit(f"no S6k case map for {cid} under {cdir}")
    return hits[0]


def step_measure(a, out):
    import s5p_loho_pipeline as P
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    s6k = Path(a.s6k).expanduser()
    pp = pd.read_csv(s6k / "per_patient.csv")
    if "split" in pp:
        pp = pp[pp.split.isin(["train", "train_oof"])]
    pp = pp.drop_duplicates("cache_id").set_index("cache_id")
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    paths = dict(require_cases(pd.read_csv(a.splits), Path(root), "train"))
    cdir = s6k / "cases"
    part = out / "nnunet_measures.partial.csv"
    rows = pd.read_csv(part).to_dict("records") if part.exists() else []
    done = {r["cache_id"] for r in rows}
    jobs = [(c, "nnunet_oof", str(paths[c]), str(case_file(cdir, c)),
             {n: P._ids(pp.loc[c, f"{n}_subset"]) for n in ARMS}, lr) for c in sorted(pp.index) if c not in done]
    print(f"S12e measure | {len(pp)} patients ({len(done)} done) | lr_axis {lr}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(P._answers, jobs, chunksize=2)):
            rows += r
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                pd.DataFrame(rows).to_csv(part, index=False)
                print(f"  {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    t = df[df.arm == "transfer"].drop_duplicates("cache_id").set_index("cache_id").dice
    bad = int((np.abs(t - pp.transfer_dice.reindex(t.index)) > 1e-6).sum())
    print(f"parity nnU-Net transfer Dice vs S6k: {bad} patients differ")
    if bad:
        raise SystemExit("parity failed")
    df.to_csv(out / "nnunet_measures.csv", index=False)
    if part.exists():
        part.unlink()
    print(f"-> {out / 'nnunet_measures.csv'}")


def review_count(risk, cid, n):
    order = np.lexsort((np.asarray(cid), -np.asarray(risk, float)))
    sel = np.zeros(len(risk), bool)
    sel[order[:n]] = True
    return sel


def step_analyse(a, out):
    nm = pd.read_csv(out / "nnunet_measures.csv")
    m = pd.read_csv(a.s5a_measures)
    m = m[m.split == "train_oof"]
    e = m[m["mask"] == "expert"].drop_duplicates("cache_id").set_index("cache_id")
    s = m[m["mask"] == "auto"].drop_duplicates("cache_id").set_index("cache_id").reindex(e.index)
    n = nm[nm.arm == "transfer"].drop_duplicates("cache_id").set_index("cache_id").reindex(e.index)
    if n.diameter_mm.isna().any():
        raise SystemExit("nnU-Net measures do not cover every patient")
    empty = lambda x: (x.volume_ml <= 0) | (x.n_lesions == 0)
    dS = s.diameter_mm.where(~empty(s)).to_numpy(float)
    dN = n.diameter_mm.where(~empty(n)).to_numpy(float)
    dE = e.diameter_mm.to_numpy(float)
    cS, cN, cE = category(dS), category(dN), category(dE)
    okS, okN = cS == cE, cN == cE
    sizeS, sizeN = np.abs(dS - dE) <= 5, np.abs(dN - dE) <= 5
    disagree = cS != cN
    k = int(disagree.sum())
    rv = pd.read_csv(a.s3n).drop_duplicates("cache_id").set_index("cache_id").reindex(e.index)
    qc = review_count(rv.risk_baseline.to_numpy(float), e.index.to_numpy(), k)
    errS = ~okS
    rec_flag = float((disagree & errS).sum() / max(errS.sum(), 1))
    rec_qc = float((qc & errS).sum() / max(errS.sum(), 1))
    res = dict(n=len(e), dice_S=float(s.dice.mean()), dice_N=float(n.dice.mean()),
               category_S=float(okS.mean()), category_N=float(okN.mean()),
               category_oracle_pick_better=float((okS | okN).mean()),
               size5_S=float(sizeS.mean()), size5_N=float(sizeN.mean()), size5_oracle=float((sizeS | sizeN).mean()),
               N_right_where_S_wrong=int((okN & ~okS).sum()), S_right_where_N_wrong=int((okS & ~okN).sum()),
               both_wrong=int((~okS & ~okN).sum()), S_errors=int(errS.sum()),
               flag_count=k, flag_rate=float(disagree.mean()), flag_recall_S_errors=rec_flag,
               flag_precision=float((disagree & errS).sum() / max(k, 1)),
               qc_recall_same_count=rec_qc, qc_precision_same_count=float((qc & errS).sum() / max(k, 1)),
               flag_or_qc_recall=float(((disagree | qc) & errS).sum() / max(errS.sum(), 1)))
    g1 = res["category_oracle_pick_better"] >= res["category_S"] + 0.03
    g2 = rec_flag >= 1.2 * rec_qc
    ver = dict(label=RULE["label"], G1=bool(g1), G2=bool(g2), decision="GO for part D" if g1 and g2 else "NO-GO for part D",
               **res)
    (out / "verdict.json").write_text(json.dumps(ver, indent=1, default=float))
    pd.DataFrame([res]).to_csv(out / "gate.csv", index=False)
    print("S12e gate (A7) | SegResNet jury (S) vs nnU-Net out-of-fold + same jury (N) | 1,080 patients\n")
    for kk, v in res.items():
        print(f"  {kk:28s} {v:.4f}" if isinstance(v, float) else f"  {kk:28s} {v}")
    print(f"\nG1 (oracle >= S + 3 pp): {g1} | G2 (flag recall >= 1.2 x QC): {g2} -> {ver['decision']}")
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--step", choices=["measure", "analyse"], required=True)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s6k", default=str(O / "s6k_nnunet_oof_jury"))
    ap.add_argument("--s5a", default=str(O / "s5a_answers"))
    ap.add_argument("--s5a_measures", default=str(O / "s5a_answers" / "measures.csv"))
    ap.add_argument("--s3n", default=str(O / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(O / "s12e_gate_nnunet"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if a.step == "measure":
        if not (out / "decision_rule.json").exists():
            (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
        step_measure(a, out)
    else:
        step_analyse(a, out)


if __name__ == "__main__":
    main()
