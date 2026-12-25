"""S13E (sensitivity, development data): fill the 6 unknown one-click outcomes of S13A/B with real nnInteractive.

S13A/B counted 6 patients as 'unknown' (no gain, pessimistic): their deep click is more than 5 mm from every SegResNet
blob, so the 5 mm rule sends them to nnInteractive, but S5m had saved nnInteractive masks only for its own queue
patients. This script runs nnInteractive for exactly those patients with S5m's own code (same session setup, same
deep click from S3v, same 'nni_post1' and 'nni_sub' tools, same S5a measurements), then re-runs S13A/B unchanged with
the filled table, so every S13B number can be compared with 'unknown = no gain'. Original S5m / S13 outputs are not
touched; everything goes to <out>.
Steps
    --step nni      nnInteractive env, GPU  -> <out>/click_measures_nni.csv (resumable)
    --step analyse  cids env, CPU           -> <out>/click_measures_nni_filled.csv, <out>/s13ab_filled/ (S13A/B rerun)
Usage (server)
    source ~/venvs/nni/bin/activate
    CUDA_VISIBLE_DEVICES=0 python -u scripts/s13e_missing_nni.py --step nni
    source ~/venvs/cids/bin/activate
    python -u scripts/s13e_missing_nni.py --step analyse
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
O = ROOT / "outputs"


def unknown_ids(per_patient):
    df = pd.read_csv(per_patient, index_col=0)
    return sorted(df.index[df.route == "unknown"])


def step_nni(a, out):
    import s5m_click_baselines as M
    ids = set(unknown_ids(a.s13))
    print(f"S13E | {len(ids)} unknown click outcomes in S13A/B: {sorted(ids)}", flush=True)
    full = M.patients

    def only_unknown(ns):
        pats = [p for p in full(ns) if p[0] == "train_oof" and p[1] in ids]
        if len(pats) != len(ids):
            raise SystemExit(f"found {len(pats)} of {len(ids)} patients in the S3v deep clicks")
        return pats

    M.patients = only_unknown
    ns = argparse.Namespace(s3v_out=a.s3v_out, cache_root=a.cache_root, splits=a.splits, population="all",
                            qc_train="", qc_val="", s5a=a.s5a, nni_model=a.nni_model, limit=0)
    M.step_nni(ns, out)


def step_analyse(a, out):
    import s13ab_click_benefit as S
    old = pd.read_csv(a.s5m)
    new = pd.read_csv(out / "click_measures_nni.csv")
    ids = unknown_ids(a.s13)
    got = set(new.loc[(new["mask"] == "nni_post1") & (new.split == "train_oof"), "cache_id"])
    if set(ids) - got:
        raise SystemExit(f"no new nnInteractive result for {sorted(set(ids) - got)}; run --step nni first")
    clash = set(zip(new.split, new.cache_id)) & set(zip(old.split, old.cache_id))
    if clash:
        raise SystemExit(f"new rows overlap S5m rows: {sorted(clash)[:3]}")
    filled = pd.concat([old, new], ignore_index=True)
    filled.to_csv(out / "click_measures_nni_filled.csv", index=False)
    n = new[new["mask"] == "nni_post1"].set_index("cache_id")
    pp = pd.read_csv(a.s13, index_col=0).reindex(ids)
    print("S13E | the 6 patients (before = jury mask Dice; after = real nnInteractive, deep click):")
    print(pd.DataFrame(dict(mechanism=pp.mechanism, before=pp.before.round(3), after=n.dice.reindex(ids).round(3),
                            in_D=pp.index.isin(pd.read_csv(a.queues, index_col=0).query("D == 1").index)))
          .to_string())
    print("\n=== S13A/B rerun with the filled table (compare with the original S13A/B output) ===\n", flush=True)
    S.main(["--s5m", str(out / "click_measures_nni_filled.csv"), "--out", str(out / "s13ab_filled"),
            "--queues", a.queues])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["nni", "analyse"], required=True)
    ap.add_argument("--s13", default=str(O / "s13ab_click_benefit" / "per_patient.csv"))
    ap.add_argument("--s5m", default=str(O / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--queues", default=str(O / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--s3v_out", default=str(O / "s3v_review_agent_oof"))
    ap.add_argument("--s5a", default=str(O / "s5a_answers"))
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--nni_model", default="~/models/nnInteractive/nnInteractive_v1.0")
    ap.add_argument("--out", default=str(O / "s13e_missing_nni"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dict(nni=step_nni, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()
