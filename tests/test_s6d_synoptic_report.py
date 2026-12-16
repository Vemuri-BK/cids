"""Tests for scripts/s6d_synoptic_report.py (tiny synthetic cache, candidate maps and tables)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s6d_synoptic_report as D  # noqa: E402

SH = (48, 40, 44)


def ball(c, r):
    g = np.indices(SH)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def _setup(tmp):
    rng = np.random.default_rng(1)
    for d in ("cache/train", "cache/val", "cases_tr", "cases_va", "s3k", "s5a"):
        (tmp / d).mkdir(parents=True)
    sp, pp, m5a, qc = [], [], [], {"train_oof": [], "val": []}
    for split, cs, n in (("train_oof", "train", 10), ("val", "val", 4)):
        for i in range(n):
            cid = f"duke_{split[:2]}{i}"
            gt = ball((14 + i % 4, 20, 22), 5 + i % 3)
            img = np.stack([rng.random(SH) * 0.1 + 0.5, rng.random(SH) * 0.1 + 0.5]).astype(np.float32)
            np.savez(tmp / "cache" / cs / f"{cid}.npz", image=img, label=gt[None].astype(np.uint8))
            lab = np.zeros(SH, np.int32); lab[ball((14 + i % 4, 20, 22), 5)] = 2; lab[ball((38, 20, 22), 4)] = 5
            np.savez(tmp / ("cases_tr" if split == "train_oof" else "cases_va") / f"{cid}.npz", lab=lab)
            kept = "2+5" if i % 3 == 0 else "2"
            sp.append(dict(cache_id=cid, split=cs, official="train" if cs == "train" else "val"))
            pp.append(dict(split=split, cache_id=cid, B0_rad_subset=kept))
            auto = np.isin(lab, [int(k) for k in kept.split("+")])
            m5a.append(dict(split=split, cache_id=cid, mask="auto",
                            diameter_mm=D.A.answers(auto, img[1] > 0, 0)["diameter_mm"]))
            qc[split].append(dict(cache_id=cid, risk_baseline=1 - i / n, is_empty=0))
    pd.DataFrame(sp).to_csv(tmp / "splits.csv", index=False)
    pd.DataFrame(pp).to_csv(tmp / "s3k" / "per_patient.csv", index=False)
    pd.DataFrame(m5a).to_csv(tmp / "s5a" / "measures.csv", index=False)
    (tmp / "s5a" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    for s, rows in qc.items():
        pd.DataFrame(rows).to_csv(tmp / f"qc_{s}.csv", index=False)
    return ["--out", str(tmp / "out"), "--cache_root", str(tmp / "cache"), "--splits", str(tmp / "splits.csv"),
            "--s3k", str(tmp / "s3k"), "--s5a", str(tmp / "s5a"), "--train_cases", str(tmp / "cases_tr"),
            "--val_cases", str(tmp / "cases_va"), "--qc_train", str(tmp / "qc_train_oof.csv"),
            "--qc_val", str(tmp / "qc_val.csv"), "--workers", "2"]


def test_end_to_end(tmp_path):
    args = _setup(tmp_path)
    D.main(["--step", "build"] + args)
    f = pd.read_csv(tmp_path / "out" / "report_fields.csv")
    assert len(f) == 14 and (f.auto_axial_mm <= f.auto_diameter_mm + 1e-9).all()
    assert (f[f.cache_id.str.endswith(("0", "3", "6", "9"))].auto_n_lesions == 2).all()     # '2+5' kept
    D.main(["--step", "evaluate", "--examples", "duke_tr1,not_a_patient"] + args)
    o = tmp_path / "out"
    S = pd.read_csv(o / "report_accuracy.csv")
    al = S[(S.split == "train_oof") & (S.stratum == "all")].set_index("field")
    assert al.loc["all_fields_3d", "accuracy"] <= al.loc["lesions", "accuracy"]
    hi = S[(S.split == "train_oof") & (S.stratum == "qc_tier") & (S.group == "HIGH")]
    assert hi.n.iloc[0] == 1                                             # 10% of 10 patients
    txt = (o / "reports" / "duke_tr1.txt").read_text()
    assert "SYNOPTIC" in txt and "Longest axial-slice diameter" in txt and "NOT ASSESSED" in txt
    assert len((o / "reports.jsonl").read_text().splitlines()) == 14
