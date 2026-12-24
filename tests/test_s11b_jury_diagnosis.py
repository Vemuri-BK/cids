import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11b_jury_diagnosis as D  # noqa: E402


def test_auc():
    assert D.auc([3, 4], [1, 2]) == 1.0 and D.auc([1], [1]) == 0.5 and np.isnan(D.auc([], [1]))


def test_pair_and_triggers():
    c = pd.DataFrame(dict(k=[1, 2, 3], on_tumour=[1, 0, 0], inter_vox=[500, 0, 0], score=[0.3, 0.9, 0.1],
                          kept=[False, True, False], rank=[1, 0, 2]))
    t, r = D.pick_pair(c, problem=True)
    assert t.k == 1 and r.k == 2
    tg = D.triggers(c)
    assert tg["best_dropped_is_tumour"] == 1 and abs(tg["best_dropped_score"] - 0.3) < 1e-12
    assert tg["dropped_largest"] == 0


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    rows, js, pp, fa = [], [], [], []
    for i in range(12):
        cid = f"p{i}"
        problem = i < 4
        for k, tum in ((1, 1), (2, 0)):
            r = dict(cache_id=cid, k=k, on_tumour=tum, inter_vox=400 if tum else 0, rank=k - 1)
            for c in D.CLUES:
                r[c] = rng.normal() + (1.0 if tum else 0.0)
            r["rank"] = k - 1
            rows.append(r)
            kept = (tum == 0) if problem else (tum == 1)
            js.append(dict(split="train_oof", cache_id=cid, k=k, score=0.8 if kept else 0.2, kept=kept))
        pp.append(dict(split="train_oof", cache_id=cid, B0_rad_dice=0.0 if problem else 0.8))
        if problem:
            fa.append(dict(cache_id=cid, cause="dropped_by_jury", state="harmed"))
    rows.append(dict(cache_id="empty", k=-1, on_tumour=0, inter_vox=0, rank=np.nan, **{c: np.nan for c in D.CLUES if c != "rank"}))
    pp.append(dict(split="train_oof", cache_id="empty", B0_rad_dice=0.0))
    k3 = tmp_path / "s3k"; k3.mkdir(); n3 = tmp_path / "s3n"; n3.mkdir(); a11 = tmp_path / "s11a"; a11.mkdir()
    pd.DataFrame(rows).to_csv(k3 / "train_oof_table.csv", index=False)
    pd.DataFrame(pp).to_csv(k3 / "per_patient.csv", index=False)
    pd.DataFrame(js).to_csv(n3 / "jury_scores.csv", index=False)
    pd.DataFrame(fa).to_csv(a11 / "failures.csv", index=False)
    out = tmp_path / "out"
    D.main(["--s3k", str(k3), "--s3n", str(n3), "--s11a", str(a11), "--out", str(out)])
    s = json.loads((out / "summary.json").read_text())
    assert s["n_problem"] == 4 and s["n_reference"] == 8
    assert s["tumour_is_best_dropped"]["problem"] == 1.0
    fl = pd.read_csv(out / "pair_flips.csv").set_index("clue")
    assert fl.loc["score", "problem_tumour_higher"] == 0.0 and fl.loc["score", "reference_tumour_higher"] == 1.0
