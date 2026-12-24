import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11d_selective_recovery as S  # noqa: E402


def _cands(cid, tumour_rejected, rng):
    rows = []
    for k, (tum, kept) in enumerate([(not tumour_rejected, True), (tumour_rejected, False), (False, False)], 1):
        r = dict(cache_id=cid, k=k, size_vox=1000 * (4 - k), rank=k - 1, cx=10.0 * k, cy=5.0, cz=5.0,
                 inter_vox=500 if tum else 0, on_tumour=int(tum))
        for c in S.BLOB:
            if c not in ("score", "rank"):
                r[c] = rng.normal() + (2.0 if tum else 0.0)
        rows.append((r, kept, (0.9 if kept else (0.35 if tum else 0.1))))
    return rows


def test_patient_features():
    c = pd.DataFrame(dict(k=[1, 2, 3], size_vox=[3000, 2000, 1000], rank=[0, 1, 2], cx=[0., 30., 60.],
                          cy=[0., 40., 0.], cz=[0., 0., 0.], score=[0.9, 0.3, 0.1], kept=[True, False, False],
                          **{c: [0.5, 0.5, 0.5] for c in S.BLOB if c not in ("score", "rank")}))
    f = S.patient_features(c, 2)
    assert abs(f["dist_to_kept_mm"] - 50) < 1e-9 and abs(f["score_gap"] - 0.6) < 1e-9
    assert f["dropped_largest"] == 0 and abs(f["discarded_frac"] - 0.5) < 1e-9 and f["n_kept"] == 1


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    tab, js, pp, folds = [], [], [], []
    for i in range(150):
        cid = f"p{i:03d}"
        bad = i % 7 == 0                       # 22 patients: jury dropped the tumour (it is the best rejected blob)
        for r, kept, sc in _cands(cid, bad, rng):
            tab.append(r); js.append(dict(split="train_oof", cache_id=cid, k=r["k"], score=sc, kept=kept))
        if bad:
            base, rec = 0.0, 0.75
        else:
            base, rec = 0.85, 0.80
        pp.append(dict(cache_id=cid, best_rej_k=2, best_rej_score=0.35 if bad else 0.1, base_dice=base,
                       base_jaccard=base / (2 - base), base_hd95=3.0, base_nsd=base, rec_dice=rec,
                       rec_jaccard=rec / (2 - rec), rec_hd95=9.0, rec_nsd=rec, added_ml=2.0,
                       added_on_tumour=int(bad)))
        folds.append(dict(cache_id=cid, outer_fold=i % 5))
    k3 = tmp_path / "s3k"; k3.mkdir(); n3 = tmp_path / "s3n"; n3.mkdir()
    pd.DataFrame(tab).to_csv(k3 / "train_oof_table.csv", index=False)
    pd.DataFrame(folds).to_csv(k3 / "folds.csv", index=False)
    pd.DataFrame(js).to_csv(n3 / "jury_scores.csv", index=False)
    pd.DataFrame(pp).to_csv(tmp_path / "s11c.csv", index=False)
    out = tmp_path / "out"
    S.main(["--s11c", str(tmp_path / "s11c.csv"), "--s3k", str(k3), "--s3n", str(n3), "--out", str(out)])
    v = json.loads((out / "verdict.json").read_text())
    r = v["primary_result"]
    assert r["fail01"] < 22 and r["new_fail01"] == 0 and r["precision"] > 0.9
    assert (out / "decision_rule.json").exists()
    o = pd.read_csv(out / "oof_benefit.csv")
    assert len(o) == 150 and o.prob.notna().all()
