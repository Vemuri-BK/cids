"""Synthetic tests for S5n (per-question comparison, edge-error direction, bias correction). CPU."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5n_answer_errors as N  # noqa: E402

ARMS = ["expert", "B0_rad", "B0", "largest", "rel20", "keep_all", "perfect"]


def _measures(n_tr=60, n_va=30, shrink=4.0, seed=0):
    """Masks systematically 4 mm too small in diameter and 20% too small in volume."""
    rng = np.random.default_rng(seed)
    rows = []
    for split, n in (("train_oof", n_tr), ("val", n_va)):
        for i in range(n):
            d = float(rng.uniform(12, 60)); v = d ** 3 / 2000
            e = dict(volume_ml=v, diameter_mm=d, t_stage=N.A.t_stage(d), n_lesions=1, side=1)
            for arm in ARMS:
                if arm == "expert":
                    r = dict(e, dice=1.0)
                else:
                    dm = d - shrink + rng.normal(0, 0.5)
                    r = dict(volume_ml=0.8 * v, diameter_mm=dm, t_stage=N.A.t_stage(dm), side=1, dice=0.8,
                             n_lesions=2 if arm == "keep_all" else 1)
                rows.append(dict(split=split, cache_id=f"{split}{i}", arm=arm, **r))
    return pd.DataFrame(rows)


def test_direction_detects_undersegmentation():
    dr, conf = N.direction(_measures())
    r = dr[(dr.split == "train_oof") & (dr.arm == "B0_rad") & (dr.patients.str.startswith("found"))
           & (dr.expert_stage == "all stages")].iloc[0]
    assert r.diam_err_median_mm == pytest.approx(-4, abs=0.5) and r.diam_under_share > 0.95 and r.diam_sign_p < 1e-6
    assert r.vol_ratio_median == pytest.approx(0.8) and r.vol_under_share == 1.0
    assert all(c["over_staged"] == 0 for c in conf)


def test_bias_correction_fixes_size_on_val():
    info, cr = N.correction(_measures())
    assert info["diameter_offset_mm"] == pytest.approx(-4, abs=0.5) and info["volume_ratio"] == pytest.approx(0.8)
    t = cr.set_index("question")
    assert t.loc["size", "after"] == 1.0 and t.loc["volume", "after"] == 1.0
    assert t.loc["stage", "after"] >= t.loc["stage", "before"]


def test_per_question_and_main(tmp_path):
    pq = N.per_question(_measures())
    k = pq[(pq.split == "train_oof") & (pq.versus == "keep_all") & (pq.question == "lesions")].iloc[0]
    assert k["diff"] == 1.0 and k.significant
    assert not pq[(pq.versus == "B0") & (pq.question == "stage")].significant.any()
    (tmp_path / "s5k").mkdir()
    _measures().to_csv(tmp_path / "s5k" / "measures.csv", index=False)
    N.main(["--s5k", str(tmp_path / "s5k"), "--out", str(tmp_path / "o")])
    for f in ("A_per_question.csv", "B_direction.csv", "B_stage_confusion.json", "B_bias_correction_val.csv"):
        assert (tmp_path / "o" / f).exists()
    assert json.loads((tmp_path / "o" / "B_bias_correction.json").read_text())["volume_ratio"] == pytest.approx(0.8)


def test_test_rows_refused(tmp_path):
    df = _measures(); df.loc[0, "split"] = "test"
    (tmp_path / "s5k").mkdir(); df.to_csv(tmp_path / "s5k" / "measures.csv", index=False)
    with pytest.raises(SystemExit):
        N.main(["--s5k", str(tmp_path / "s5k"), "--out", str(tmp_path / "o")])
