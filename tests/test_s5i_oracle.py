"""Tests for scripts/s5i_oracle.py (synthetic measures from tests/test_s5f_questions.py)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s5i_oracle as I  # noqa: E402
from test_s5f_questions import _data  # noqa: E402


def _setup(tmp_path):
    m5a, mres, qc = _data()
    (tmp_path / "s5a").mkdir(); (tmp_path / "s5d").mkdir()
    m5a.to_csv(tmp_path / "s5a" / "measures.csv", index=False)
    mres.to_csv(tmp_path / "s5d" / "rescue_measures.csv", index=False)
    qc.to_csv(tmp_path / "qc.csv", index=False)
    ids = sorted(m5a.cache_id.unique())
    pd.DataFrame(dict(cache_id=ids, fold=[i % 5 for i in range(len(ids))])).to_csv(tmp_path / "folds.csv", index=False)
    return m5a, mres


def test_oracle_actions_follow_labels(tmp_path):
    m5a, mres = _setup(tmp_path)
    o = I.F.add_qc(I.F.outcomes(m5a, mres), tmp_path / "qc.csv")
    p = I.oracles(o)
    assert (p["oracle"].action == o.label).all()
    helps = o.label != "none"
    assert (p["oracle_which"].action[helps] == o.label[helps]).all()
    assert p["oracle_who"].priority[helps].min() > p["oracle_who"].priority[~helps].max()


def test_oracle_is_an_upper_bound(tmp_path):
    _setup(tmp_path)
    I.main(["--out", str(tmp_path / "o"), "--s5a", str(tmp_path / "s5a"), "--s5d", str(tmp_path / "s5d"),
            "--qc_train", str(tmp_path / "qc.csv"), "--qc_val", str(tmp_path / "qc.csv"),
            "--folds", str(tmp_path / "folds.csv")])
    t = pd.read_csv(tmp_path / "o" / "oracle_train_oof.csv").set_index("question")
    for q in ["mask", "stage", "size", "volume"]:
        assert t.loc[q, "oracle"] >= max(t.loc[q, "qc_rule"], t.loc[q, "router_B"]) - 1e-12
        assert t.loc[q, "oracle"] >= t.loc[q, "auto"]
