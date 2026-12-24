import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12a_measure_agreement as A  # noqa: E402


def test_icc_ccc_perfect_and_bias():
    x = np.linspace(10, 60, 50)
    assert abs(A.icc_21(x, x) - 1) < 1e-12 and abs(A.ccc(x, x) - 1) < 1e-12
    assert A.ccc(x + 5, x) < 1 and A.icc_21(x + 5, x) < 1
    assert list(A.category([0, 15, 20, 35, 51, np.nan])) == ["T0", "T1", "T1", "T2", "T3", "T0"]


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    m, rf = [], []
    for s, n in (("train_oof", 60), ("val", 20), ("test", 5)):
        for i in range(n):
            c = f"{s}_{i}"
            e = float(rng.uniform(8, 80))
            empty = s == "train_oof" and i < 3
            a_ = 0.0 if empty else e - 2 + rng.normal(0, 1)
            m += [dict(split=s, cache_id=c, mask="expert", diameter_mm=e, volume_ml=e / 5, n_lesions=1),
                  dict(split=s, cache_id=c, mask="auto", diameter_mm=a_, volume_ml=0.0 if empty else e / 5 * 0.9,
                       n_lesions=0 if empty else 1 + (i % 7 == 0))]
            rf.append(dict(split=s, cache_id=c, expert_axial_mm=e - 5, auto_axial_mm=a_ - 5))
    pd.DataFrame(m).to_csv(tmp_path / "m.csv", index=False)
    pd.DataFrame(rf).to_csv(tmp_path / "rf.csv", index=False)
    out = tmp_path / "o"
    A.main(["--s5a", str(tmp_path / "m.csv"), "--s6d", str(tmp_path / "rf.csv"), "--out", str(out), "--no_plot"])
    ag = pd.read_csv(out / "agreement.csv").set_index(["split", "quantity"])
    r = ag.loc[("train_oof", "3D diameter (mm)")]
    assert r.n == 57 and r.n_empty_auto == 3 and -2.6 < r.bias < -1.4 and r.bias_lo < r.bias < r.bias_hi
    assert abs(ag.loc[("train_oof", "volume ratio (auto / expert)"), "bias"] - 0.9) < 1e-9
    st = pd.read_csv(out / "staging_errors.csv").set_index(["split", "reference"])
    assert st.loc[("train_oof", "3D"), "empty_T0"] == 3 and "test" not in st.index.get_level_values(0)
    assert st.loc[("train_oof", "3D"), "under"] >= 3
