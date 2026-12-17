"""Smoke test for scripts/s6f_voi_diagnostics.py on the S6e synthetic tables."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s6e_voi_conformal as V  # noqa: E402
import s6f_voi_diagnostics as D  # noqa: E402
from test_s6e_voi_conformal import _setup  # noqa: E402


def test_diagnostics_run(tmp_path):
    args = _setup(tmp_path)
    args[args.index("--out") + 1] = str(tmp_path / "diag")
    D.main(args)
    o = tmp_path / "diag"
    W = pd.read_csv(o / "d2_conformal_variants.csv")
    assert len(W) == 2 * 2 * 2 * len(D.ALPHAS)
    a = W[(W.plane == "3d") & (W.scale == "mm") & (W.sigma == "constant")].sort_values("alpha")
    assert (a.val_mean_width.diff().dropna() <= 1e-9).all()             # larger alpha -> narrower interval
    SW = pd.read_csv(o / "d3_cost_ratio_sweep.csv")
    assert set(D.RATIOS) <= set(SW.ratio)
    assert V.CALIPER_S == 30.0                                           # global restored after the sweep
    assert "D1" in json.loads((o / "diagnostics.json").read_text())
