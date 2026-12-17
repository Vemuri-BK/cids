"""Smoke test for scripts/s6i_oracle_qc.py (analyse step) on the S6e synthetic tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s6i_oracle_qc as O  # noqa: E402
from test_s6e_voi_conformal import _setup  # noqa: E402


def test_analyse(tmp_path):
    args = _setup(tmp_path)
    m = pd.read_csv(tmp_path / "s5a" / "measures.csv")
    sel = (m["mask"] == "auto") & (m.diameter_mm == 47.0)                 # the borderline-size group: poorly localised
    m.loc[sel, "dice"] = 0.3
    m.to_csv(tmp_path / "s5a" / "measures.csv", index=False)
    args[args.index("--out") + 1] = str(tmp_path / "o")
    O.main(["--step", "analyse"] + args)
    W = pd.read_csv(tmp_path / "o" / "oracle_intervals.csv")
    assert {"none", "qc_top20", "oracle_dice"} == set(W.strata)
    orc = W[(W.strata == "oracle_dice") & (W.plane == "3d") & (W.sigma == "constant") & (W.split == "train_oof")]
    assert {"good", "bad"} <= set(orc.group)
    P = pd.read_csv(tmp_path / "o" / "oracle_routers.csv")
    assert "pflip_router_r6_stage" in P and P.auroc_pflip_stage_wrong.notna().any()
    Q = pd.read_csv(tmp_path / "o" / "qc_baseline.csv")
    assert set(Q.target) == {"dice<0.5", "dice<0.1", "click_fixes_stage", "all_fields_click_gain"}
