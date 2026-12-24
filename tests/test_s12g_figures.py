import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12g_figures as F  # noqa: E402


def test_skips_missing_and_draws(tmp_path):
    b = pd.DataFrame(dict(arm=["none", "current", "current", "D", "D", "dual_max", "dual_max"],
                          budget=[0, .05, .1, .05, .1, .05, .1], mean_dice=0.77, fail01=[60, 40, 32, 32, 21, 38, 24]))
    b.to_csv(tmp_path / "b.csv", index=False)
    F.main(["--budget", str(tmp_path / "b.csv"), "--threshold", str(tmp_path / "x.csv"), "--a4", str(tmp_path / "x.csv"),
            "--selection", str(tmp_path / "x.csv"), "--caliper", str(tmp_path / "x.csv"),
            "--subgroups", str(tmp_path / "x.csv"), "--out", str(tmp_path / "o")])
    assert (tmp_path / "o" / "fig_qc_budget.png").exists()
    assert not (tmp_path / "o" / "fig_selection.png").exists()
