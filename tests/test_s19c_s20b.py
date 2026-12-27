import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s19c_set_jury_seeds as C  # noqa: E402
import s20b_swin_val as V  # noqa: E402


def test_average_ensemble():
    a = np.full((2, 2), 255, np.uint8); b = np.zeros((2, 2), np.uint8); c = np.full((2, 2), 128, np.uint8)
    p, m = V.average([a, b, c])
    assert p.dtype == np.uint8 and int(p[0, 0]) == 128 and m.sum() == 4      # mean 0.5016 > 0.5
    p, m = V.average([a, b, b])
    assert int(p[0, 0]) == 85 and m.sum() == 0


def test_summarise_runs():
    runs = pd.DataFrame(dict(run=[0, 1, 2], segmenter="segresnet", mean_dice=[0.76, 0.761, 0.759], fail01=[51, 56, 53],
                             fail05=[133, 134, 132]))
    s = C.summarise(runs, {"segresnet": dict(mean_dice=0.7532, fail01=60, fail05=137)})
    r = s.iloc[0]
    assert r.runs == 3 and abs(r.mean_dice_mean - 0.76) < 1e-9 and r.fail01_min == 51 and r.fail01_max == 56
    assert r.HGB_fail01 == 60
