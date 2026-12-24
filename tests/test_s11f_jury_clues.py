import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11f_jury_clues as F  # noqa: E402

FINDER = ["rank", "n_cand", "log_seg_ml", "rel_size", "is_largest", "seg_prob_mean", "seg_prob_max"]
SHAPE = [f"rad_s{i}" for i in range(5)]
CON = [f"rad_c{i}" for i in range(5)]
TEX = [f"rad_t{i}" for i in range(4)]
POS = ["rad_dist_to_dom_mm"]
REL = ["rel_seg_prob", "rel_ring_cnr"]


def test_arms():
    FB, arms = F.arm_features(FINDER, SHAPE, CON, TEX, POS, REL)
    assert len(FB) == 24 and len(arms["B0_rad"]) == 24 and arms["B0"] == FINDER
    p = set(arms[F.PRIMARY])
    assert len(p) == 20 and not p & {"rad_dist_to_dom_mm", "seg_prob_mean", "seg_prob_max", "rel_seg_prob"}
    assert len(arms["minus_size"]) == 20 and "rank" not in arms["minus_size"]
    assert set(arms["radiomics_only"]) == set(SHAPE + CON + TEX + POS + ["rel_ring_cnr"])
    assert len(arms["image_only"]) == 14 and not set(arms["image_only"]) & set(FINDER + POS + REL)


def test_analyse(tmp_path):
    n = 200
    ref = np.full(n, 0.8); ref[:20] = 0.0                        # 20 failures in B0_rad
    prim = ref.copy(); prim[:12] = 0.8; prim[100] = 0.05         # rescues 12, one new failure
    d = pd.DataFrame(dict(split="train_oof", cache_id=[f"p{i}" for i in range(n)], B0_rad_dice=ref,
                          **{f"{F.PRIMARY}_dice": prim}))
    arms = {"B0_rad": ["a"], F.PRIMARY: ["b"]}
    summ, comp, ver = F.analyse(d, arms, {f"p{i}" for i in range(10)}, tmp_path)
    s = summ.set_index("arm")
    assert s.loc[F.PRIMARY, "fail01"] == 9 and s.loc[F.PRIMARY, "rescued01"] == 12
    assert s.loc[F.PRIMARY, "new_fail01"] == 1 and s.loc[F.PRIMARY, "dropped_by_jury_rescued"] == 10
    assert comp.iloc[0].fail01_diff == -11 and ver["F1"] == "PASS"
    assert json.loads((tmp_path / "verdict.json").read_text())["F1"] == "PASS"
