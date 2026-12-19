import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s9a_recall_first as R  # noqa: E402


def _prob():
    p = np.zeros((60, 60, 60), np.float32)
    p[5:25, 5:25, 5:25] = 0.4            # halo of a tumour
    p[10:20, 10:20, 10:20] = 0.9          # its confident core (1000 vox)
    p[35:45, 35:45, 35:45] = 0.35         # a weak blob the 0.5 threshold misses entirely
    return p


def test_reference_is_standard():
    lab2, c = R.build_case(_prob(), 0.5, 5, "hyst")
    assert len(c) == 1 and c[0][1] == 1000                 # only the confident core
    assert (lab2 > 0).sum() == 1000


def test_hysteresis_detects_low_delineates_at_half():
    lab2, c = R.build_case(_prob(), 0.3, 5, "hyst")
    sizes = sorted(s for _, s in c)
    assert sizes == [1000, 1000]                          # core kept at 0.5; weak blob found at 0.3
    ks = [k for k, _ in c]
    halo = (lab2 > 0) & ~np.isin(lab2, ks)
    assert halo.sum() == 20 ** 3 - 1000                   # the 0.4 halo is excluded from background, not a candidate


def test_loose_keeps_whole_component_and_K():
    lab2, c = R.build_case(_prob(), 0.3, 5, "loose")
    assert sorted(s for _, s in c) == [1000, 8000]
    _, c1 = R.build_case(_prob(), 0.3, 1, "hyst")
    assert len(c1) == 1


def test_configs():
    assert len(R.HYST) == 6 and "ref_t50_k5" in R.CONFIGS and "loose_t30_k5" in R.CONFIGS
