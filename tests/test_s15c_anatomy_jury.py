import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s15c_anatomy_jury as A  # noqa: E402


def _phantom():
    """Body = box x 10..89, y 20..79 (front = y 79), z all; dark 'lung' hole inside; noise background."""
    rng = np.random.default_rng(0)
    pre = rng.normal(0, 0.05, (100, 100, 30)).astype(np.float32)
    pre[10:90, 20:80, :] += 1.0
    pre[40:60, 30:45, :] = 0.0          # enclosed dark region -> filled
    return pre


def test_body_mask_fills_and_keeps_largest():
    pre = _phantom()
    pre[0:3, 0:3, 0:3] = 5.0            # small bright speck outside the body
    m = A.body_mask(pre)
    assert m[50, 35, 15] and not m[1, 1, 1] and not m[95, 50, 15]
    assert abs(int(m[:, :, 15].sum()) - 80 * 60) < 300


def test_anatomy_rows_positions():
    m = A.body_mask(_phantom())
    r = {d["k"]: d for d in A.anatomy_rows("c", m, [(1, 50, 77, 15), (2, 50, 22, 15), (3, 12, 50, 15), (4, 50, 50, 15)])}
    assert r[1]["anat_ap_rel"] < 0.1 and r[2]["anat_ap_rel"] > 0.9          # front vs back
    assert r[3]["anat_lr_rel"] > 0.9 and r[4]["anat_lr_rel"] < 0.05         # body edge vs midline
    assert r[1]["anat_skin_depth_mm"] <= 4 and r[4]["anat_skin_depth_mm"] > 20


def test_kept_ids():
    assert A.kept_ids("1+3") == [1, 3] and A.kept_ids(np.nan) == [] and A.kept_ids("") == []


def test_otsu_matches_skimage_roughly():
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.normal(0, 0.1, 5000), rng.normal(1, 0.1, 5000)])
    assert 0.3 < A.otsu(v) < 0.7
