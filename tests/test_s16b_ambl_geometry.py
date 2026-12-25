import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s16b_ambl_geometry as G  # noqa: E402


@pytest.mark.parametrize("m", G.inplane_maps())
def test_match_and_affine_recover_geometry(m):
    rng = np.random.default_rng(0)
    S, R, C = 6, 8, 8
    D = rng.normal(size=(S, R, C))                         # DICOM order: slice, row, col
    X, Y = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    ps = (0.7, 0.8)                                        # (row spacing, col spacing)
    ipp = lambda s: np.array([-50.0, -60.0, 10.0 + 2.5 * s])
    nif = np.stack([G.apply_map(D[S - 1 - k], m) for k in range(S)])   # slice order reversed in the NIfTI
    vols = {0: nif}
    matches = []
    for s in (1, 4):
        corr, p, k, mm = G.best_match(D[s], vols)
        assert corr > 0.999 and p == 0 and k == S - 1 - s and mm == m
        matches.append(dict(k=k, map=mm, ipp=ipp(s).tolist(), iop=list(X) + list(Y), ps=list(ps)))
    A, step = G.build_affine(matches, nif.shape[1:])
    assert abs(step) == pytest.approx(2.5)
    for _ in range(30):
        s, r, c = rng.integers(0, S), rng.integers(0, R), rng.integers(0, C)
        world = ipp(s) + X * c * ps[1] + Y * r * ps[0]
        k = S - 1 - s
        ij = [(i, j) for i in range(nif.shape[1]) for j in range(nif.shape[2]) if G.ij_to_rc(i, j, m, nif.shape[1:]) == (r, c)]
        assert len(ij) == 1 and nif[k, ij[0][0], ij[0][1]] == D[s, r, c]
        got = A @ np.array([k, ij[0][0], ij[0][1], 1.0])
        assert np.allclose(got[:3], world)


def test_choose_series():
    ser = [dict(SeriesDescription="Registered AX Sen Vibrant MultiPhase", ImageCount=580, SeriesInstanceUID="r"),
           dict(SeriesDescription="AX Sen Vibrant MultiPhase", ImageCount=580, SeriesInstanceUID="a"),
           dict(SeriesDescription="Ax T2 FSE", ImageCount=116, SeriesInstanceUID="t")]
    assert G.choose_series(ser, 116)["SeriesInstanceUID"] == "a"
    assert G.choose_series(ser, 100) is None


def test_lps_to_ras():
    A = np.eye(4); A[:3, 3] = [1, 2, 3]
    assert np.allclose(G.lps_to_ras(A)[:3, 3], [-1, -2, 3])
