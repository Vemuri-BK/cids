"""Tests for scripts/s6b_caliper_realism.py (synthetic geometry and measures)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import s6b_caliper_realism as C  # noqa: E402
from test_s5e_routing import _data  # noqa: E402


def test_feret_2d_line_and_square():
    a = np.zeros((30, 30), bool); a[5, 3:13] = True
    assert C.feret_2d(a) == 10.0
    b = np.zeros((30, 30), bool); b[0:10, 0:10] = True
    assert abs(C.feret_2d(b) - (np.sqrt(2) * 9 + 1)) < 1e-9


def test_axial_diameter_of_a_tilted_rod_is_shorter_than_3d():
    sh = (40, 40, 60)
    g = np.indices(sh).astype(float)
    t = (g[2] - 10) / 40.0                                            # rod from z=10 to z=50, tilted in x
    rod = (t >= 0) & (t <= 1) & ((g[0] - (10 + 20 * t)) ** 2 + (g[1] - 20) ** 2 <= 9)
    ax, s = C.plane_diameters(rod, C.AXIAL_AXIS)
    d3 = C.A.feret_diameter(rod)
    assert ax < 10 < 40 < d3 and s >= 0


def _setup(tmp):
    m5a, mres, qc = _data()
    e = m5a[m5a["mask"] == "expert"]
    # axial caliper = 3D diameter minus 3 mm (a caliper reads a bit short)
    dia = pd.DataFrame(dict(cache_id=e.cache_id, split=e.split, d3d=e.diameter_mm, d_axial=e.diameter_mm - 3.0,
                            axial_slice=10, d_coronal=e.diameter_mm - 5, d_sagittal=e.diameter_mm - 6))
    for d in ("s5a", "s5d", "out"):
        (tmp / d).mkdir()
    m5a.to_csv(tmp / "s5a" / "measures.csv", index=False)
    mres.to_csv(tmp / "s5d" / "rescue_measures.csv", index=False)
    qc.to_csv(tmp / "qc.csv", index=False)
    dia.to_csv(tmp / "out" / "diameters.csv", index=False)
    return ["--out", str(tmp / "out"), "--s5a", str(tmp / "s5a"), "--s5d", str(tmp / "s5d"),
            "--qc_train", str(tmp / "qc.csv"), "--qc_val", str(tmp / "qc.csv")]


def test_outcomes_and_budget(tmp_path):
    _setup(tmp_path)
    m5a = pd.read_csv(tmp_path / "s5a" / "measures.csv"); mres = pd.read_csv(tmp_path / "s5d" / "rescue_measures.csv")
    dia = pd.read_csv(tmp_path / "out" / "diameters.csv")
    t = C.outcome_table(m5a, mres, dia, "R2D")
    assert (t.st_cal0 == 1).all()                                     # perfect 2D caliper is always right under R2D
    assert t.st_cal5.mean() < 1 and (t.st_cal5 <= t.st_cal0).all()
    order = list(C.A.qc_order(tmp_path / "qc.csv", t.index))
    st, al, sec = C.run_policy(t, order, 100, "all_caliper", 0.0)
    assert sec.sum() == 100 * C.CALIPER_S and (al <= st).all()
    st0, _, sec0 = C.run_policy(t, order, 0, "routed", 0.0)
    assert sec0.sum() == 0 and np.allclose(st0, t.st_auto)


def test_end_to_end(tmp_path):
    args = _setup(tmp_path)
    C.main(["--step", "analyse"] + args)
    o = tmp_path / "out"
    assert (o / "caliper_rule.json").exists()
    c = json.loads((o / "caliper_claims.json").read_text())["train_oof"]
    assert set(c) == {"K1", "K2", "K3"}
    assert c["K2"]["holds"]                                           # borderline 55 mm cases: only a caliper fixes them
    cur = pd.read_csv(o / "curves.csv")
    x = cur[(cur.split == "train_oof") & (cur.reference == "R3D") & (cur.policy == "all_caliper")]
    acc = x.pivot_table(index="budget", columns="caliper_sd", values="t_stage_acc")
    assert (acc[0.0] >= acc[5.0] - 1e-12).all()                       # more reader error -> never better
    r = cur[(cur.policy == "random_click") & (cur.budget == 0.10)]
    assert len(r) == 2 * len(C.SDS)                                   # 2 references x SDs (synthetic: train only)
