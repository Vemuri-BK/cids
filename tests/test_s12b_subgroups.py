import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12b_subgroups as G  # noqa: E402


def _write(tmp_path, bad_parity=False):
    rng = np.random.default_rng(0)
    ids = [f"p{i:03d}" for i in range(80)]
    sp, s5l, m, q = [], [], [], []
    for i, c in enumerate(ids):
        col = ["DUKE", "ISPY1", "ISPY2", "NACT"][i % 4]
        jury = 0.0 if i < 8 else 0.8
        sp.append(dict(cache_id=c, collection=col))
        s5l.append(dict(split="train_oof", cache_id=c, keep_all_dice=0.6, largest_dice=0.7, B0_rad_dice=jury,
                        perfect_dice=0.85))
        e = [15.0, 35.0, 70.0][i % 3]
        m += [dict(split="train_oof", cache_id=c, mask="expert", diameter_mm=e, volume_ml=5, n_lesions=1 + (i % 5 == 0)),
              dict(split="train_oof", cache_id=c, mask="auto", diameter_mm=e - 2, volume_ml=4, n_lesions=1)]
        q.append(dict(cache_id=c, current=int(i < 4), D=int(i < 6), dual_max=int(i < 6)))
    pd.DataFrame(sp).to_csv(tmp_path / "sp.csv", index=False)
    pd.DataFrame(s5l).to_csv(tmp_path / "s5l.csv", index=False)
    pd.DataFrame(m).to_csv(tmp_path / "m.csv", index=False)
    pd.DataFrame(q).to_csv(tmp_path / "q.csv", index=False)
    g = {}
    for arm, left in (("none", 8), ("current", 4), ("D", 2), ("dual_max", 2)):
        f = np.zeros(80, int); f[8 - left:8] = 1
        if bad_parity and arm == "none":
            f[0] = 0
        g[arm] = pd.DataFrame(dict(dice=0.5, fail01=f), index=pd.Index(ids, name="cache_id"))
    pd.concat(g, axis=1).to_csv(tmp_path / "g.csv")
    return ["--splits", str(tmp_path / "sp.csv"), "--s5l", str(tmp_path / "s5l.csv"), "--s5a", str(tmp_path / "m.csv"),
            "--queues", str(tmp_path / "q.csv"), "--s11g", str(tmp_path / "g.csv"), "--out", str(tmp_path / "o")]


def test_end_to_end(tmp_path):
    G.main(_write(tmp_path))
    d = pd.read_csv(tmp_path / "o" / "subgroups.csv").set_index(["group", "level"])
    a = d.loc[("all", "all")]
    assert a.n == 80 and a.fail01 == 8 and a.qc_caught_current == 4 and a.left_after_click_dual == 2
    assert abs(a.diam_bias + 2) < 1e-9 and a.within5 == 1.0
    assert d.loc[("source collection", "DUKE")].n == 20
    assert d.loc[("mask quality", "jury Dice < 0.5")].n == 8
    assert d.loc[("expert lesions", "multifocal")].n == 16
    assert d.loc[("all", "all")].jml_lo <= d.loc[("all", "all")].jury_minus_largest <= d.loc[("all", "all")].jml_hi


def test_parity_stop(tmp_path):
    try:
        G.main(_write(tmp_path, bad_parity=True))
        assert False
    except SystemExit as e:
        assert "parity" in str(e)
