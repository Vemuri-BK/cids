"""Synthetic tests for the leave-one-hospital-out split (make_lohodev_splits) and the Level 1 jury (S5o). CPU."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import make_lohodev_splits as M  # noqa: E402
import s5o_loho_jury as O  # noqa: E402
from test_s5l_feature_groups import _config, _table  # noqa: E402


def test_lohodev_never_uses_test():
    rows = []
    for h in M.HOSPITALS:
        for s in ("train", "val", "test"):
            rows.append(dict(cache_id=f"{h.lower()}_{s}1", official="train" if s != "test" else "test", split=s))
    df = M.lohodev(pd.DataFrame(rows))
    for h in M.HOSPITALS:
        c = df.set_index("cache_id")[f"lohodev_{h}"]
        assert (c[df.set_index("cache_id").split == "test"] == "excluded").all()
        assert c[f"{h.lower()}_train1"] == "heldout" and c[f"{h.lower()}_val1"] == "heldout"
        other = [x for x in M.HOSPITALS if x != h][0].lower()
        assert c[f"{other}_train1"] == "train" and c[f"{other}_val1"] == "val"


def _s3k(tmp, C):
    d = tmp / "s3k"; d.mkdir()
    tr = pd.concat([_table(30, i, h.lower()) for i, h in enumerate(M.HOSPITALS)])
    va = _table(12, 9, "duke").assign(cache_id=lambda x: x.cache_id.str.replace("duke_", "duke_v"))
    tr.to_csv(d / "train_oof_table.csv", index=False); va.to_csv(d / "val_table.csv", index=False)
    pp = []
    for s, t in (("train_oof", tr), ("val", va)):
        for cid in sorted(t.cache_id.unique()):
            pp.append(dict(split=s, cache_id=cid, B0_dice=0.5, B0_rad_dice=0.6, B0_subset="1", B0_rad_subset="1"))
    pd.DataFrame(pp).to_csv(d / "per_patient.csv", index=False)
    return d


def test_end_to_end(tmp_path):
    C, cfg = _config(tmp_path)
    s3k = _s3k(tmp_path, C)
    out = tmp_path / "o"
    O.main(["--s3k", str(s3k), "--config", str(cfg), "--out", str(out)])
    assert json.loads((out / "loho_rule.json").read_text())["L1"].startswith("pooled")
    df = pd.read_csv(out / "per_patient_subsets.csv")
    assert len(df) == 4 * 30 + 12 and set(df.hospital) == set(M.HOSPITALS)
    for n in ("loho_B0", "loho_B0_rad", "B0", "B0_rad", "keep_all", "perfect"):
        assert f"{n}_dice" in df and f"{n}_subset" in df
    th = pd.read_csv(out / "selected_thresholds.csv")
    assert set(th.hospital) == set(M.HOSPITALS) and (th.n_train + th.n_heldout == len(df)).all()
    assert "L1_loho_radiomics" in json.loads((out / "claims.json").read_text())
    s = pd.read_csv(out / "dice_summary.csv")
    assert (s[s.arm == "B0_rad"].dice.round(6) == 0.6).all()
