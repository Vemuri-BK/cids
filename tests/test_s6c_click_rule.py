"""Tests for scripts/s6c_click_rule.py (synthetic tables)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s6c_click_rule as R  # noqa: E402


def test_rule_choice():
    c = R.rule_choice([0.0, 4.9, 5.0, 5.1, np.nan, 30.0], 5.0)
    assert list(c) == ["cn", "cn", "cn", "nni", "nni", "nni"]


def _row(split, cid, tool, dice, diam, n_les=1, **kw):
    return dict(split=split, cache_id=cid, mask=tool, dice=dice, volume_ml=10.0 * dice + 0.1, diameter_mm=diam,
                t_stage="T2" if diam <= 50 else "T3", n_lesions=n_les, side=1, **kw)


def _setup(tmp, n=40):
    m5a, s5d, nni, oc = [], [], [], []
    for i in range(n):
        cid = f"p{i:03d}"
        near = i % 2 == 0                                 # even: click on a blob -> Cn right; odd: missed -> nni right
        m5a += [_row("train_oof", cid, "expert", 1.0, 30.0), _row("train_oof", cid, "auto", 0.3, 20.0)]
        s5d += [_row("train_oof", cid, "cn", 0.8 if near else 0.0, 30.0 if near else 5.0, click_in_gt=7),
                _row("train_oof", cid, "fmax", 0.6, 28.0),
                _row("train_oof", cid, "v1_rescue", 0.8 if near else 0.6, 30.0 if near else 28.0)]
        nni.append(_row("train_oof", cid, "nni_post1", 0.5 if near else 0.75, 31.0, seconds=0.3, click_in_gt=near))
        oc.append(dict(split="train_oof", cache_id=cid, click="deep", cn_dist_mm=0.0 if near else (np.nan if i % 4 == 1 else 12.0)))
    for d in ("s5a", "s5d", "s5m", "s3v"):
        (tmp / d).mkdir()
    pd.DataFrame(m5a).to_csv(tmp / "s5a" / "measures.csv", index=False)
    pd.DataFrame(s5d).to_csv(tmp / "s5d" / "rescue_measures.csv", index=False)
    pd.DataFrame(nni).to_csv(tmp / "s5m" / "click_measures_nni.csv", index=False)
    pd.DataFrame(oc).to_csv(tmp / "s3v" / "outcomes.csv", index=False)
    return ["--out", str(tmp / "out"), "--s5a", str(tmp / "s5a"), "--s5d", str(tmp / "s5d"), "--s5m", str(tmp / "s5m"),
            "--s3v_out", str(tmp / "s3v")]


def test_end_to_end(tmp_path):
    R.main(_setup(tmp_path))
    o = tmp_path / "out"
    assert (o / "click_rule_rule.json").exists()
    S = pd.read_csv(o / "rule_summary.csv").set_index("arm")
    assert abs(S.loc["rule5_nni", "dice"] - (0.8 + 0.75) / 2) < 1e-9       # picks the right tool for every patient
    assert S.loc["rule5_nni", "share_to_nni"] == 0.5
    assert abs(S.loc["v1_rescue", "dice"] - (0.8 + 0.6) / 2) < 1e-9
    c = json.loads((o / "rule_claims.json").read_text())["R1_rule_vs_v1_rescue"]
    assert c["holds"] and c["dice_diff"] > 0
