import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s20a_swin_oof_jury as W  # noqa: E402


def test_heldout_fold():
    sp = pd.DataFrame(dict(cache_id=["a", "b", "c"], fold3_0=["heldout", "train", "train"],
                           fold3_1=["train", "heldout", "train"], fold3_2=["train", "train", "heldout"]))
    assert W.heldout_fold(sp, ["a", "b", "c"]) == {"a": 0, "b": 1, "c": 2}
    sp.loc[2, "fold3_2"] = "train"
    with pytest.raises(SystemExit):
        W.heldout_fold(sp, ["c"])


def test_dice_bool():
    a = np.zeros((4, 4), bool); a[:2] = True
    assert W.dice_bool(a, a) == 1.0 and W.dice_bool(a, ~a) == 0.0 and W.dice_bool(~np.ones((2,), bool), ~np.ones((2,), bool)) == 1.0


def test_claims():
    rng = np.random.default_rng(0)
    n = 300
    raw = rng.uniform(0.3, 0.7, n)
    df = pd.DataFrame(dict(split="train_oof", raw_dice=raw, largest_dice=raw, transfer_dice=raw + 0.06,
                           refit_dice=raw + 0.061, ST_dice=raw + 0.065))
    c = W.claims_from(df)
    assert c["R1"]["holds"] and c["R2"]["holds"] and c["T1"]["holds"] and c["T2"]["holds"]
    assert c["R3"]["route1"] and c["R3"]["holds"]
