"""Tests for scripts/make_nnunet_oof_splits.py."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_nnunet_oof_splits as M  # noqa: E402


def _setup(tmp):
    tr = [f"t{i:03d}" for i in range(50)]; va = [f"v{i}" for i in range(6)]; te = [f"x{i}" for i in range(4)]
    sp = pd.DataFrame(dict(cache_id=tr + va + te, split=["train"] * 50 + ["val"] * 6 + ["test"] * 4))
    sp.to_csv(tmp / "splits.csv", index=False)
    pd.DataFrame(dict(cache_id=tr, outer_fold=[i % 5 for i in range(50)])).to_csv(tmp / "folds.csv", index=False)
    d = tmp / "pre" / "Dataset501_MAMAMIA3ch"; d.mkdir(parents=True)
    (d / "splits_final.json").write_text(json.dumps([dict(train=tr, val=va)]))
    return ["--preprocessed", str(tmp / "pre"), "--folds", str(tmp / "folds.csv"), "--splits", str(tmp / "splits.csv")], d


def test_write_keeps_fold0_and_backs_up(tmp_path):
    args, d = _setup(tmp_path)
    M.main(["--write"] + args)
    s = json.loads((d / "splits_final.json").read_text())
    assert len(s) == 6 and len(s[0]["train"]) == 50 and len(s[0]["val"]) == 6
    held = [x for f in s[1:] for x in f["val"]]
    assert sorted(held) == sorted(s[0]["train"])                         # every training patient held out once
    for f in s[1:]:
        assert not set(f["train"]) & set(f["val"]) and len(f["train"]) == 40
        assert not any(c.startswith(("v", "x")) for c in f["train"] + f["val"])
    assert list(d.glob("splits_final.json.before_oof_*"))
    M.main(["--write"] + args)                                           # second run: nothing to do


def test_refuses_wrong_fold0(tmp_path):
    args, d = _setup(tmp_path)
    s = json.loads((d / "splits_final.json").read_text()); s[0]["val"] = s[0]["val"][:3]
    (d / "splits_final.json").write_text(json.dumps(s))
    with pytest.raises(SystemExit):
        M.main(["--check"] + args)
