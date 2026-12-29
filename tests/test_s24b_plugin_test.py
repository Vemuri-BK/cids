import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import s24a_mama_test as T  # noqa: E402
import s24b_plugin_test as U  # noqa: E402
import test_s24a_mama_test as TA  # noqa: E402
from test_s24a_mama_test import FakeArm  # noqa: E402,F401  (pickled b0_rad refers to it)


def _plugin_world(tmp, n=20):
    out24, args24, n = TA._world(tmp, n=n)
    T.main(args24)                                       # S24A finished (done.json, frozen Self-Check)
    O = tmp / "outputs"
    out = tmp / "s24b"
    name = "nnunet1000"
    (out / "cases" / name).mkdir(parents=True)
    shutil.copy(O / "s3o_final/test/test_table.csv", out / f"{name}_table.csv")
    raw = []
    for f in sorted((O / "s3f_jury_masks/s3f_jury/cases").glob("*.npz")):
        cid = f.stem
        lab = np.load(f)["lab"]
        np.savez(out / "cases" / name / f"{cid}.npz", lab=lab)
        np.savez(out / "cases" / name / f"{cid}_prob.npz", prob=((lab > 0) * 255).astype(np.uint8))
        gt = np.load(tmp / "cache" / "val" / f"{cid}.npz")["label"] > 0
        raw.append(dict(cache_id=cid, raw_dice=TA._dice(lab > 0, gt)))
    pd.DataFrame(raw).to_csv(out / f"{name}_raw.csv", index=False)
    args = ["--step", "test", "--names", name, "--outputs", str(O), "--s24a", str(out24), "--cache_root", str(tmp / "cache"),
            "--splits", str(tmp / "splits.csv"), "--expect_n", str(n), "--workers", "2", "--threads", "1", "--out", str(out)]
    return out, out24, args


def test_plugin_end_to_end(tmp_path):
    out, out24, args = _plugin_world(tmp_path)
    U.main(args)
    tab = pd.read_csv(out / "plugin_table.csv")
    allp = tab[tab.group == "all"]
    assert set(allp.segmenter) == {"SegResNet", "nnU-Net"}
    # the fake 'nnU-Net' uses SegResNet's own candidates, so both juries must give the S24A numbers
    p24 = pd.read_csv(out24 / "per_patient.csv")
    nn = allp[allp.segmenter == "nnU-Net"].set_index("arm")
    assert nn.loc["independent", "dice"] == pytest.approx(p24.independent.mean())
    assert nn.loc["relational", "dice"] == pytest.approx(p24.relational.mean())
    assert nn.loc["raw", "dice"] == pytest.approx(p24.raw.mean())
    assert nn.loc["independent", "diff_vs_raw"] == pytest.approx(p24.independent.mean() - p24.raw.mean())
    cap = pd.read_csv(out / "self_check_capture.csv")
    assert set(cap.jury) == {"Independent", "Relational"} and (cap.referred == 2).all()
    with pytest.raises(SystemExit):
        U.main(args)                                     # evaluated once


def test_plugin_refuses_changed_frozen_model(tmp_path):
    out, out24, args = _plugin_world(tmp_path)
    f = out24 / "frozen" / "indep_self_check.pkl"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(SystemExit):
        U.main(args)


def test_plugin_refuses_without_candidates(tmp_path):
    out, out24, args = _plugin_world(tmp_path)
    (out / "nnunet1000_table.csv").unlink()
    with pytest.raises(SystemExit):
        U.main(args)
