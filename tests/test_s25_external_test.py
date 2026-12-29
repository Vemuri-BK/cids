import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import s24a_mama_test as T  # noqa: E402
import s25_external_test as X  # noqa: E402
import test_s24a_mama_test as TA  # noqa: E402
from test_s24a_mama_test import FakeArm  # noqa: E402,F401  (pickled b0_rad refers to it)


def _blob(sh, c, r):
    z = np.zeros(sh, bool)
    z[c[0] - r:c[0] + r, c[1] - r:c[1] + r, c[2] - r:c[2] + r] = True
    return z


def _external_world(tmp, n=14, n_benign=3, seed=1):
    out24, args24, _ = TA._world(tmp, n=20)
    T.main(args24)
    O = tmp / "outputs"
    rng = np.random.default_rng(seed)
    cache = tmp / "ext_cache"; cache.mkdir()
    sh = (28, 28, 28)
    preds = {}
    for i in range(n):
        cid = f"ext_{i:03d}"
        gt = _blob(sh, (8, 8, 8), 3) if i >= n_benign else np.zeros(sh, bool)
        prob = np.zeros(sh, np.float32)
        if i % 3 != 1:
            prob[_blob(sh, (8, 8, 9), 3)] = 0.9            # on the tumour
        if i % 2 == 0:
            prob[_blob(sh, (20, 20, 20), 3)] = rng.uniform(0.6, 0.99)  # a false blob
        img = rng.uniform(size=(2,) + sh).astype(np.float16)
        np.savez(cache / f"{cid}.npz", image=img, label=gt.astype(np.uint8)[None])
        preds[cid] = prob
    a = ["--set", "yunnan", "--cache", str(cache), "--outputs", str(O), "--s24a", str(out24), "--out", str(tmp / "s25"),
         "--workers", "2", "--threads", "1", "--nnunet_ext", str(tmp / "nnext")]
    X.main(a + ["--step", "prepare"])
    root = tmp / "s25" / "yunnan"
    for sub, maps in (("pred_segresnet/test_pred", None), *[(f"pred_swin/fold{F}/test_pred", F) for F in range(3)]):
        d = root / sub; d.mkdir(parents=True, exist_ok=True)
        for cid, p in preds.items():
            q = np.clip(p + (0 if maps is None else rng.normal(0, 0.01, p.shape)), 0, 1)
            np.savez(d / f"{cid}.npz", prob=np.round(q * 255).astype(np.uint8), mask=(q > 0.5).astype(np.uint8))
    X.main(a + ["--step", "candidates", "--name", "segresnet"])
    X.main(a + ["--step", "swin_ensemble"])
    X.main(a + ["--step", "candidates", "--name", "swin3"])
    oc = pd.read_csv(root / "clicks.csv").set_index("cache_id")
    (root / "nni_masks").mkdir(exist_ok=True)
    rows = []
    for cid in oc.index[oc.route == "nni"]:
        gt = np.load(cache / f"{cid}.npz")["label"][0] > 0
        mk = _blob(sh, (8, 8, 8), 2)
        np.savez_compressed(root / "nni_masks" / f"{cid}.npz", mask=mk.astype(np.uint8))
        rows.append(dict(cache_id=cid, dice=TA._dice(mk, gt), seconds=0.1))
    pd.DataFrame(rows, columns=["cache_id", "dice", "seconds"]).to_csv(root / "nni_clicks.csv", index=False)
    return root, a, n, n_benign


def test_external_end_to_end_once(tmp_path):
    root, a, n, nb = _external_world(tmp_path)
    assert (tmp_path / "nnext" / "yunnan" / "imagesTs" / "ext_000_0002.nii.gz").exists()
    sp = pd.read_csv(root / "splits_yunnan.csv")
    assert len(sp) == n and (sp.split == "test").all() and (sp.official == "val").all()
    oc = pd.read_csv(root / "clicks.csv")
    assert int((oc.route == "none").sum()) == nb
    X.main(a + ["--step", "test", "--names", "swin3"])
    e = json.loads((root / "endpoints.json").read_text())
    assert e["data"]["patients_scored"] == n - nb and e["data"]["patients_total"] == n
    per = pd.read_csv(root / "per_patient.csv")
    assert len(per) == n - nb
    assert e["E1"]["diff"] == pytest.approx((per.relational - per.raw).mean())
    assert e["E2"]["queued"] == int(round(0.1 * (n - nb)))
    ben = pd.read_csv(root / "benign_only.csv")
    assert (ben.benign_patients == nb).all()
    plug = pd.read_csv(root / "plugin_table.csv")
    assert set(plug.segmenter) == {"SwinUNETR (3-fold ensemble)"} and (plug.n == n - nb).all()
    with pytest.raises(SystemExit):
        X.main(a + ["--step", "test", "--names", "swin3"])


def test_external_needs_nni(tmp_path):
    root, a, n, nb = _external_world(tmp_path)
    oc = pd.read_csv(root / "clicks.csv")
    if (oc.route == "nni").any():
        (root / "nni_clicks.csv").unlink()
        with pytest.raises(SystemExit):
            X.main(a + ["--step", "test", "--names", ""])
