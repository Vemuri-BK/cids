import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
import s16a_external_cache as X  # noqa: E402


def _nifti(path, arr, spacing=(0.5, 0.5, 2.0), lps=True):
    aff = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0]) if lps else np.diag(list(spacing) + [1.0])
    nib.save(nib.Nifti1Image(arr, aff), str(path))


def _make_case(raw, n):
    rng = np.random.default_rng(n)
    shp = (120, 100, 30)
    body = np.zeros(shp, np.uint16); body[10:110, 10:90, 2:28] = 100
    p0 = body + rng.integers(0, 10, shp).astype(np.uint16)
    p1 = p0.copy(); gt = np.zeros(shp, np.uint8)
    gt[40:60, 40:60, 10:20] = 1; p1[gt > 0] += 300
    d = raw / "tmp" / str(n); d.mkdir(parents=True)
    for k, a in (("P0", p0), ("P1", p1), ("GT", gt), ("Breast_mask", (body > 0).astype(np.uint8))):
        _nifti(d / f"{k}.nii.gz", a)
    with zipfile.ZipFile(raw / f"{n}.zip", "w") as z:
        for f in d.iterdir():
            z.write(f, f"{n}/{f.name}")
    return int(gt.sum()) * 0.5 * 0.5 * 2.0 / 1000


def test_unzip_convert_qc(tmp_path):
    import pandas as pd
    raw = tmp_path / "raw"; raw.mkdir()
    ml = [_make_case(raw, n) for n in (1, 2)]
    X.main(["unzip", "--raw", str(raw)])
    assert (raw / "unzipped" / "1" / "GT.nii.gz").exists()
    out = tmp_path / "cache"
    X.main(["convert", "--raw", str(raw), "--out", str(out)])
    m = pd.read_csv(out / "manifest.csv")
    assert list(m.cache_id) == ["yunnan_001", "yunnan_002"] and (m.status == "ok").all()
    assert (m.axcodes == "LPS").all() and abs(m.gt_ml_src.iloc[0] - ml[0]) < 1e-6
    assert m.vol_ratio.between(0.8, 1.25).all()
    d = np.load(out / "test" / "yunnan_001.npz")
    assert d["image"].shape[0] == 2 and d["image"].dtype == np.float16 and d["label"].dtype == np.uint8
    assert d["image"].shape[1:] == d["label"].shape[1:] == d["breast"].shape[1:]
    assert all(s >= p for s, p in zip(d["label"].shape[1:], X.PATCH_SIZE))
    assert 0.0 <= float(d["image"].min()) and float(d["image"].max()) <= 1.0
    X.main(["convert", "--raw", str(raw), "--out", str(out)])          # resumable: nothing redone
    X.main(["qc", "--out", str(out)])
    assert (out / "qc" / "yunnan_002.png").exists() and (out / "contact_sheet.png").exists()


def test_md5(tmp_path):
    f = tmp_path / "a.bin"; f.write_bytes(b"abc")
    assert X.md5(f) == "900150983cd24fb0d6963f7d28e17f72"


def test_convert_ambl_uses_recovered_geometry(tmp_path):
    import json
    import pandas as pd
    raw = tmp_path / "raw"; (raw / "unpacked" / "dce").mkdir(parents=True); (raw / "unpacked" / "sus_tum").mkdir()
    S, I, J = 30, 120, 100
    rng = np.random.default_rng(0)
    body = np.zeros((S, I, J), np.float32); body[2:28, 10:110, 10:90] = 100
    p0 = body + rng.integers(0, 10, (S, I, J))
    tum = np.zeros((S, I, J), np.uint8); tum[10:16, 40:60, 30:50] = 1          # malignant lesion
    sus = tum.copy(); sus[10:16, 80:95, 60:75] = 2                              # + a benign lesion
    p1 = p0.copy(); p1[sus > 0] += 300
    eye = np.eye(4)                                                             # the broken AMBL header
    for k, arr in (("acq0", p0), ("acq1", p1)):
        nib.save(nib.Nifti1Image(arr, eye), str(raw / "unpacked" / "dce" / f"777sh_dce_{k}.nii.gz"))
    nib.save(nib.Nifti1Image(tum, eye), str(raw / "unpacked" / "sus_tum" / "sh_777_tum.nii.gz"))
    nib.save(nib.Nifti1Image(sus, eye), str(raw / "unpacked" / "sus_tum" / "sh_777_sus.nii.gz"))
    pd.DataFrame([dict(pid="sh_777", n_tum=1, n_sus=2, n_bng=1, test=1, her2=1, tcpid="AMBL-1")]).to_csv(
        raw / "BreastDCEDL_AMBL_paitents.csv", index=False)
    A = np.zeros((4, 4)); A[3, 3] = 1
    A[:3, 0] = [0, 0, -2.0]; A[:3, 1] = [0, -0.66, 0]; A[:3, 2] = [-0.66, 0, 0]  # slice axis = S/I, true spacing
    (raw / "geometry").mkdir()
    pd.DataFrame([dict(pid="sh_777", tcpid="AMBL-1", status="ok", affine_ras=json.dumps(A.tolist()))]).to_csv(
        raw / "geometry" / "geometry.csv", index=False)
    out = tmp_path / "cache"
    X.main(["convert_ambl", "--raw", str(raw), "--out", str(out)])
    m = pd.read_csv(out / "manifest.csv")
    r = m.iloc[0]
    assert r.status == "ok" and r.cache_id == "ambl_777" and r.n_bng == 1
    true_ml = 6 * 20 * 20 * 2.0 * 0.66 * 0.66 / 1000
    assert abs(r.gt_ml_src - true_ml) < 1e-6 and 0.8 < r.vol_ratio < 1.25
    assert r.sus_labels_src == 2 and r.sus_labels_cache == 2
    d = np.load(out / "test" / "ambl_777.npz")
    assert set(np.unique(d["sus"])) == {0, 1, 2} and d["label"].max() == 1
    # the slice axis (2 mm) must now be superior-inferior: tumour extent along z ~ 12 mm at 1 mm
    zext = np.where(d["label"][0].any(axis=(0, 1)))[0]
    assert 10 <= len(zext) <= 14
