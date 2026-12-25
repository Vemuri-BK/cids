import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s15d_side_hint as H  # noqa: E402


def test_side_of_and_hint():
    body = np.zeros((100, 40, 10), bool); body[10:90, 5:35, :] = True        # midline x = 49.5
    assert H.side_of(body, 20, 5)[0] == -1 and H.side_of(body, 80, 5)[0] == 1
    c = pd.DataFrame(dict(side=[-1, 1, 1], seg_prob_mean=[0.9, 0.6, 0.8]), index=[1, 2, 3])
    assert H.apply_hint([1], c, 1) == ([3], "fallback_best_prob")
    assert H.apply_hint([1, 2], c, 1) == ([2], "dropped_other_side")
    assert H.apply_hint([2], c, 1) == ([2], "unchanged")
    assert H.apply_hint([1], c, 0) == ([1], "no_hint")
    assert H.apply_hint([2], c[c.side == 1], -1) == ([2], "no_candidate_on_side")


def test_end_to_end(tmp_path, monkeypatch):
    shp = (100, 40, 10)
    img = np.zeros((2,) + shp, np.float32); img[:, 10:90, 5:35, :] = 1.0
    lab = np.zeros(shp, np.uint8); lab[70:80, 15:25, 3:7] = 1                     # tumour right of midline
    cache = types.ModuleType("cids.data.cache")
    cache.find_cache_root = lambda r: tmp_path
    cache.load_case = lambda p: (img, lab)
    prov = types.ModuleType("cids.provenance")
    prov.require_cases = lambda sp, root, s: [(c, tmp_path / f"{c}.npz") for c in ("duke_001", "duke_002", "ispy2_1", "duke_009")]
    for n, m in (("cids", types.ModuleType("cids")), ("cids.data", types.ModuleType("cids.data")),
                 ("cids.data.cache", cache), ("cids.provenance", prov)):
        monkeypatch.setitem(sys.modules, n, m)
    feats, rad, pp = [], [], []
    # duke_001: jury kept the wrong-side blob 1 (fail); hint keeps blob 2 (tumour)
    # duke_002: jury correct (blob 2), hint unchanged; ispy2_1: one-breast image, untouched
    for cid, kept in (("duke_001", "1"), ("duke_002", "2"), ("ispy2_1", "1")):
        for k, cx, inter in ((1, 25, 0), (2, 75, 380)):
            feats.append(dict(cache_id=cid, k=k, size_vox=400, inter_vox=inter, gt_vox=400, seg_prob_mean=0.9 if k == 1 else 0.7))
            rad.append(dict(cache_id=cid, k=k, cx=cx, cy=20, cz=5))
        g = pd.DataFrame([f for f in feats if f["cache_id"] == cid]).set_index("k")
        pp.append(dict(split="train_oof", cache_id=cid, B0_rad_subset=kept, B0_rad_dice=H.NB.dice(g, [int(kept)])))
    pd.DataFrame(feats).to_csv(tmp_path / "f.csv", index=False)
    pd.DataFrame(rad).to_csv(tmp_path / "r.csv", index=False)
    vf = pd.DataFrame([dict(feats[0], cache_id="duke_009")]); vf.to_csv(tmp_path / "vf.csv", index=False)
    pd.DataFrame([dict(rad[0], cache_id="duke_009")]).to_csv(tmp_path / "vr.csv", index=False)
    pp.append(dict(split="val", cache_id="duke_009", B0_rad_subset="1", B0_rad_dice=0.0))
    pd.DataFrame(pp).to_csv(tmp_path / "pp.csv", index=False)
    clin = pd.DataFrame(dict(patient_id=["DUKE_001", "DUKE_002", "ISPY2_1", "DUKE_009"], dataset=["DUKE", "DUKE", "ISPY2", "DUKE"],
                             bilateral_mri=[1, 1, 0, 1], bilateral_breast_cancer=[0, 0, 0, 0]))
    clin.to_excel(tmp_path / "c.xlsx", sheet_name="dataset_info", index=False)
    pd.DataFrame(dict(cache_id=["x"])).to_csv(tmp_path / "sp.csv", index=False)
    out = tmp_path / "o"
    H.main(["--splits", str(tmp_path / "sp.csv"), "--clinical", str(tmp_path / "c.xlsx"), "--s3k", str(tmp_path / "pp.csv"),
            "--train", str(tmp_path / "f.csv"), "--train_rad", str(tmp_path / "r.csv"), "--val", str(tmp_path / "vf.csv"),
            "--val_rad", str(tmp_path / "vr.csv"), "--s11a", str(tmp_path / "none.csv"), "--out", str(out)])
    P = pd.read_csv(out / "per_patient.csv").set_index("cache_id")
    assert P.loc["duke_001", "action"] == "fallback_best_prob" and P.loc["duke_001", "dice_hint"] > 0.9
    assert P.loc["duke_002", "action"] == "unchanged" and P.loc["ispy2_1", "action"] == "one_breast_image"
    assert P.loc["ispy2_1", "dice_hint"] == P.loc["ispy2_1", "dice_jury"]
    chk = json.loads((out / "decision_rule_check.json").read_text())
    assert chk["fail01"] == [1, 0] and chk["c1"]
