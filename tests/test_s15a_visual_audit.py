import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s15a_visual_audit as V  # noqa: E402


def _ball(shape, c, r):
    g = np.indices(shape).transpose(1, 2, 3, 0)
    return ((g - np.asarray(c)) ** 2).sum(-1) <= r * r


def test_end_to_end(tmp_path, monkeypatch):
    shape = (60, 50, 40)
    gt = _ball(shape, (15, 25, 20), 5)
    lab = np.zeros(shape, np.int16)
    lab[_ball(shape, (15, 25, 20), 4)] = 1                    # tumour candidate (dropped)
    lab[_ball(shape, (45, 25, 20), 4)] = 2                    # kept false blob in the other half
    img = np.zeros((2,) + shape, np.float32); img[:, 2:58, 2:48, 2:38] = 1.0; img[1][lab > 0] += 3
    (tmp_path / "cases").mkdir(); np.savez(tmp_path / "cases" / "duke_001.npz", lab=lab)
    pd.DataFrame([dict(cache_id="duke_001", cause="dropped_by_jury"), dict(cache_id="x", cause="kept_but_poor")]).to_csv(
        tmp_path / "f.csv", index=False)
    (tmp_path / "s3k").mkdir()
    pd.DataFrame([dict(split="train_oof", cache_id="duke_001", B0_rad_subset="2")]).to_csv(tmp_path / "s3k" / "per_patient.csv", index=False)
    pd.DataFrame([dict(cache_id="duke_001", k=1, inter_vox=200, size_vox=257, seg_prob_mean=0.6, gt_vox=1),
                  dict(cache_id="duke_001", k=2, inter_vox=0, size_vox=257, seg_prob_mean=0.9, gt_vox=1)]
                 ).to_csv(tmp_path / "feat.csv", index=False)
    pd.DataFrame([dict(cache_id="duke_001", k=1, rad_elongation=0.9, rad_sphericity=0.9, cx=1),
                  dict(cache_id="duke_001", k=2, rad_elongation=0.9, rad_sphericity=0.9, cx=1)]
                 ).to_csv(tmp_path / "s3k" / "train_radiomics.csv", index=False)
    (tmp_path / "s5a").mkdir(); (tmp_path / "s5a" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    cache = types.ModuleType("cids.data.cache")
    cache.find_cache_root = lambda r: tmp_path
    cache.load_case = lambda p: (img, gt.astype(np.uint8))
    prov = types.ModuleType("cids.provenance")
    prov.require_cases = lambda sp, root, s: [("duke_001", tmp_path / "duke_001.npz")]
    for n, m in (("cids", types.ModuleType("cids")), ("cids.data", types.ModuleType("cids.data")),
                 ("cids.data.cache", cache), ("cids.provenance", prov)):
        monkeypatch.setitem(sys.modules, n, m)
    pd.DataFrame(dict(cache_id=["duke_001"])).to_csv(tmp_path / "sp.csv", index=False)
    out = tmp_path / "o"
    V.main(["--splits", str(tmp_path / "sp.csv"), "--s11a", str(tmp_path / "f.csv"), "--s3k", str(tmp_path / "s3k"),
            "--cases", str(tmp_path / "cases"), "--features", str(tmp_path / "feat.csv"), "--s5a", str(tmp_path / "s5a"), "--out", str(out)])
    d = pd.read_csv(out / "audit.csv")
    assert len(d) == 1 and d.suggested_category.iloc[0] == "other breast" and abs(d.dist_kept_tumour_mm.iloc[0] - 30) < 1
    assert (out / "contact_sheet.png").exists() and (out / "cases" / "duke_001.png").exists()
