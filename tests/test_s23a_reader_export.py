import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
import s23a_reader_export as R  # noqa: E402


def per_table(n=60, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"duke_{i:03d}" for i in range(n)]
    queued = [i < 45 for i in range(n)]
    picks = [["A", "B", "C", "none"][i % 4] if q else None for i, q in enumerate(queued)]
    o = rng.uniform(0, 1, (n, 3))
    return pd.DataFrame(dict(queued=queued, pick=picks, opt_A=o[:, 0], opt_B=o[:, 1], opt_C=o[:, 2],
                             before=o[:, 0], click_after=0.8), index=pd.Index(ids, name="cache_id"))


def test_select_counts_exclude_and_determinism():
    per = per_table()
    excl = ["duke_000", "duke_001", "duke_046"]
    s1, s2 = R.select(per, excl), R.select(per, excl)
    assert s1.equals(s2)
    study = s1[s1.role == "study"]
    assert study.group.value_counts().to_dict() == dict(R.GROUPS)
    assert len(s1) == 26 and s1.cache_id.is_unique
    assert not set(excl) & set(s1.cache_id)
    assert list(s1.label) == ["practice"] + [f"case{i:02d}" for i in range(1, 26)]
    assert s1.iloc[0].group == "false_alarm"
    # groups follow the S15E answers
    g = s1.set_index("cache_id")
    for c, r in g.iterrows():
        p = per.loc[c]
        if r.group == "unflagged":
            assert not p.queued
        else:
            assert p.queued and {"wrong_blob": ("B", "C"), "false_alarm": ("A",), "finder_missed": ("none",)}[r.group].count(p.pick)


def test_finder_missed_prefers_true_misses():
    per = per_table()
    nn = per[per.pick == "none"].index
    per.loc[nn[:5], ["opt_A", "opt_B", "opt_C"]] = 0.0
    per.loc[nn[5:], ["opt_A"]] = 0.4
    s = R.select(per)
    assert set(s[s.group == "finder_missed"].cache_id) == set(nn[:5])


def test_select_fails_loudly_when_short():
    per = per_table()
    with pytest.raises(SystemExit):
        R.select(per, exclude=list(per[per.pick.isin(["B", "C"])].index[8:]))   # leaves 8 < 9


def test_rle_roundtrip_and_display_mapping():
    rng = np.random.default_rng(1)
    m = rng.uniform(size=(37, 23)) > 0.7
    assert np.array_equal(R.unrle(R.rle(m), m.shape), m)
    assert R.rle(np.zeros((4, 4), bool)) == []
    vol = np.zeros((50, 40, 10), bool)
    vol[12, 30, 4] = True
    x0, x1, y0, y1 = 5, 45, 3, 38
    disp = R.to_display(vol[x0:x1, y0:y1, 4])
    row, col = np.argwhere(disp)[0]
    assert R.display_to_voxel(col, row, 4, x0, y1) == (12, 30, 4)


def test_option_masks():
    lab = np.full((10, 10, 10), -1)
    lab[1, 1, 1] = 0; lab[2, 2, 2] = 3; lab[3, 3, 3] = 5; lab[4, 4, 4] = 7
    m = R.option_masks(lab, kept=[0, 3], rejected_sorted=[7, 5])
    assert set(m) == {"A", "B", "C"}
    assert m["A"].sum() == 2 and m["B"][4, 4, 4] and m["C"][3, 3, 3]
    assert set(R.option_masks(lab, [0], [])) == {"A"}


def _fake_cids(monkeypatch):
    cids = types.ModuleType("cids"); data = types.ModuleType("cids.data"); cache = types.ModuleType("cids.data.cache")
    prov = types.ModuleType("cids.provenance")
    cache.find_cache_root = lambda p: p
    cache.load_case = lambda path: (np.load(path)["img"], np.load(path)["gt"])
    prov.require_cases = lambda df, root, split: [(c, f"{root}/{c}.npz") for c in df[df.split == split].cache_id]
    for k, v in {"cids": cids, "cids.data": data, "cids.data.cache": cache, "cids.provenance": prov}.items():
        monkeypatch.setitem(sys.modules, k, v)


def test_end_to_end_package_has_no_ids_or_expert(tmp_path, monkeypatch):
    _fake_cids(monkeypatch)
    rng = np.random.default_rng(0)
    sh = (40, 30, 24)
    X, Y, Z = np.ogrid[:sh[0], :sh[1], :sh[2]]
    cents = [(10, 12, 10), (28, 12, 12), (20, 20, 14)]
    (tmp_path / "data").mkdir(); (tmp_path / "cases").mkdir(); (tmp_path / "s3k").mkdir()
    rows, tab, js, s3k = [], [], [], []
    for n in range(60):
        c = f"duke_{n:03d}"
        img = np.zeros((2,) + sh, np.float32)
        img[0, 3:37, 3:27, 2:22] = rng.normal(100, 5, (34, 24, 20)); img[1] = img[0]
        lab = np.full(sh, -1, np.int16)
        for k, (x, y, z) in enumerate(cents):
            m = (X - x) ** 2 + (Y - y) ** 2 + (Z - z) ** 2 <= (2 + k) ** 2
            lab[m] = k; img[1][m] += 50
        t = n % 4
        x, y, z = cents[t] if t < 3 else (20, 5, 18)
        gt = (X - x) ** 2 + (Y - y) ** 2 + (Z - z) ** 2 <= (2 + min(t, 2)) ** 2
        np.savez(tmp_path / "data" / f"{c}.npz", img=img, gt=gt); np.savez(tmp_path / "cases" / f"{c}.npz", lab=lab)
        G = int(gt.sum()); this = []
        for k in range(3):
            this.append(dict(cache_id=c, k=k, inter_vox=int((gt & (lab == k)).sum()), size_vox=int((lab == k).sum()),
                             gt_vox=G))
            js.append(dict(split="train_oof", cache_id=c, k=k, score=[0.9, 0.6, 0.3][k], kept=k == 0))
        tab += this
        s3k.append(dict(split="train_oof", cache_id=c, B0_rad_subset="0"))
        o = {kk: 2 * this[i]["inter_vox"] / (this[i]["size_vox"] + G) for i, kk in enumerate("ABC")}
        q = n < 45
        best = max(o, key=lambda k: (o[k], -ord(k)))
        rows.append(dict(cache_id=c, queued=q, before=o["A"], click_after=0.8,
                         pick=(best if o[best] >= 0.5 else "none") if q else None,
                         opt_A=o["A"], opt_B=o["B"], opt_C=o["C"]))
    pd.DataFrame(rows).to_csv(tmp_path / "pp.csv", index=False)
    pd.DataFrame(tab).to_csv(tmp_path / "s3k" / "train_oof_table.csv", index=False)
    pd.DataFrame(js).to_csv(tmp_path / "js.csv", index=False)
    pd.DataFrame(s3k).to_csv(tmp_path / "s3k" / "per_patient.csv", index=False)
    pd.DataFrame(dict(cache_id=[r["cache_id"] for r in rows], split="train")).to_csv(tmp_path / "splits.csv", index=False)
    sheet = tmp_path / "How_to_take_part.pdf"; sheet.write_bytes(b"%PDF-1.4 test")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):                       # exclusion list is required
        R.main(["--out", str(out)])
    R.main(["--cache_root", str(tmp_path / "data"), "--splits", str(tmp_path / "splits.csv"), "--s15e", str(tmp_path / "pp.csv"),
            "--scores", str(tmp_path / "js.csv"), "--s3k", str(tmp_path / "s3k"), "--cases", str(tmp_path / "cases"),
            "--tool", str(ROOT / "docs" / "reader_study" / "index.html"), "--sheet", str(sheet),
            "--exclude", "duke_002", "--out", str(out)])
    key = pd.read_csv(out / "key.csv")
    assert len(key) == 26 and "duke_002" not in set(key.cache_id)
    with zipfile.ZipFile(out / "reader_package.zip") as z:
        names = z.namelist()
        assert all(n.startswith(R.PKG + "/") for n in names)
        assert f"{R.PKG}/index.html" in names and f"{R.PKG}/How_to_take_part.pdf" in names
        assert not any("key" in n or "duke" in n for n in names)
        text = "".join(z.read(n).decode(errors="ignore") for n in names if n.endswith((".js", ".html")))
        assert "duke_" not in text
        assert sum(n.endswith(".jpg") for n in names) > 0
        assert any("/pre_" in n for n in names) and any("/post_" in n for n in names)
        assert not any("/sub_" in n for n in names)
    pkg = out / R.PKG
    case = (pkg / "data" / "case01.js").read_text()
    assert '"outlines"' in case and '"x0"' in case


def test_subtraction_window_negatives_black():
    body = np.ones((4, 4, 2), bool)
    v = np.linspace(-50, 100, 32).reshape(4, 4, 2)
    u = R.window_u8(v, body, floor0=True)
    assert u[v <= 0].max() == 0 and u.max() >= 250
