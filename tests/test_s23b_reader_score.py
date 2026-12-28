import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import s23a_reader_export as A  # noqa: E402
import s23b_reader_score as B  # noqa: E402
from test_s23a_reader_export import _fake_cids  # noqa: E402


def test_right_choice_rule():
    r = pd.Series(dict(options_shown="ABC", opt_A=0.2, opt_B=0.7, opt_C=0.6))
    assert B.right_choice(r) == "B"
    r = pd.Series(dict(options_shown="AB", opt_A=0.3, opt_B=0.4, opt_C=0.9))   # C not shown
    assert B.right_choice(r) == "none"
    assert B.right_choice(pd.Series(dict(options_shown=np.nan, opt_A=0, opt_B=0, opt_C=0))) == "none"


def test_nearest_blob_and_distance():
    lab = np.full((20, 20, 20), -1); lab[5, 5, 5] = 0; lab[15, 15, 15] = 1
    assert B.nearest_blob(lab, (5, 5, 9), [0, 1]) == (0, 4.0)
    m = np.zeros((20, 20, 20), bool); m[10, 10, 10] = True
    assert B.dist_to_mask(m, (10, 13, 14)) == 5.0


def _build(tmp_path):
    rng = np.random.default_rng(0)
    sh = (40, 30, 24)
    X, Y, Z = np.ogrid[:sh[0], :sh[1], :sh[2]]
    cents = [(10, 12, 10), (28, 12, 12), (20, 20, 14)]
    for d in ("data", "cases", "s3k"):
        (tmp_path / d).mkdir()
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
            this.append(dict(cache_id=c, k=k, inter_vox=int((gt & (lab == k)).sum()), size_vox=int((lab == k).sum()), gt_vox=G))
            js.append(dict(split="train_oof", cache_id=c, k=k, score=[0.9, 0.6, 0.3][k], kept=k == 0))
        tab += this
        s3k.append(dict(split="train_oof", cache_id=c, B0_rad_subset="0"))
        o = {kk: 2 * this[i]["inter_vox"] / (this[i]["size_vox"] + G) for i, kk in enumerate("ABC")}
        q = n < 45
        best = max(o, key=lambda k: (o[k], -ord(k)))
        rows.append(dict(cache_id=c, queued=q, before=o["A"], click_after=0.8,
                         pick=(best if o[best] >= 0.5 else "none") if q else None, opt_A=o["A"], opt_B=o["B"], opt_C=o["C"]))
    pd.DataFrame(rows).to_csv(tmp_path / "pp.csv", index=False)
    pd.DataFrame(tab).to_csv(tmp_path / "s3k" / "train_oof_table.csv", index=False)
    pd.DataFrame(js).to_csv(tmp_path / "js.csv", index=False)
    pd.DataFrame(s3k).to_csv(tmp_path / "s3k" / "per_patient.csv", index=False)
    pd.DataFrame(dict(cache_id=[r["cache_id"] for r in rows], split="train")).to_csv(tmp_path / "splits.csv", index=False)
    (tmp_path / "sheet.pdf").write_bytes(b"%PDF")
    common = ["--cache_root", str(tmp_path / "data"), "--splits", str(tmp_path / "splits.csv"), "--s3k", str(tmp_path / "s3k"),
              "--cases", str(tmp_path / "cases")]
    A.main(common + ["--s15e", str(tmp_path / "pp.csv"), "--scores", str(tmp_path / "js.csv"),
                     "--tool", str(ROOT / "docs" / "reader_study" / "index.html"), "--sheet", str(tmp_path / "sheet.pdf"),
                     "--no_exclude", "--out", str(tmp_path / "s23a")])
    return common, cents


def test_score_end_to_end(tmp_path, monkeypatch):
    _fake_cids(monkeypatch)
    common, cents = _build(tmp_path)
    key = pd.read_csv(tmp_path / "s23a" / "key.csv")
    rows = []
    for r in key.itertuples():
        rc = B.right_choice(r)
        row = dict(reader="T", case=r.label, practice=int(r.role == "practice"), answer=rc, confidence="sure", no_tumour=0,
                   click_x="", click_y="", click_z="", active_s=10.0, wall_s=12.0, n_slices_seen=3, comment="")
        if rc == "none":                                        # click on the true tumour centre
            t = int(r.cache_id.split("_")[1]) % 4
            row.update(click_x=20, click_y=5, click_z=18) if t == 3 else row.update(
                dict(zip(("click_x", "click_y", "click_z"), cents[t])))
        rows.append(row)
    f = tmp_path / "answers.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    with open(f, "a") as h:
        h.write("#overall_comment,\n#study,x\n")
    B.main(common + ["--answers", str(f), "--key", str(tmp_path / "s23a" / "key.csv"), "--out", str(tmp_path / "s23b")])
    pc = pd.read_csv(tmp_path / "s23b" / "answers" / "per_case.csv")
    assert len(pc) == 25 and pc.choice_ok.all()
    clicked = pc[pc.answer == "none"]
    assert (clicked.click_dist_mm == 0).all() and clicked.click_in_tumour.all()
