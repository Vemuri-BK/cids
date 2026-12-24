import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11h_click_robustness as H  # noqa: E402


def _ball(shape, c, r):
    g = np.indices(shape).transpose(1, 2, 3, 0)
    return ((g - np.asarray(c)) ** 2).sum(-1) <= r * r


def test_make_click_variants():
    gt = _ball((40, 40, 40), (20, 20, 20), 8)
    p0 = (20, 20, 20)
    rng = np.random.default_rng(0)
    assert H.make_click("deep", gt, p0, rng) == p0
    for _ in range(20):
        assert gt[H.make_click("interior", gt, p0, rng)]
        b = H.make_click("boundary", gt, p0, rng)
        x, y, z = b
        assert gt[b] and not gt[x - 1:x + 2, y - 1:y + 2, z - 1:z + 2].all()     # on the surface
        for r in (2, 5, 10):
            p = H.make_click(f"off{r}", gt, p0, rng)
            assert abs(np.linalg.norm(np.subtract(p, p0)) - r) <= 0.9


def test_click_row_and_nearest():
    gt = _ball((30, 30, 30), (10, 10, 10), 4)
    lab = np.zeros(gt.shape, np.int16)
    lab[_ball(gt.shape, (10, 10, 10), 4)] = 1
    lab[_ball(gt.shape, (24, 24, 24), 3)] = 2
    r = H.click_row(lab, gt, (10, 10, 10))
    assert r["cn_dist_mm"] == 0 and r["cn_dice"] == 1.0 and r["cn_touch"] == 1 and r["inside"] == 1
    r = H.click_row(lab, gt, (20, 20, 20))                       # nearer blob 2 (false)
    assert r["cn_dist_mm"] > 0 and r["cn_touch"] == 0 and r["cn_dice"] == 0.0


def test_analyse(tmp_path):
    ids = [f"p{i:02d}" for i in range(20)]
    s3v, s5a, nni, q, ck = [], [], [], [], []
    for i, c in enumerate(ids):
        fail = i < 6
        s3v.append(dict(split="train_oof", cache_id=c, click="deep", B_dice=0.0 if fail else 0.8, B_ml=1.0))
        s5a += [dict(split="train_oof", cache_id=c, mask="auto", volume_ml=1.0, diameter_mm=8.0 if fail else 30.0,
                     n_lesions=1),
                dict(split="train_oof", cache_id=c, mask="expert", volume_ml=10.0, diameter_mm=30.0, n_lesions=1)]
        if i == 0:
            nni.append(dict(split="train_oof", cache_id=c, mask="nni_post1", dice=0.7, volume_ml=9.0,
                            diameter_mm=29.0))
        q.append(dict(cache_id=c, current=int(i < 3), D=int(i < 5), dual_max=int(i < 4)))
        for v in H.VARIANTS:
            for rep in range(1 if v == "deep" else H.REPEATS):
                far = (i == 0) or (v == "off10" and i == 1)          # p00 always nnI; p01 nnI at 10 mm
                ck.append(dict(cache_id=c, variant=v, rep=rep, cn_dist_mm=9.0 if far else 0.0, cn_dice=0.85,
                               cn_ml=9.8, cn_diam=30.0, cn_touch=1))
    for n, r in (("s3v", s3v), ("s5a", s5a), ("nni", nni), ("q", q)):
        pd.DataFrame(r).to_csv(tmp_path / f"{n}.csv", index=False)
    out = tmp_path / "o"; out.mkdir()
    pd.DataFrame(ck).to_csv(out / "clicks.csv", index=False)
    (out / "decision_rule.json").write_text("{}")
    H.main(["--step", "analyse", "--s3v", str(tmp_path / "s3v.csv"), "--s5a", str(tmp_path / "s5a.csv"),
            "--s5m", str(tmp_path / "nni.csv"), "--queues", str(tmp_path / "q.csv"), "--out", str(out)])
    s = pd.read_csv(out / "summary.csv").set_index(["queue", "variant", "nni_bound"])
    assert s.loc[("current", "deep", "pessimistic"), "fail01"] == 3              # 3 fixed of 6
    assert s.loc[("current", "off5", "pessimistic"), "fail01"] == 4              # p00 not fixed without nnI
    assert s.loc[("current", "off5", "optimistic"), "fail01"] == 3
    assert s.loc[("current", "off10", "pessimistic"), "fail01"] == 5
    v = json.loads((out / "verdict.json").read_text())
    assert v["R1_holds"] and v["R2_holds"] and v["needs_gpu_patients"] == 2


def test_clicks_step_parity_and_resume(tmp_path, monkeypatch):
    import types
    shape = (30, 30, 30)
    gt = _ball(shape, (12, 12, 12), 5)
    lab = np.zeros(shape, np.int16)
    lab[_ball(shape, (12, 12, 12), 4)] = 1
    lab[_ball(shape, (25, 25, 25), 3)] = 2
    cases, s3v, q = {}, [], []
    (tmp_path / "cases").mkdir()
    for i in range(7):
        c = f"p{i}"
        np.savez(tmp_path / "cases" / f"{c}.npz", lab=lab)
        cases[c] = tmp_path / f"{c}.img"
        s3v.append(dict(split="train_oof", cache_id=c, click="deep", click_xyz="[12, 12, 12]",
                        Cn_dice=H.dice(lab == 1, gt)))
        q.append(dict(cache_id=c, current=1, D=0, dual_max=0))
    pd.DataFrame(s3v).to_csv(tmp_path / "s3v.csv", index=False)
    pd.DataFrame(q).to_csv(tmp_path / "q.csv", index=False)
    pd.DataFrame(dict(cache_id=list(cases), split="train", official="train")).to_csv(tmp_path / "sp.csv",
                                                                                     index=False)
    calls = []
    cache = types.ModuleType("cids.data.cache")
    cache.find_cache_root = lambda r: tmp_path
    cache.load_case = lambda p: (calls.append(p), (None, gt.astype(np.uint8)))[1]
    prov = types.ModuleType("cids.provenance")
    prov.require_cases = lambda sp, root, split: list(cases.items())
    for name, mod in (("cids", types.ModuleType("cids")), ("cids.data", types.ModuleType("cids.data")),
                      ("cids.data.cache", cache), ("cids.provenance", prov)):
        monkeypatch.setitem(sys.modules, name, mod)
    out = tmp_path / "o"
    args = ["--step", "clicks", "--s3v", str(tmp_path / "s3v.csv"), "--queues", str(tmp_path / "q.csv"),
            "--splits", str(tmp_path / "sp.csv"), "--train_cases", str(tmp_path / "cases"), "--out", str(out)]
    out.mkdir()
    first = pd.DataFrame([dict(cache_id="p0", variant="deep", rep=0, click_xyz="[12, 12, 12]", inside=1, cn_k=1,
                               cn_dist_mm=0.0, cn_dice=0.5, cn_ml=0.2, cn_diam=9.0, cn_touch=1)])
    first.to_csv(out / "clicks.partial.csv", index=False)
    H.main(args)
    ck = pd.read_csv(out / "clicks.csv")
    assert len(calls) == 6 and not (out / "clicks.partial.csv").exists()     # p0 resumed, not reloaded
    assert len(ck[ck.cache_id == "p1"]) == 1 + 5 * (len(H.VARIANTS) - 1)
    d = ck[(ck.variant == "deep") & (ck.cache_id == "p1")].iloc[0]
    assert d.cn_k == 1 and d.cn_dist_mm == 0 and d.cn_touch == 1
