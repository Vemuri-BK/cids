import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11h2_moved_clicks_nni as P  # noqa: E402
import s11h_click_robustness as H  # noqa: E402


def _tables():
    ids = ["a", "b", "c"]
    t = pd.DataFrame(dict(B_dice=[0.0, 0.8, 0.05], A_diam=[10.0, 30.0, 12.0], X_diam=[30.0, 30.0, 60.0],
                          nni_dice=[0.7, np.nan, 0.6], nni_diam=[29.0, np.nan, 58.0]), index=ids)
    q = pd.DataFrame({k: [1, 0, 1] for k in H.QUEUES}, index=ids)
    rows = []
    for cid, dist_deep in (("a", 9.0), ("b", 0.0), ("c", 0.0)):
        for v in H.VARIANTS:
            for r in range(1 if v == "deep" else H.REPEATS):
                d = dist_deep if v == "deep" else (20.0 if cid in ("a", "c") else 0.0)   # moved clicks miss blobs
                rows.append(dict(cache_id=cid, variant=v, rep=r, cn_dist_mm=d, cn_dice=0.75, cn_diam=31.0, cn_touch=1,
                                 click_xyz=json.dumps([1, 2, 3])))
    ck = pd.DataFrame(rows)
    nm = pd.DataFrame([dict(cache_id=c, variant=v, rep=r, nni_dice=0.65 if c == "a" else 0.02, nni_diam=28.0)
                       for c in ("a", "c") for v in H.VARIANTS if v != "deep" for r in range(H.REPEATS)])
    return t, q, ck, nm


def test_evaluate_real_uses_real_nni_for_moved_clicks():
    t, q, ck, nm = _tables()
    deep = H.deep_rescue(t, ck)
    r = P.evaluate_real(t, q, ck, deep, nm, "D", "off5", 0)
    # a: real nni 0.65; b: not in queue (0.8); c: real nni 0.02 (worse than auto 0.05)
    assert r["fail01"] == 1 and r["n_nni"] == 2 and r["n_cn"] == 0
    assert r["mean_dice"] == pytest.approx((0.65 + 0.8 + 0.02) / 3)
    d = P.evaluate_real(t, q, ck, deep, nm, "D", "deep", 0)     # deep: a via saved nni (dist 9 > 5), c via Cn
    assert d["mean_dice"] == pytest.approx((0.7 + 0.8 + 0.75) / 3)


def test_missing_real_result_stops():
    t, q, ck, nm = _tables()
    with pytest.raises(SystemExit):
        P.evaluate_real(t, q, ck, H.deep_rescue(t, ck), nm[nm.cache_id != "c"], "D", "off2", 0)


def test_summarise_rules():
    t, q, ck, nm = _tables()
    s, ver = P.summarise(t, q, ck, H.deep_rescue(t, ck), nm)
    assert set(s.variant) == set(H.VARIANTS) and "R1_holds" in ver and ver["R2_holds"]


def test_step_nni_resumable(tmp_path, monkeypatch):
    t, q, ck, nm = _tables()
    out = tmp_path / "s11h"; out.mkdir()
    ck.to_csv(out / "clicks.csv", index=False)
    need = ck[(ck.variant != "deep") & ck.cache_id.isin(["a", "c"])][["cache_id", "variant", "rep"]]
    need.to_csv(out / "needs_gpu.csv", index=False)
    (tmp_path / "s5a").mkdir(); (tmp_path / "s5a" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    gt = np.zeros((8, 8, 8), bool); gt[2:5, 2:5, 2:5] = True
    img = np.ones((2, 8, 8, 8), np.float32)
    cache = types.ModuleType("cids.data.cache"); cache.find_cache_root = lambda r: tmp_path
    cache.load_case = lambda p: (img, gt.astype(np.uint8))
    prov = types.ModuleType("cids.provenance"); prov.require_cases = lambda sp, root, s: [("a", "pa"), ("c", "pc")]
    for n, m in (("cids", types.ModuleType("cids")), ("cids.data", types.ModuleType("cids.data")),
                 ("cids.data.cache", cache), ("cids.provenance", prov)):
        monkeypatch.setitem(sys.modules, n, m)
    pd.DataFrame(dict(cache_id=["a"])).to_csv(tmp_path / "sp.csv", index=False)
    calls = []
    factory = lambda a: (None, lambda s, vol, p: (calls.append(p), gt.copy())[1])
    args = ["--step", "nni", "--out", str(out), "--splits", str(tmp_path / "sp.csv"), "--s5a_dir", str(tmp_path / "s5a")]
    a = P.argparse.Namespace(**vars(_parse(args)))
    P.step_nni(a, out, session_factory=factory)
    r = pd.read_csv(out / "nni_moved.csv")
    assert len(r) == len(need) and (r.nni_dice == 1.0).all() and len(calls) == len(need)
    P.step_nni(a, out, session_factory=factory)                     # second run: nothing left
    assert len(pd.read_csv(out / "nni_moved.csv")) == len(need) and len(calls) == len(need)


def _parse(args):
    import argparse
    p = argparse.ArgumentParser()
    for k in ("step", "out", "splits", "s5a_dir", "cache_root", "nni_model"):
        p.add_argument(f"--{k}", default="")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args(args)
