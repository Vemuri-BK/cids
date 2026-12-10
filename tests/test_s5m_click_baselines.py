"""Synthetic tests for S5m (one-click baselines). CPU, no SAM / nnInteractive weights needed."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5m_click_baselines as B  # noqa: E402

A = B.A


def ball(c, r, sh=(60, 60, 40)):
    g = np.indices(sh)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def test_component_at():
    m = ball((15, 15, 20), 5) | ball((45, 45, 20), 5)
    assert B.component_at(m, (15, 15, 20)).sum() == ball((15, 15, 20), 5).sum()
    assert B.component_at(m, (40, 40, 20)).sum() == ball((45, 45, 20), 5).sum()      # nearest
    assert not B.component_at(np.zeros_like(m), (1, 1, 1)).any()


def test_nni_mask_with_fake_session():
    torch = pytest.importorskip("torch")

    class Fake:
        def set_image(self, x):
            assert x.ndim == 4 and x.shape[0] == 1 and x.dtype == np.float32
            self.shape = x.shape[1:]

        def set_target_buffer(self, b):
            self.target_buffer = b

        def add_point_interaction(self, p, include_interaction):
            assert include_interaction and len(p) == 3
            self.target_buffer[:] = torch.from_numpy(ball(p, 4, self.shape).astype(np.uint8))

        def reset_interactions(self):
            self.target_buffer.zero_()

    m = B.nni_mask(Fake(), np.random.rand(60, 60, 40).astype(np.float16), (30, 30, 20))
    assert m.dtype == bool and m.sum() == ball((30, 30, 20), 4).sum()           # cloned before reset


def _write(tmp):
    """s5a measures, s5d rescue measures and two baseline files for 10 train + 4 val patients."""
    (tmp / "s5a").mkdir(); (tmp / "s5d").mkdir(); out = tmp / "out"; out.mkdir()
    body = np.ones((60, 60, 40), bool)
    m5a, s5d, sam, nni = [], [], [], []
    for split, n in (("train_oof", 10), ("val", 4)):
        for i in range(n):
            cid = f"{split}_{i}"
            gt = ball((30, 20, 20), 6 + i % 3)
            row = lambda tool, m, **k: dict(split=split, cache_id=cid, mask=tool, dice=A.dice(m, gt),  # noqa: E731
                                            **A.answers(m, body, 0), **k)
            m5a += [row("expert", gt), row("auto", np.zeros_like(gt))]
            good, half = gt, gt & (np.indices(gt.shape)[0] < 30)
            s5d += [row("v1_rescue", good), row("fmax", good), row("cn", half)]
            sam += [row("sam_zs", half, seconds=0.3), row("sam_s2b", good, seconds=0.3)]
            nni += [row("nni_post1", good if i % 2 else half, seconds=2.0), row("nni_sub", half, seconds=2.0)]
    pd.DataFrame(m5a).to_csv(tmp / "s5a" / "measures.csv", index=False)
    pd.DataFrame(s5d).to_csv(tmp / "s5d" / "rescue_measures.csv", index=False)
    pd.DataFrame(sam).to_csv(out / "click_measures_sam.csv", index=False)
    pd.DataFrame(nni).to_csv(out / "click_measures_nni.csv", index=False)
    return ["--out", str(out), "--s5a", str(tmp / "s5a"), "--s5d", str(tmp / "s5d")]


def test_analyse(tmp_path):
    B.main(["--step", "analyse"] + _write(tmp_path))
    out = tmp_path / "out"
    s = pd.read_csv(out / "click_summary.csv")
    tr = s[s.split == "train_oof"].set_index("tool")
    assert tr.loc["v1_rescue", "dice"] == pytest.approx(1.0) and tr.loc["sam_zs", "dice"] < 0.9
    assert tr.loc["nni_post1", "seconds"] == pytest.approx(2.0) and np.isnan(tr.loc["v1_rescue", "seconds"])
    assert tr.loc["auto", "dice_lt_0_1"] == 10
    c = json.loads((out / "click_claims.json").read_text())
    assert c["B1_v1_vs_sam_zero_shot"]["holds"] is True
    assert c["B2_v1_vs_nninteractive"]["verdict"] == "better"
    assert set(pd.read_csv(out / "click_comparisons.csv").split) == {"train_oof", "val"}


def test_patients_queue(tmp_path, monkeypatch):
    """Queue = top 10% by QC risk, empty masks first; click parsed from click_xyz."""
    (tmp_path / "s3v").mkdir()
    ids = [f"p{i:02d}" for i in range(20)]
    pd.DataFrame(dict(split="train_oof", cache_id=ids, click="deep", click_xyz=["[1, 2, 3]"] * 20)).to_csv(
        tmp_path / "s3v" / "outcomes.csv", index=False)
    pd.DataFrame(dict(cache_id=ids, risk_baseline=np.arange(20) / 20, is_empty=[0] * 19 + [0])).assign(
        is_empty=lambda d: (d.cache_id == "p03").astype(int)).to_csv(tmp_path / "qc.csv", index=False)
    fake_cache = types.SimpleNamespace(find_cache_root=lambda r: Path(r), load_case=None)
    fake_prov = types.SimpleNamespace(require_cases=lambda sp, root, s: [(c, root / c) for c in ids] if s == "train" else [])
    monkeypatch.setitem(sys.modules, "cids.data.cache", fake_cache)
    monkeypatch.setitem(sys.modules, "cids.provenance", fake_prov)
    pd.DataFrame(dict(cache_id=ids)).to_csv(tmp_path / "splits.csv", index=False)
    a = types.SimpleNamespace(s3v_out=str(tmp_path / "s3v"), cache_root=str(tmp_path), splits=str(tmp_path / "splits.csv"),
                              qc_train=str(tmp_path / "qc.csv"), qc_val=str(tmp_path / "qc.csv"),
                              population="queue", limit=0)
    got = B.patients(a)
    assert [g[1] for g in got] == ["p03", "p19"] and got[0][3] == (1, 2, 3)      # empty first, then highest risk
    a.population = "all"
    assert len(B.patients(a)) == 20


def test_test_refused():
    with pytest.raises(SystemExit):
        B.main(["--step", "analyse", "--s5d", "outputs/s5d_test"])
