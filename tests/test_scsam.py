"""Tests for cids/models/scsam.py and scripts/scsam.py (synthetic; CPU; random SAM weights)."""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("medim")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
import scsam as S  # noqa: E402
from cids.models.sam_lora import add_lora, decode, upsample  # noqa: E402
from cids.models.sam_med3d import load_sam_med3d  # noqa: E402
from cids.models.scsam import SCSAM, click_heat  # noqa: E402

SCRIPT = str(ROOT / "scripts" / "scsam.py")


@pytest.fixture(scope="module")
def sam():
    torch.manual_seed(0)
    m = load_sam_med3d(None, "cpu")
    m.image_encoder = torch.nn.Identity()
    add_lora(m.mask_decoder, ("q_proj", "v_proj"), 8, 16.0)
    return m


def test_noop_at_init_and_gradients(sam):
    model = SCSAM(sam)
    emb = torch.randn(2, 384, 8, 8, 8)
    co = torch.tensor([[[60., 64., 70.]], [[30., 40., 50.]]])
    spec = torch.zeros(2, 128, 128, 128); spec[0, 50:70, 55:75, 60:80] = 0.9
    with torch.no_grad():
        ref = upsample(decode(sam, None, emb, co, torch.ones(2, 1, dtype=torch.long), None, None).float())[:, 0]
        out, g = model(emb, co, spec)
    assert out.shape == (2, 1, 128, 128, 128) and torch.allclose(out[:, 0], ref, atol=1e-5)   # exact one-click SAM
    assert ((g > 0) & (g < 1)).all()
    out, g = model(emb, co, spec)
    (out.mean() + g.mean()).backward()
    assert model.fusion.net[-1].weight.grad is not None and model.prompt.dense.weight.grad is not None
    h = click_heat(co)
    assert h[0, 60, 64, 70] == pytest.approx(1.0) and h[0, 0, 0, 0] < 1e-6


def test_union_variant_starts_at_fmax(sam):
    from cids.models.scsam import spec_logit
    model = SCSAM(sam, base_union=True)
    emb = torch.randn(2, 384, 8, 8, 8)
    co = torch.tensor([[[60., 64., 70.]], [[30., 40., 50.]]])
    spec = torch.zeros(2, 128, 128, 128); spec[0, 50:70, 55:75, 60:80] = 0.9
    with torch.no_grad():
        psam = torch.sigmoid(upsample(decode(sam, None, emb, co, torch.ones(2, 1, dtype=torch.long), None,
                                             None).float())[:, 0])
        out, _ = model(emb, co, spec)
    ref = spec_logit(torch.maximum(psam, spec))
    assert torch.allclose(out[:, 0], ref, atol=1e-4)                          # exact union at init
    assert ((torch.sigmoid(out[:, 0]) > 0.5) == (torch.maximum(psam, spec) > 0.5)).all()
    st = model.head_state()
    m2 = SCSAM(sam, base_union=True); m2.load_head_state(st)
    assert m2.fusion.net[0].in_channels == 5 and st["flags"]["base_union"]


class _FixedEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.e = torch.randn(1, 384, 8, 8, 8, generator=torch.Generator().manual_seed(1))

    def forward(self, x):
        return self.e


def test_predict_union_exact_at_1mm(sam):
    import copy
    model = SCSAM(copy.deepcopy(sam), base_union=True)
    model.sam.image_encoder = _FixedEncoder()
    rng = np.random.default_rng(0)
    img = rng.random((2, 60, 56, 44)).astype(np.float32)
    p_seg = np.zeros((60, 56, 44), np.float32); p_seg[20:35, 20:35, 15:30] = 0.8
    prob, g = S.predict(model, img, p_seg, (27, 27, 22), "cpu", False)
    model.use_fusion = False                                   # SAM alone, pasted back to 1 mm
    p_sam, _ = S.predict(model, img, p_seg, (27, 27, 22), "cpu", False)
    ref = np.clip(np.maximum(p_sam, p_seg), 1e-3, 1 - 1e-3)   # = S3z F_max before thresholding
    assert np.abs(ref - prob).max() < 1e-4 and 0 < g < 1


def test_spec_crops_alignment():
    from cids.data.cache import crop_pad
    p1 = np.zeros((90, 96, 72), np.float32); p1[40:50, 40:50, 30:40] = 1.0
    shape15 = np.array([60, 64, 48])
    origins = np.array([[-30, -20, -40], [0, 0, 0]])
    crops = S.spec_crops(p1, shape15, origins)
    assert crops.shape == (2, 128, 128, 128) and crops.dtype == np.uint8
    v15 = torch.nn.functional.interpolate(torch.from_numpy(p1)[None, None], size=tuple(shape15), mode="trilinear",
                                          align_corners=False)[0, 0].numpy()
    ref, _ = crop_pad(v15, origins[0] + 64)
    assert np.abs(crops[0] / 255 - ref).max() < 0.01 and crops[0].max() > 200


def test_augment_spec():
    spec = torch.zeros(40, 128, 128, 128); spec[:, 60:70, 60:70, 60:70] = 1
    out = S.augment_spec(spec, random.Random(3))
    dropped = (out.flatten(1).sum(1) == 0).sum().item()
    moved = ((out.flatten(1).sum(1) > 0) & (out[:, 65, 65, 65] == 0)).sum().item()
    assert dropped >= 1 and moved >= 1 and dropped + moved < 40


def _emb_project(tmp, n_train=6, n_val=2, K=2):
    rng = np.random.default_rng(0)
    for d in ("emb/train", "emb/test", "tc", "vc"):
        (tmp / d).mkdir(parents=True)
    sp = []
    for i in range(n_train + n_val):
        split = "train" if i < n_train else "val"
        cid = f"duke_{i:03d}" if split == "train" else f"nact_{i:03d}"
        shape15 = np.array([70, 72, 60]); origins = np.array([[0, 0, 0], [-10, -5, -20]])[:K]
        lab = np.zeros((K, 128, 128, 128), np.uint8); lab[:, 30:42, 30:42, 25:37] = 1
        np.savez(tmp / "emb" / "train" / f"{cid}.npz", emb_post1=rng.standard_normal((K, 384, 8, 8, 8)).astype(np.float16),
                 label=lab, origin=origins, shape15=shape15)
        seg = np.zeros((105, 108, 90), np.uint8); seg[45:63, 45:63, 37:55] = 230
        np.savez(tmp / ("tc" if split == "train" else "vc") / f"{cid}.npz", seg=seg, lab=(seg > 0).astype(np.int32))
        sp.append(dict(cache_id=cid, official="train", split=split, collection="DUKE",
                       s2b_f0="holdout" if (split == "train" and i % 3 == 0) else split))
    pd.DataFrame(sp).to_csv(tmp / "splits.csv", index=False)
    return ["--emb_root", str(tmp / "emb"), "--splits", str(tmp / "splits.csv")]


def test_cache_and_train_smoke(tmp_path):
    common = _emb_project(tmp_path)
    out = str(tmp_path / "sc")
    run = lambda extra: subprocess.run([sys.executable, SCRIPT, "--out", out] + common + extra,
                                       capture_output=True, text=True)
    r = run(["--step", "train", "--random_weights"])
    assert r.returncode != 0 and "run --step cache first" in r.stdout + r.stderr
    r = run(["--step", "cache", "--train_cases", str(tmp_path / "tc"), "--val_cases", str(tmp_path / "vc"),
             "--workers", "2"])
    assert r.returncode == 0, r.stderr[-3000:]
    spec = np.load(tmp_path / "sc" / "spec" / "duke_001.npz")["spec"]
    assert spec.shape == (2, 128, 128, 128) and spec.max() > 150
    assert json.loads((tmp_path / "sc" / "decision_rule.json").read_text())["R10"].startswith("PRIMARY")
    r = run(["--step", "train", "--fold", "0", "--epochs", "1", "--random_weights", "--variant", "union"])
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads((tmp_path / "sc" / "decision_rule_union.json").read_text())["R11"].startswith("PRIMARY")
    r = run(["--step", "train", "--fold", "0", "--epochs", "1", "--random_weights"])
    assert r.returncode == 0, r.stderr[-3000:]
    assert "epoch 0 (start model)" in r.stdout and "TRAIN DONE" in r.stdout
    assert "train 4 | val 2" in r.stdout                           # fold 0: 2 of 6 train patients held out
    assert (tmp_path / "sc" / "full_f0" / "start.pt").exists() and (tmp_path / "sc" / "union_f0" / "start.pt").exists()
    st = torch.load(tmp_path / "sc" / "full_f0" / "best.pt", weights_only=False)
    assert {"mask_decoder", "box", "head"} <= set(st)
    log = pd.read_csv(tmp_path / "sc" / "full_f0" / "log.csv")
    assert list(log.epoch) == [0, 1] and log.loc[0, "sc"] == pytest.approx(log.loc[0, "sam"])   # no-op at epoch 0
    lu = pd.read_csv(tmp_path / "sc" / "union_f0" / "log.csv")
    assert lu.loc[0, "sc"] == pytest.approx(lu.loc[0, "fmax"]) and "score" in lu        # v2 starts at the union


def test_eval_and_analyse_smoke(tmp_path):
    from test_s3v_review_agent import _project
    base, data = _project(tmp_path)
    for d in ("tc", "vc"):
        for f in (tmp_path / d).glob("*.npz"):
            lab = np.load(f)["lab"]
            np.savez(f, lab=lab, seg=np.where(lab > 0, 230, 20).astype(np.uint8))
    folds = ["--sam_fold_ckpt", str(tmp_path / "f{fold}" / "best.pt"), "--folds", str(tmp_path / "s3k" / "folds.csv")]
    r = subprocess.run(base + data + ["--step", "outcomes", "--random_weights"] + folds, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    out = tmp_path / "sc"; out.mkdir()
    (out / "decision_rule.json").write_text(json.dumps(S.RULE))
    cmd = [sys.executable, SCRIPT, "--out", str(out), "--s3v_out", str(tmp_path / "out"),
           "--folds", str(tmp_path / "s3k" / "folds.csv"), "--random_weights", "--turbo_ckpt", "x"]
    r = subprocess.run(cmd + data + ["--step", "eval", "--limit", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    det = pd.read_csv(out / "detail_full.csv")
    assert len(det) == 4 and det.SC_dice.between(0, 1).all() and det.gate.between(0, 1).all()
    # analyse on synthetic S3z choices covering exactly the evaluated patients
    z = tmp_path / "z"; z.mkdir()
    rng = np.random.default_rng(0)
    for split in ("train_oof", "val"):
        for click in ("deep", "offset"):
            ids = det[(det.split == split) & (det.click == click)].cache_id
            pd.DataFrame(dict(cache_id=ids, qc=1.0, tool2="S", Cn_dice=0.2, S_dice=0.4,
                              FM_dice=rng.uniform(0, 1, len(ids)))).to_csv(z / f"choices_{split}_{click}.csv", index=False)
    r = subprocess.run(cmd + ["--step", "analyse", "--s3z_out", str(z)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    v = json.loads((out / "rules_full.json").read_text())
    assert {"R10", "R10b"} <= set(v["rules"]["train_oof"])
