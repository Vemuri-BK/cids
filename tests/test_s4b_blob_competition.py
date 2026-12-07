"""Tests for scripts/s4b_blob_competition.py (synthetic data only; CPU; ~1 min)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s4b_blob_competition as B  # noqa: E402
import s3i_subset_jury as S  # noqa: E402
import s3k_radiomics_matched as K  # noqa: E402
import s3j_selection_tradeoff as J  # noqa: E402
from cids.radiomics import RAD_ALL  # noqa: E402

CFG = ROOT / "configs" / "s3i_subset_jury.json"


def synth_table(n, seed, prefix):
    """Fake candidate table: one true tumour blob per patient (mostly), a clue that weakly marks it."""
    rng = np.random.default_rng(seed)
    C = json.loads(CFG.read_text())
    cols = list(C["finder_features"]) + RAD_ALL + B.REL2
    rows = []
    for i in range(n):
        cid = f"{prefix}_{i:04d}"
        Kc = int(rng.integers(0, 6))
        G = float(rng.integers(500, 3000))
        if Kc == 0:
            r = {c: np.nan for c in cols}
            r.update(cache_id=cid, k=-1, rank=0, size_vox=0, inter_vox=0, gt_vox=G)
            rows.append(r); continue
        true = int(rng.integers(0, Kc)) if rng.random() < 0.95 else -1
        for k in range(Kc):
            size = float(rng.integers(100, 4000))
            r = {c: rng.normal() for c in cols}
            r.update(cache_id=cid, k=k, rank=k, size_vox=size, gt_vox=G, n_cand=Kc,
                     inter_vox=float(min(size, G) * rng.uniform(0.5, 0.95)) if k == true else 0.0)
            r["seg_prob_mean"] += 1.5 * (k == true)
            r["rad_ring_cnr"] += 1.0 * (k == true)
            rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def s3k_dir(tmp_path_factory):
    """A fake S3k output folder whose per_patient.csv holds B0_rad decisions made by S3k's own code."""
    d = tmp_path_factory.mktemp("s3k_radiomics")
    synth_table(150, 1, "duke").to_csv(d / "train_oof_table.csv", index=False)
    synth_table(40, 2, "ispy2").to_csv(d / "val_table.csv", index=False)
    C = json.loads(CFG.read_text())
    cols = list(C["finder_features"]) + RAD_ALL + B.REL2
    train = J.load_patients(d / "train_oof_table.csv", cols, C["forbidden_features"])
    folds = S.assign_folds([p["cid"] for p in train], C["outer_folds"], C["seed"])
    pd.DataFrame(sorted(folds.items()), columns=["cache_id", "outer_fold"]).to_csv(d / "folds.csv", index=False)
    rows = []
    for f in range(2):                      # the quick run evaluates outer folds 0 and 1
        tr = [p for p in train if folds[p["cid"]] != f]
        arm, model, t, _ = K.fit_arm("B0_rad", cols, tr, C, C["seed"] + 101 * (f + 1))
        for p in train:
            if folds[p["cid"]] == f:
                rows.append(dict(split="train_oof", cache_id=p["cid"],
                                 B0_rad_dice=S.dice_counts(p["tgt"], J.decide_threshold(arm, model, p, t))))
    pd.DataFrame(rows).to_csv(d / "per_patient.csv", index=False)
    return d


# ---------------------------------------------------------------- network properties
def _batch(Bn=4, Kn=5, F=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(Bn, Kn, F, generator=g); L = torch.randn(Bn, Kn, generator=g)
    pad = torch.zeros(Bn, Kn, dtype=torch.bool); pad[0, 3:] = True; pad[1, 1:] = True
    return x, L, pad


def test_starts_as_the_reference_jury():
    x, L, pad = _batch()
    m = B.BlobCompetition(24).eval()
    assert torch.allclose(m(x, L, pad), L)          # delta = 0 before training


def test_padding_does_not_leak():
    x, L, pad = _batch()
    m = B.BlobCompetition(24, dropout=0.0).eval()
    torch.nn.init.normal_(m.head.weight)
    o1 = m(x, L, pad)
    x2, L2 = x.clone(), L.clone(); x2[pad] = 99.0; L2[pad] = -7.0
    o2 = m(x2, L2, pad)
    assert torch.allclose(o1[~pad], o2[~pad], atol=1e-5)


def test_order_of_candidates_does_not_matter():
    x, L, pad = _batch()
    pad[:] = False
    m = B.BlobCompetition(24, dropout=0.0).eval()
    torch.nn.init.normal_(m.head.weight)
    perm = torch.tensor([3, 0, 4, 1, 2])
    o, op = m(x, L, pad), m(x[:, perm], L[:, perm], pad)
    assert torch.allclose(o[:, perm], op, atol=1e-5)


def test_attention_lets_neighbours_change_a_score_but_noattn_does_not():
    x, L, pad = _batch(); pad[:] = False
    for attn, should_change in ((True, True), (False, False)):
        torch.manual_seed(0)
        m = B.BlobCompetition(24, attn=attn, dropout=0.0).eval()
        torch.nn.init.normal_(m.head.weight)
        x2 = x.clone(); x2[:, 1:] += 3.0                 # change only the other candidates
        changed = not torch.allclose(m(x, L, pad)[:, 0], m(x2, L, pad)[:, 0], atol=1e-5)
        assert changed == should_change


def test_standardiser_handles_nan_and_inf():
    X = np.array([[1.0, np.nan], [2.0, np.inf], [3.0, -np.inf], [4.0, 0.0]])
    Z = B.Standardiser().fit(X).transform(X)
    assert np.isfinite(Z).all()


def test_refuses_test_folder(tmp_path):
    d = tmp_path / "s3k_test"; d.mkdir()
    with pytest.raises(SystemExit):
        B.main(["--s3k", str(d), "--config", str(CFG), "--out", str(tmp_path / "o")])


# ---------------------------------------------------------------- end to end (quick)
def test_quick_run_end_to_end_with_parity(s3k_dir, tmp_path):
    out = tmp_path / "s4b"
    B.main(["--s3k", str(s3k_dir), "--config", str(CFG), "--out", str(out), "--quick"])
    for f in ("decision_rule.json", "parity.json", "arms_summary.csv", "paired_comparison.csv", "auc.csv",
              "per_patient.csv", "failure_audit.csv", "fold_log.json", "decision_rule_check.json",
              "provenance.json"):
        assert (out / f).exists(), f
    par = json.loads((out / "parity.json").read_text())
    assert par["ok"], par                            # B0_rad reproduced exactly as S3k
    pp = pd.read_csv(out / "per_patient.csv")
    assert set(pp.split) == {"train_oof", "val"}
    assert pp[["B0_rad_dice", "BC_dice", "BC_noattn_dice"]].apply(lambda c: c.between(0, 1)).all().all()
    assert not pp.cache_id.str.contains("test").any()
    v = json.loads((out / "decision_rule_check.json").read_text())
    assert v["quick_smoke_run"] is True and "bc_qualifies" in v
    # rule written before results, and it names the reference
    assert json.loads((out / "decision_rule.json").read_text())["rule"]["A"] == "B0_rad"
