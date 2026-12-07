"""Tests for scripts/s4c_vlm_reader.py (no model, no patient data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s4c_vlm_reader as V  # noqa: E402


def test_perm_is_seeded_and_complete():
    a, b = V.seeded_perm("duke_001", 5), V.seeded_perm("duke_001", 5)
    assert (a == b).all() and sorted(a) == list(range(5))


def test_render_three_views_with_outlines():
    rng = np.random.default_rng(0)
    sub = rng.random((60, 70, 50)).astype(np.float32) * 0.2
    b1 = np.zeros(sub.shape, bool); b1[20:30, 20:30, 20:30] = True
    b2 = np.zeros(sub.shape, bool); b2[40:45, 50:55, 10:15] = True
    sub[b1] = 1.0
    ims = V.render_views(sub, sub > 0, [b1, b2], [2, 1])
    assert len(ims) == 3 and all(im.size == (V.SIZE, V.SIZE) for im in ims)
    px = np.array(ims[0])
    assert ((px == V.COLOURS[0]).all(-1)).sum() > 20          # blob outline drawn in its colour
    card = V.blob_card(sub, [b1, b2], [2, 1])
    assert card.splitlines()[0].startswith("Blob 1") and "mean enhancement strongest of 2" in card.splitlines()[1]
    pr = V.build_prompt(card, 2, [2])
    assert "A = keep the current selection (blob 2)" in pr and "1 = only blob 1" in pr


def _synth(n, seed, good):
    """Patients with K=3; the jury (A) is right for most, blob options sometimes better."""
    rng = np.random.default_rng(seed)
    rows, sc = [], []
    for i in range(n):
        cid = f"p{i:04d}"
        best = rng.integers(0, 3)
        d = np.zeros(3); d[best] = 0.85
        jury_right = rng.random() < 0.7
        dA = 0.85 if jury_right else 0.0
        rows.append(dict(split="train_oof", cache_id=cid, K=3, dice_A=dA, dice_1=d[0], dice_2=d[1], dice_3=d[2],
                         dice_4=np.nan, dice_5=np.nan))
        for cond in ("full", "blank"):
            p = np.full(4, 0.1)
            if cond == "full" and good:
                if jury_right:
                    p[0] = 0.9
                else:
                    p[1 + best] = 0.9
            else:
                p[0] = 0.4
            p = p / p.sum()
            sc.append(dict(split="train_oof", cache_id=cid, condition=cond, coverage=0.9, top_token="A",
                           p_A=p[0], p_1=p[1], p_2=p[2], p_3=p[3], p_4=np.nan, p_5=np.nan))
    return pd.DataFrame(rows), pd.DataFrame(sc)


def _run(good):
    opt, sc = _synth(300, 0, good)
    jury = pd.Series(opt.dice_A.to_numpy(), index=opt.cache_id)
    extra = pd.Series(np.full(100, 0.8), index=[f"k1_{i}" for i in range(100)])     # K<=1 patients
    all_jury = {"train_oof": pd.concat([jury, extra])}
    folds = {c: i % 5 for i, c in enumerate(all_jury["train_oof"].index)}
    V.sc_train.clear()
    return V.analyse(opt, sc, all_jury, folds, {})


def test_gate_passes_for_an_agent_that_sees_the_answer():
    res, pp, gate = _run(True)
    assert gate["pass"], res
    assert len(pp) == 400                                     # every patient kept, K<=1 unchanged


def test_gate_fails_without_information():
    res, pp, gate = _run(False)
    assert not gate["pass"]
    assert abs(res[0]["diff_full"]) < 1e-12                   # uninformative agent never switches


class _Tok:
    """Fake tokenizer: id -> piece."""
    P = {0: "<|channel>", 1: "thought", 2: "<channel|>", 3: "A", 4: "1", 5: "2", 6: "The", 7: " "}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.P[i] for i in ids)


def test_answer_found_after_channel_block():
    ids = {"A": [3], "1": [4], "2": [5]}
    tok = _Tok()
    assert V.answer_position([0, 1, 4, 2, 5], tok, ["A", "1", "2"], ids)[0] == 4      # '1' inside thought ignored
    assert V.answer_position([3], tok, ["A", "1", "2"], ids)[0] == 0                   # plain answer
    assert V.answer_position([6, 6], tok, ["A", "1", "2"], ids)[:2] == (0, False)      # sentence: slot 0, not an option
    assert V.answer_position([7, 5], tok, ["A", "1", "2"], ids)[0] == 1                # leading space skipped
    assert V.answer_position([6, 3], tok, ["A", "1", "2"], ids)[0] == 0                # slot = first word, not a later 'A'
    assert V.answer_position([7, 7], tok, ["A", "1", "2"], ids)[0] is None             # only spaces
