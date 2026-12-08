"""Tests for the pure parts of scripts/s5g_lora_agent.py (no model, no GPU)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5g_lora_agent as G  # noqa: E402


def _row(q="stage", label="caliper"):
    return pd.DataFrame([dict(split="train_oof", cache_id="p1", question=q, qc_risk=0.753, qc_rank=0.972, vol_auto=3.77,
                              diam_auto=47.0, n_lesions=1, side=-1, label=label)]).iloc[0]


def test_snapshot_contents_and_informed_switch():
    r = _row()
    msgs = G.snapshot(r, informed=False)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["text"] == G.F.QUESTION_TEXT["stage"]
    seg = json.loads(msgs[3]["text"].split(": ", 1)[1]); meas = json.loads(msgs[5]["text"].split(": ", 1)[1])
    assert seg["qc_risk"] == 0.753 and seg["qc_risk_percentile"] == 97.2
    assert meas["longest_diameter_mm"] == 47.0 and meas["side"] == "image left"
    assert "Context:" not in msgs[0]["text"] and "Context:" in G.snapshot(r, informed=True)[0]["text"]
    assert "expert" not in json.dumps(msgs).lower()                       # never leaks the answer key


def test_targets_and_training_set_balance():
    assert G.TARGET["none"] == "FINAL" and set(G.TARGET.values()) == set(G.CHOICES)
    lab = pd.DataFrame(dict(label=["none"] * 80 + ["click"] * 12 + ["caliper"] * 8, x=range(100)))
    ts = G.training_set(lab, seed=0, none_ratio=1.0)
    vc = ts.label.value_counts()
    assert vc["none"] == 20 and vc["click"] == 12 and vc["caliper"] == 8
    assert G.training_set(lab, seed=0).x.tolist() == G.training_set(lab, seed=0).x.tolist()   # seeded


def test_lora_targets_skip_vision_and_wrappers():
    import torch

    class Wrap(torch.nn.Module):                     # like Gemma4ClippableLinear
        def __init__(self):
            super().__init__(); self.linear = torch.nn.Linear(4, 4)

    class Attn(torch.nn.Module):
        def __init__(self, wrapped=False):
            super().__init__()
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self, n, Wrap() if wrapped else torch.nn.Linear(4, 4))

    m = torch.nn.Module()
    m.language_model = torch.nn.Module(); m.language_model.layer0 = Attn()
    m.vision_tower = torch.nn.Module(); m.vision_tower.layer0 = Attn(wrapped=True)
    t = G.lora_targets(m)
    assert len(t) == 4 and all(x.startswith("language_model") for x in t)
