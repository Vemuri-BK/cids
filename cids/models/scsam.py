"""Specialist-Conditioned SAM (SC-SAM): learned fusion of a specialist segmentation network with SAM-Med3D.

Used at the one-click review step. Inputs per 128^3 crop (1.5 mm, centred near the radiologist's click):
  emb    frozen SAM-Med3D-turbo image embedding (B, 384, 8, 8, 8)
  click  the radiologist's positive click (B, 1, 3) in crop voxels
  spec   the specialist's (SegResNet's) out-of-fold tumour probability in the same crop (B, 128, 128, 128)

Three learned parts (all start as an exact no-op, so training starts from plain one-click SAM):
  SpecPrompt  a small 3D CNN on [specialist probability, click heat map] -> a dense prompt in SAM's own
              mask-prompt space (B, 1, 32, 32, 32), fed through SAM's frozen prompt encoder
  Gate        g in (0, 1): "is the specialist reliable at this click?" -- scales the dense prompt and
              is also given to the fusion head; auxiliary target = specialist Dice >= 0.5 in the crop
  FusionHead  a residual 3D CNN at full crop resolution on [SAM logit, specialist logit, click heat, g]
              -> final logit = SAM logit + residual  (learns when and where to add the specialist's voxels;
              the hand-made rule F_max = max(P_sam, P_spec) is one function it can represent)
  v2 (base_union=True): the FusionHead's residual is added to the union F_max itself, so the model starts as the
              confirmed rescue mask (SAM u SegResNet) and only learns corrections to it
"""
from __future__ import annotations

import torch
import torch.nn as nn

from cids.models.sam_lora import decode, upsample


def click_heat(coords: torch.Tensor, size: int = 128, sigma: float = 6.0) -> torch.Tensor:
    """coords (B, 1, 3) crop voxels -> Gaussian heat map (B, size, size, size) in [0, 1]."""
    ax = torch.arange(size, device=coords.device, dtype=torch.float32)
    c = coords[:, 0].float()
    g = [torch.exp(-((ax[None] - c[:, k, None]) ** 2) / (2 * sigma ** 2)) for k in range(3)]
    return g[0][:, :, None, None] * g[1][:, None, :, None] * g[2][:, None, None, :]


def spec_logit(p: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    p = p.clamp(eps, 1 - eps)
    return torch.log(p) - torch.log1p(-p)


class SpecPrompt(nn.Module):
    def __init__(self, ch: int = 32):
        super().__init__()
        self.enc = nn.Sequential(                                   # 128 -> 64 -> 32
            nn.Conv3d(2, ch // 2, 3, stride=2, padding=1), nn.InstanceNorm3d(ch // 2, affine=True), nn.GELU(),
            nn.Conv3d(ch // 2, ch, 3, stride=2, padding=1), nn.InstanceNorm3d(ch, affine=True), nn.GELU(),
            nn.Conv3d(ch, ch, 3, padding=1), nn.GELU())
        self.dense = nn.Conv3d(ch, 1, 1)
        nn.init.zeros_(self.dense.weight); nn.init.zeros_(self.dense.bias)       # no-op at init
        self.gate = nn.Sequential(nn.Linear(ch + 3, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, spec: torch.Tensor, heat: torch.Tensor):
        x = torch.stack([spec, heat], 1)
        f = self.enc(x)                                             # (B, ch, 32, 32, 32)
        at_click = (spec * heat).flatten(1).sum(1) / heat.flatten(1).sum(1).clamp(min=1e-6)
        stats = torch.stack([at_click, spec.flatten(1).amax(1), (spec > 0.5).float().flatten(1).mean(1) * 100], 1)
        g = torch.sigmoid(self.gate(torch.cat([f.mean((2, 3, 4)), stats], 1)))[:, 0]
        return self.dense(f), g


class FusionHead(nn.Module):
    def __init__(self, ch: int = 16, base_union: bool = False):
        super().__init__()
        self.base_union = base_union
        self.net = nn.Sequential(
            nn.Conv3d(5 if base_union else 4, ch, 3, padding=1), nn.GELU(),
            nn.Conv3d(ch, ch, 3, padding=1), nn.GELU(),
            nn.Conv3d(ch, 1, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)  # no-op at init

    def forward(self, sam_logit, spec, heat, g):
        ch = [sam_logit / 10, spec_logit(spec) / 10, heat, g[:, None, None, None].expand_as(heat)]
        if self.base_union:                          # v2: start from the confirmed union F_max = max(P_sam, P_spec)
            base = spec_logit(torch.maximum(torch.sigmoid(sam_logit), spec))
            return base[:, None] + self.net(torch.stack(ch + [base / 10], 1))
        return sam_logit[:, None] + self.net(torch.stack(ch, 1))


class SCSAM(nn.Module):
    """Wraps a (LoRA) SAM-Med3D model whose image encoder is not called (embeddings are given)."""

    def __init__(self, sam, box_mod=None, use_prompt: bool = True, use_fusion: bool = True, use_gate: bool = True,
                 base_union: bool = False):
        super().__init__()
        self.sam, self.box_mod = sam, box_mod
        self.prompt, self.fusion = SpecPrompt(), FusionHead(base_union=base_union)
        self.use_prompt, self.use_fusion, self.use_gate = use_prompt, use_fusion, use_gate
        self.base_union = base_union

    def forward(self, emb, coords, spec):
        out = self.parts(emb, coords, spec)
        return out["final"], out["gate"]

    def parts(self, emb, coords, spec):
        """All intermediate maps: final logit (B,1,S,S,S), SAM logit (B,S,S,S), gate (B,), and for the union
        variant the residual correction (B,S,S,S) that is added to the union's logit."""
        heat = click_heat(coords, spec.shape[-1])
        labels = torch.ones(coords.shape[0], coords.shape[1], dtype=torch.long, device=coords.device)
        dense, g = self.prompt(spec, heat)
        if not self.use_gate:
            g = torch.ones_like(g)
        low_mask = dense * g[:, None, None, None, None] if self.use_prompt else None
        low = decode(self.sam, self.box_mod, emb, coords, labels, None, low_mask)
        sam_logit = upsample(low.float(), spec.shape[-1])[:, 0]
        if not self.use_fusion:
            return dict(final=sam_logit[:, None], sam=sam_logit, gate=g, residual=None)
        final = self.fusion(sam_logit, spec, heat, g)
        res = None
        if self.base_union:
            res = final[:, 0] - spec_logit(torch.maximum(torch.sigmoid(sam_logit), spec))
        return dict(final=final, sam=sam_logit, gate=g, residual=res)

    def head_state(self):
        return dict(prompt=self.prompt.state_dict(), fusion=self.fusion.state_dict(),
                    flags=dict(use_prompt=self.use_prompt, use_fusion=self.use_fusion, use_gate=self.use_gate,
                               base_union=self.base_union))

    def load_head_state(self, st):
        self.prompt.load_state_dict(st["prompt"]); self.fusion.load_state_dict(st["fusion"])
        for k, v in st.get("flags", {}).items():
            if k != "base_union":
                setattr(self, k, v)
