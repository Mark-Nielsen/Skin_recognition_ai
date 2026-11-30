"""DINOv2-embedder: backbone → (CLS ⊕ mean-patch) → Linear → BatchNorm1d → L2-norm."""
from __future__ import annotations

import os

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def pick_device(prefer: str = "auto") -> torch.device:
    """Vælg den GPU med mest hukommelse (undgår integreret GPU på AMD-systemer), ellers CPU.

    På ROCm (AMD) slås MIOpen og fused SDPA fra: begge fejler på RX 9070 XT (gfx1201) med
    ROCm 7.14 under Windows (miopenStatusUnknownError / hipErrorInvalidValue).
    """
    if prefer == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if torch.version.hip:
        torch.backends.cudnn.enabled = False
        timm.layers.set_fused_attn(False)
        # Kun MATH-backenden til SDPA virker (bruges af fx kornia LightGlue og transformers)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if prefer.startswith("cuda:"):
        return torch.device(prefer)
    best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
    torch.cuda.set_device(best)
    return torch.device(f"cuda:{best}")


class Embedder(nn.Module):
    def __init__(self, backbone: str, embed_dim: int, img_size: int, pretrained: bool = True,
                 freeze_blocks: int = 0):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=img_size)
        d = self.backbone.num_features
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        self.proj = nn.Linear(2 * d, embed_dim)
        self.bn = nn.BatchNorm1d(embed_dim)
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1) * 255)
        self.freeze(freeze_blocks)

    def freeze(self, n_blocks: int) -> None:
        """Frys patch-embed (+ cls/pos-embedding) og de første n blokke."""
        b = self.backbone
        frozen = [b.patch_embed] + list(b.blocks[:n_blocks])
        for m in frozen:
            for p in m.parameters():
                p.requires_grad = False
        for name in ("cls_token", "pos_embed", "reg_token"):
            p = getattr(b, name, None)
            if isinstance(p, nn.Parameter):
                p.requires_grad = n_blocks <= 0

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 B×3×H×W (0..255) → normaliseret float."""
        return (x.float() - self.mean) / self.std

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone-feature (CLS ⊕ mean-patch), før projektion."""
        tok = self.backbone.forward_features(self.normalize_input(x))
        return torch.cat([tok[:, 0], tok[:, self.n_prefix:].mean(1)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.bn(self.proj(self.features(x).float())), dim=1)


def hf_offline_if_cached() -> None:
    """Undgå netværkskald, hvis modellen allerede ligger i HF-cachen."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
