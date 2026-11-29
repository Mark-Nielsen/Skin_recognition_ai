"""Sub-center ArcFace (Deng et al. 2020): k sub-centre pr. klasse, logit = max over sub-centre."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFace(nn.Module):
    def __init__(self, embed_dim: int, n_classes: int, k: int = 4, s: float = 30.0, m: float = 0.30):
        super().__init__()
        self.n_classes, self.k, self.s, self.m = n_classes, k, s, m
        self.weight = nn.Parameter(torch.empty(n_classes * k, embed_dim))
        nn.init.xavier_uniform_(self.weight)

    def cosine(self, emb: torch.Tensor) -> torch.Tensor:
        """Cosinus pr. klasse = max over sub-centre. emb skal være L2-normaliseret. → B×C (fp32)."""
        with torch.autocast(emb.device.type, enabled=False):  # ArcFace-marginen kræver fp32-præcision
            cos = F.linear(emb.float(), F.normalize(self.weight.float(), dim=1))
        return cos.view(-1, self.n_classes, self.k).amax(dim=2)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returnér (loss, cosinus uden margin)."""
        cos = self.cosine(emb)
        tgt = cos.gather(1, labels[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(tgt)
        # cos(θ + m), men kun hvor θ + m < π (standard "easy margin"-værn)
        with_margin = torch.where(theta + self.m < math.pi, torch.cos(theta + self.m), tgt - self.m * math.sin(self.m))
        logits = cos.scatter(1, labels[:, None], with_margin) * self.s
        return F.cross_entropy(logits, labels), cos.detach()
