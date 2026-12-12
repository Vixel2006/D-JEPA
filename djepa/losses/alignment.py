from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_infonce_loss(
    c1: torch.Tensor, c2: torch.Tensor, temp: float = 0.07
) -> torch.Tensor:
    c1_h, c2_h = F.normalize(c1.float(), dim=-1), F.normalize(c2.float(), dim=-1)
    logits = (c1_h @ c2_h.T) / temp
    lbl = torch.arange(len(c1), device=c1.device)
    l_nce = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
    l_cos = (c1_h - c2_h).square().sum(dim=-1).mean()
    return 0.7 * l_nce + 0.3 * l_cos


def cosine_align_loss(
    c1: torch.Tensor, c2: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    a = F.normalize(c1.float(), dim=-1)
    b = F.normalize(c2.float(), dim=-1)
    return (a - b).pow(2).sum(dim=-1).mean()


def mse_align_loss(c1: torch.Tensor, c2: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(c1.float(), c2.float())
