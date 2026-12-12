from __future__ import annotations

import torch


def cov_penalty(
    a: torch.Tensor, b: torch.Tensor, detach_a: bool = False, eps: float = 1e-5
) -> torch.Tensor:
    if detach_a:
        a = a.detach()
    a = a.float() - a.float().mean(dim=0, keepdim=True)
    b = b.float() - b.float().mean(dim=0, keepdim=True)
    a = a * torch.rsqrt(a.var(dim=0, unbiased=False, keepdim=True) + eps)
    b = b * torch.rsqrt(b.var(dim=0, unbiased=False, keepdim=True) + eps)
    return ((a.T @ b) / float(a.shape[0])).square().mean()
