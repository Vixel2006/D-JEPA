from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def variance_loss(x: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    std = torch.sqrt(x.float().var(dim=0, unbiased=False) + 1e-4)
    return F.relu(target_std - std).mean()


def cov_decorr_loss(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(x.shape[0] - 1, 1)
    off = ~torch.eye(cov.size(0), device=cov.device, dtype=torch.bool)
    return cov[off].square().mean()


class SIGReg(nn.Module):
    def __init__(self, knots: int = 17):
        super().__init__()
        t = torch.linspace(-4.0, 4.0, knots, dtype=torch.float32)
        dt = 8.0 / (knots - 1)
        weights = torch.full((knots,), dt, dtype=torch.float32)
        weights[[0, -1]] = 0.5 * dt
        window = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        A = F.normalize(
            torch.randn(x.size(-1), 128, device=x.device, dtype=torch.float32),
            p=2,
            dim=0,
        )
        x_t = (x @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(0) - self.phi).square() + x_t.sin().mean(0).square()
        return (err @ self.weights).mean()


def independence_loss(
    c: torch.Tensor, u: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    c, u = c.detach().float(), u.float()
    c = (c - c.mean(0, keepdim=True)) * torch.rsqrt(
        c.var(0, unbiased=False, keepdim=True) + eps
    )
    u = (u - u.mean(0, keepdim=True)) * torch.rsqrt(
        u.var(0, unbiased=False, keepdim=True) + eps
    )
    return ((c.T @ u) / float(c.shape[0])).square().mean()
