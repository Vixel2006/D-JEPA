from __future__ import annotations

import torch
import torch.nn as nn


class TaskProjector(nn.Module):
    def __init__(self, proj_dim: int, out_dim: int = 128, use_vib: bool = True):
        super().__init__()
        self.use_vib = use_vib
        self.gate_c = nn.Parameter(torch.zeros(1))
        self.gate_u = nn.Parameter(torch.zeros(1))
        self.net = nn.Sequential(
            nn.LayerNorm(2 * proj_dim),
            nn.Linear(2 * proj_dim, 256),
            nn.GELU(),
        )
        self.mu = nn.Linear(256, out_dim)
        self.logvar = nn.Linear(256, out_dim) if use_vib else None

    def gates(self) -> tuple[float, float]:
        return (
            float(torch.sigmoid(self.gate_c).item()),
            float(torch.sigmoid(self.gate_u).item()),
        )

    def forward(self, c: torch.Tensor, u: torch.Tensor):
        gc, gu = torch.sigmoid(self.gate_c), torch.sigmoid(self.gate_u)
        h = self.net(torch.cat((gc * c, gu * u), dim=-1))
        mu = self.mu(h)
        if not self.use_vib or not self.training:
            return mu, torch.zeros((), device=mu.device)
        lv = self.logvar(h).clamp(-8.0, 4.0)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std)
        kl = -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean()
        return z, kl
