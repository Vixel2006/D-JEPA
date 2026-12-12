from __future__ import annotations

import torch
import torch.nn as nn


class CondRealNVP(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden: int = 64, n_coupling: int = 4):
        super().__init__()
        assert dim % 2 == 0
        self.half = dim // 2
        self.nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.half + cond_dim, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, self.half * 2),
                )
                for _ in range(n_coupling)
            ]
        )

    def forward(self, x, cond=None):
        logdet = x.new_zeros(x.shape[0])
        for i, net in enumerate(self.nets):
            if i % 2 == 0:
                a, b = x[:, 0::2], x[:, 1::2]
            else:
                a, b = x[:, 1::2], x[:, 0::2]
            inp = a if cond is None else torch.cat([a, cond], dim=-1)
            s, t = net(inp).chunk(2, dim=-1)
            s = torch.tanh(s)
            b = b * torch.exp(s) + t
            logdet = logdet + s.sum(dim=-1)
            if i % 2 == 0:
                x = torch.stack([a, b], dim=-1).reshape(x.shape)
            else:
                x = torch.stack([b, a], dim=-1).reshape(x.shape)
        return x, logdet

    def nll(self, x, cond=None):
        z, logdet = self.forward(x, cond)
        return 0.5 * z.pow(2).sum(-1) - logdet
