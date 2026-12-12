from __future__ import annotations

import torch
import torch.nn as nn


class AdapterEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        max_len: int,
        d_model: int = 256,
        proj_dim: int = 64,
        monolithic: bool = False,
    ):
        super().__init__()
        self.monolithic = monolithic
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=2 * d_model,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        if monolithic:
            self.z_proj = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * proj_dim)
            )
        else:
            self.c_proj = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim)
            )
            self.u_proj = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim)
            )

    def encode_backbone(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.in_proj(x.float()) + self.pos_emb[:, : x.size(1), :]
        kpm = (~mask) if mask is not None else None
        h = self.norm(self.tr(h, src_key_padding_mask=kpm))
        if mask is None:
            return h.mean(dim=1)
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        h = self.encode_backbone(x, mask=mask)
        if self.monolithic:
            z = self.z_proj(h)
            d = z.shape[-1] // 2
            return h, z[:, :d], z[:, d:]
        return h, self.c_proj(h), self.u_proj(h)


class Predictor(nn.Module):
    def __init__(self, proj_dim: int, target_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * proj_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, target_dim),
        )

    def forward(self, c: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([c.detach(), u], dim=-1))
