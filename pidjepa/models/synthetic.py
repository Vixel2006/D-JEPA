from __future__ import annotations

import torch
import torch.nn as nn


class SynEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        max_len: int,
        d_model: int,
        d_c: int,
        d_u: int,
        monolithic: bool,
        nhead: int = 4,
        depth: int = 2,
    ):
        super().__init__()
        self.monolithic, self.d_c, self.d_u = monolithic, d_c, d_u
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        if monolithic:
            self.z_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_c + d_u),
            )
        else:
            self.c_proj = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_c)
            )
            self.u_proj = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_u)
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
            return {
                "c": z[..., : self.d_c],
                "u": z[..., self.d_c :],
                "z": z,
                "h": h,
            }
        c, u = self.c_proj(h), self.u_proj(h)
        return {"c": c, "u": u, "z": torch.cat([c, u], dim=-1), "h": h}


class SynPredictor(nn.Module):
    def __init__(self, d_c: int, d_u: int, target_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_c + d_u, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, target_dim),
        )

    def forward(self, c: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([c, u], dim=-1))
