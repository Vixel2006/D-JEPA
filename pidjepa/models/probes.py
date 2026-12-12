from __future__ import annotations

import torch
import torch.nn as nn


class FusionProbe(nn.Module):
    def __init__(self, token_dims, n_classes, d_fuse=96, nhead=4, depth=1):
        super().__init__()
        self.embeds = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(int(d)), nn.Linear(int(d), d_fuse))
                for d in token_dims
            ]
        )
        self.pos = nn.Parameter(torch.randn(1, len(token_dims), d_fuse) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_fuse,
            nhead=nhead,
            dim_feedforward=2 * d_fuse,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=depth)
        self.head = nn.Linear(d_fuse, n_classes)

    def forward(self, tokens):
        h = torch.stack([e(t) for e, t in zip(self.embeds, tokens)], dim=1) + self.pos
        return self.head(self.tr(h).mean(dim=1))
