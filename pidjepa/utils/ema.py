from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def update_ema(ema_mod: nn.Module, online_mod: nn.Module, decay: float) -> None:
    for pe, po in zip(ema_mod.parameters(), online_mod.parameters()):
        pe.data.mul_(decay).add_(po.data, alpha=1.0 - decay)
    for be, bo in zip(ema_mod.buffers(), online_mod.buffers()):
        be.copy_(bo)
