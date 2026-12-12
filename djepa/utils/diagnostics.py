from __future__ import annotations

import numpy as np
import torch.nn as nn


def compute_health(feats: dict) -> dict:
    """Effective rank / mean std of the ``c`` and ``u`` blocks."""
    scores = {}
    for k in ("c_v", "u_v", "c_t", "u_t"):
        if k not in feats:
            continue
        x = feats[k].numpy().astype(np.float64)
        std_v = float(x.std(0).mean())
        scores[f"health/{k}_std"] = std_v
        if std_v < 1e-8:
            scores[f"health/{k}_erank"] = 0.0
        else:
            eigs = np.linalg.eigvalsh(np.atleast_2d(np.cov(x, rowvar=False))).clip(
                min=0
            )
            p = eigs / max(eigs.sum(), 1e-12)
            p = p[p > 0]
            scores[f"health/{k}_erank"] = float(np.exp(-(p * np.log(p)).sum()))
    return scores


def flatten_numeric(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_numeric(v, key))
        elif isinstance(v, (int, float)):
            out[key] = float(v)
    return out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
