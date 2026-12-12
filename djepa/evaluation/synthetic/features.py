from __future__ import annotations

import numpy as np
import torch


@torch.inference_mode()
def extract_blocks(ema1, ema2, X: np.ndarray, Y: np.ndarray, device) -> dict:
    """Frozen EMA encoders -> dict of feature blocks (numpy, float32)."""
    f1 = ema1(torch.from_numpy(X).to(device).float())
    f2 = ema2(torch.from_numpy(Y).to(device).float())
    return {k + "1": v.cpu().numpy() for k, v in f1.items() if k != "h"} | {
        k + "2": v.cpu().numpy() for k, v in f2.items() if k != "h"
    }


def bundle_tokens(blocks, X1, X2, arm: str, cond: str) -> list[np.ndarray]:
    """Token list fed to the Cross-Attention Fusion probe Phi_attn."""
    if arm == "raw":
        t1 = [X1[:, j, :] for j in range(X1.shape[1])]
        t2 = [X2[:, j, :] for j in range(X2.shape[1])]
        return {"v": t1, "t": t2, "joint": t1 + t2}[cond]
    if arm == "monolithic":
        return {
            "v": [blocks["z1"]],
            "t": [blocks["z2"]],
            "joint": [blocks["z1"], blocks["z2"]],
        }[cond]
    sel = {
        "v": ["c1", "u1"],
        "t": ["c2", "u2"],
        "joint": ["c1", "u1", "c2", "u2"],
        "c": ["c1", "c2"],
        "u": ["u1", "u2"],
        "c_u1": ["c1", "c2", "u1"],
        "c_u2": ["c1", "c2", "u2"],
    }
    return [blocks[k] for k in sel[cond]]
