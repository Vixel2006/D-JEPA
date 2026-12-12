from __future__ import annotations

import math

import numpy as np


def _mix_params(rng: np.random.Generator, in_dim: int, hidden: int, out_dim: int):
    W1 = rng.standard_normal((in_dim, hidden)) / math.sqrt(in_dim)
    b1 = 0.1 * rng.standard_normal(hidden)
    W2 = rng.standard_normal((hidden, out_dim)) / math.sqrt(hidden)
    b2 = 0.1 * rng.standard_normal(out_dim)
    return (W1, b1, W2, b2)


def _apply_mix(z: np.ndarray, p) -> np.ndarray:
    W1, b1, W2, b2 = p
    h = np.tanh(z @ W1 + b1)
    return np.tanh(h @ W2 + b2)


def generate_synthetic(seed: int, cfg: dict) -> dict:
    """z_s, z_u1, z_u2 ~ N(0, I_4); fixed 2-layer tanh mixing nets;
    Gaussian observation noise sigma = 0.05; 4-token sequences R^{4x16}."""
    fd, n_tok, tok_dim = cfg["factor_dim"], cfg["n_tokens"], cfg["token_dim"]
    grng = np.random.default_rng(20240915)  # FIXED generator across seeds
    in_dim = 2 * fd
    nets1 = [
        _mix_params(grng, in_dim, cfg["mix_hidden"], tok_dim) for _ in range(n_tok)
    ]
    nets2 = [
        _mix_params(grng, in_dim, cfg["mix_hidden"], tok_dim) for _ in range(n_tok)
    ]

    def sample(n: int, s: int):
        rng = np.random.default_rng(1000 + s)
        zs = rng.standard_normal((n, fd))
        zu1 = rng.standard_normal((n, fd))
        zu2 = rng.standard_normal((n, fd))
        z1 = np.concatenate([zs, zu1], axis=1)
        z2 = np.concatenate([zs, zu2], axis=1)
        X1 = np.stack([_apply_mix(z1, nets1[j]) for j in range(n_tok)], axis=1)
        X2 = np.stack([_apply_mix(z2, nets2[j]) for j in range(n_tok)], axis=1)
        X1 = X1 + cfg["obs_noise"] * rng.standard_normal(X1.shape)
        X2 = X2 + cfg["obs_noise"] * rng.standard_normal(X2.shape)
        y = {
            "shared": zs.argmax(axis=1).astype(np.int64),
            "priv_v": zu1.argmax(axis=1).astype(np.int64),
            "priv_t": zu2.argmax(axis=1).astype(np.int64),
            "synergy": (zu1[:, 0] * zu2[:, 0] + zu1[:, 1] * zu2[:, 1] > 0).astype(
                np.int64
            ),
        }
        fac = {
            "z_s": zs.astype(np.float32),
            "z_u1": zu1.astype(np.float32),
            "z_u2": zu2.astype(np.float32),
        }
        return {
            "X1": X1.astype(np.float32),
            "X2": X2.astype(np.float32),
            "y": y,
            "factors": fac,
        }

    return {
        "train": sample(cfg["n_train"], seed),
        "val": sample(cfg["n_val"], seed + 500),
    }
