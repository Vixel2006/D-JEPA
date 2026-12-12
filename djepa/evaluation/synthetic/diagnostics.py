from __future__ import annotations

import numpy as np


def linear_cka(A: np.ndarray, B: np.ndarray) -> float:
    A = A - A.mean(0, keepdims=True)
    B = B - B.mean(0, keepdims=True)
    num = np.linalg.norm(A.T @ B, "fro") ** 2
    den = np.linalg.norm(A.T @ A, "fro") * np.linalg.norm(B.T @ B, "fro")
    return float(num / max(den, 1e-12))


def cka_diagnostics(cfg, seed, blocks, X1v, X2v, arm):
    rng = np.random.default_rng(seed)
    if arm == "raw":
        a, b = X1v.reshape(len(X1v), -1), X2v.reshape(len(X2v), -1)
        c_ka = u_ka = linear_cka(a, b)
    elif arm == "monolithic":
        c_ka = u_ka = linear_cka(blocks["z1"], blocks["z2"])
    else:
        c_ka = linear_cka(blocks["c1"], blocks["c2"])
        u_ka = linear_cka(blocks["u1"], blocks["u2"])
    perm = rng.permutation(len(X1v))
    if arm == "raw":
        null = linear_cka(X1v.reshape(len(X1v), -1), X2v[perm].reshape(len(X2v), -1))
    elif arm == "monolithic":
        null = linear_cka(blocks["z1"], blocks["z2"][perm])
    else:
        null = linear_cka(blocks["c1"], blocks["c2"][perm])
    return {"cka_c1_c2": c_ka, "cka_u1_u2": u_ka, "cka_null": null}


def ridge_r2(Xtr, Ytr, Xv, Yv, alpha=1.0) -> np.ndarray:
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-8)
    Z = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
    Zv = np.hstack([(Xv - mu) / sd, np.ones((len(Xv), 1))])
    G = Z.T @ Z + alpha * np.eye(Z.shape[1])
    W = np.linalg.solve(G, Z.T @ Ytr)
    pred = Zv @ W
    ss_res = ((Yv - pred) ** 2).sum(0)
    ss_tot = ((Yv - Yv.mean(0)) ** 2).sum(0) + 1e-12
    return 1.0 - ss_res / ss_tot  # per-output-dim R^2


def idmat_raw(X1tr, X2tr, X1v, X2v, fac_tr, fac_v):
    """Identification matrix for the raw arm (flattened raw tokens)."""
    flat1_tr, flat2_tr = X1tr.reshape(len(X1tr), -1), X2tr.reshape(len(X2tr), -1)
    flat1_v, flat2_v = X1v.reshape(len(X1v), -1), X2v.reshape(len(X2v), -1)
    return _idmat_from_rows(
        [("mod1_core", flat1_tr, flat1_v), ("mod2_core", flat2_tr, flat2_v)],
        fac_tr,
        fac_v,
    )


def _idmat_from_rows(rows, fac_tr, fac_v):
    facs = [
        ("shared", fac_tr["z_s"], fac_v["z_s"]),
        ("priv_v", fac_tr["z_u1"], fac_v["z_u1"]),
        ("priv_t", fac_tr["z_u2"], fac_v["z_u2"]),
    ]
    out = {}
    for name, A_tr, A_v in rows:
        out[name] = {}
        for fname, F_tr, F_v in facs:
            r2 = ridge_r2(A_tr, F_tr, A_v, F_v)
            out[name][fname] = float(np.clip(r2.mean(), -1.0, 1.0))
    return out


def idmat_arm(blocks_tr, blocks_v, fac_tr, fac_v, arm):
    if arm == "raw":
        raise RuntimeError("use idmat_raw")
    if arm == "monolithic":
        rows = [
            ("mod1_core", blocks_tr["z1"], blocks_v["z1"]),
            ("mod2_core", blocks_tr["z2"], blocks_v["z2"]),
        ]
    else:
        rows = [
            ("mod1_core", blocks_tr["c1"], blocks_v["c1"]),
            ("mod2_core", blocks_tr["c2"], blocks_v["c2"]),
            ("u1", blocks_tr["u1"], blocks_v["u1"]),
            ("u2", blocks_tr["u2"], blocks_v["u2"]),
        ]
    return _idmat_from_rows(rows, fac_tr, fac_v)
