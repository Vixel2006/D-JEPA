from __future__ import annotations

import math

import numpy as np
import torch

from ...models.flows import CondRealNVP
from ...utils.runtime import set_seed
from .probes import _probe_code


def _mi_bits(x: np.ndarray, y: np.ndarray) -> float:
    """Empirical MI (bits) between two integer label vectors, debiased with
    the Miller-Madow analytic correction (r-1)(c-1)/(2 N ln 2)."""
    n = len(x)
    ux, ix = np.unique(x, return_inverse=True)
    uy, iy = np.unique(y, return_inverse=True)
    M = np.zeros((len(ux), len(uy)))
    np.add.at(M, (ix, iy), 1.0)
    P = M / n
    Px, Py = P.sum(1), P.sum(0)
    mask = P > 0
    mi = float((P[mask] * np.log2(P[mask] / (Px[:, None] * Py[None, :])[mask])).sum())
    corr = (len(ux) - 1) * (len(uy) - 1) / (2.0 * n * math.log(2.0))
    return max(mi - corr, 0.0)


def _specific_info_bits(s: np.ndarray, y: np.ndarray, yval: int) -> float:
    """I(y=yval; S) = sum_s p(s|y) log2 p(s|y)/p(s), Miller-Madow debiased."""
    sel = y == yval
    n_y = sel.sum()
    if n_y == 0:
        return 0.0
    ps_y = np.bincount(s[sel]) / n_y
    ps = np.bincount(s) / len(s)
    tot = 0.0
    for v in range(len(ps_y)):
        if ps_y[v] > 0 and v < len(ps) and ps[v] > 0:
            tot += ps_y[v] * math.log2(ps_y[v] / ps[v])
    r = int((ps_y > 0).sum())
    corr = (r - 1) / (2.0 * n_y * math.log(2.0))
    return max(tot - corr, 0.0)


def probe_pid_from_probes(
    seed: int, fitted: dict, tok_v: dict, y_v: dict, tasks: list[str]
) -> dict | None:
    """Probe-PID from the task probes' own predictions.

    Each stream is discretized by its (frozen) fusion probe's output code
    (argmax label x median-split confidence bin); the joint information
    I(Y; S1, S2) is read off the JOINT probe's code (so it reflects what the
    joint stream can transmit beyond the quantized single streams), and the
    atoms follow the Williams-Beer I_min decomposition with Miller-Madow
    debiasing::

        Red   = sum_y p(y) min(I_spec(y; S1'), I_spec(y; S2'))
        Unq_i = I(Y; S_i') - Red
        Syn   = I(Y; S12') - Red - Unq_1 - Unq_2

    A permuted-pair null is reported alongside as a spurious-synergy control.
    """
    out: dict = {}
    rng = np.random.default_rng(seed)
    for task in tasks:
        y = y_v[task]
        c1 = _probe_code(fitted[("v", task)].predict_logits(tok_v["v"]))
        c2 = _probe_code(fitted[("t", task)].predict_logits(tok_v["t"]))
        c12 = _probe_code(fitted[("joint", task)].predict_logits(tok_v["joint"]))
        I1, I2, I12 = _mi_bits(c1, y), _mi_bits(c2, y), _mi_bits(c12, y)
        py = np.bincount(y) / len(y)

        def _red(a, b):
            return sum(
                py[yv]
                * min(
                    _specific_info_bits(a, y, yv),
                    _specific_info_bits(b, y, yv),
                )
                for yv in range(len(py))
                if py[yv] > 0
            )

        red = _red(c1, c2)
        unq1, unq2 = max(I1 - red, 0.0), max(I2 - red, 0.0)
        syn = max(I12 - red - unq1 - unq2, 0.0)
        perm = rng.permutation(len(y))
        nred = _red(c1, c2[perm])
        nsyn = max(
            _mi_bits(c12[perm], y)
            - nred
            - max(_mi_bits(c1[perm], y) - nred, 0.0)
            - max(_mi_bits(c2, y) - nred, 0.0),
            0.0,
        )
        out[task] = {
            "red": red,
            "unq1": unq1,
            "unq2": unq2,
            "syn": syn,
            "total": I12,
            "null_syn": nsyn,
            "null_red": nred,
        }
    return out


def _fit_flow_nll(cfg, seed, S_tr, T_tr, S_v, T_v, device) -> float:
    """Mean val NLL of p(T | S) (nats). S == None -> unconditional p(T)."""
    set_seed(20_000 + seed)
    t_mu, t_sd = T_tr.mean(0), np.maximum(T_tr.std(0), 1e-6)
    Ttr = torch.from_numpy(((T_tr - t_mu) / t_sd).astype(np.float32)).to(device)
    Tva = torch.from_numpy(((T_v - t_mu) / t_sd).astype(np.float32)).to(device)
    if S_tr is not None:
        s_mu, s_sd = S_tr.mean(0), np.maximum(S_tr.std(0), 1e-6)
        Str = torch.from_numpy(((S_tr - s_mu) / s_sd).astype(np.float32)).to(device)
        Sva = torch.from_numpy(((S_v - s_mu) / s_sd).astype(np.float32)).to(device)
    else:
        Str = Sva = None
    flow = CondRealNVP(
        T_tr.shape[1],
        0 if S_tr is None else S_tr.shape[1],
        cfg["flow_hidden"],
        cfg["flow_layers"],
    ).to(device)
    opt = torch.optim.Adam(flow.parameters(), lr=cfg["flow_lr"])
    n = len(Ttr)
    bs = min(cfg["flow_batch"], n)
    for ep in range(cfg["flow_epochs"]):
        flow.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i : i + bs]
            loss = flow.nll(Ttr[idx], None if Str is None else Str[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    flow.eval()
    with torch.no_grad():
        nll = []
        for i in range(0, len(Tva), 2048):
            nll.append(
                flow.nll(
                    Tva[i : i + 2048], None if Sva is None else Sva[i : i + 2048]
                ).cpu()
            )
    return float(torch.cat(nll).mean())


def flow_pid_arm(
    cfg,
    seed,
    blocks_tr,
    blocks_v,
    X1tr,
    X2tr,
    X1v,
    X2v,
    fac_tr,
    fac_v,
    arm,
    device,
    marg_nll_cache: dict,
) -> dict | None:
    """Flow-PID on the continuous shared target T = z_s.

    I_k = H(T) - H(T | S_k) in bits via val NLL of small conditional
    RealNVPs; redundancy Red = I1 + I2 - I12, synergy Syn = I12 - max(I1, I2).
    """
    if not cfg["run_flow"]:
        return None
    T_tr, T_v = fac_tr["z_s"], fac_v["z_s"]
    if seed not in marg_nll_cache:
        marg_nll_cache[seed] = _fit_flow_nll(cfg, seed, None, T_tr, None, T_v, device)
    h_marg = marg_nll_cache[seed]
    ln2 = math.log(2.0)
    out = {}
    for name, (s1_tr, s1_v, s2_tr, s2_v) in stream_sets_for(
        arm, blocks_tr, blocks_v, X1tr, X2tr, X1v, X2v
    ).items():
        n1 = _fit_flow_nll(cfg, seed, s1_tr, T_tr, s1_v, T_v, device)
        n2 = _fit_flow_nll(cfg, seed, s2_tr, T_tr, s2_v, T_v, device)
        n12 = _fit_flow_nll(
            cfg,
            seed,
            np.concatenate([s1_tr, s2_tr], 1),
            T_tr,
            np.concatenate([s1_v, s2_v], 1),
            T_v,
            device,
        )
        I1 = max((h_marg - n1) / ln2, 0.0)
        I2 = max((h_marg - n2) / ln2, 0.0)
        I12 = max((h_marg - n12) / ln2, 0.0)
        out[name] = {
            "I1": I1,
            "I2": I2,
            "I12": I12,
            "red": max(I1 + I2 - I12, 0.0),
            "syn": max(I12 - max(I1, I2), 0.0),
        }
    return out


def stream_sets_for(arm, blocks_tr, blocks_v, X1tr, X2tr, X1v, X2v):
    """(name -> (S1_train, S1_val, S2_train, S2_val)) for Flow-PID."""
    out = {}
    if arm == "raw":
        out["full"] = (
            X1tr.reshape(len(X1tr), -1),
            X1v.reshape(len(X1v), -1),
            X2tr.reshape(len(X2tr), -1),
            X2v.reshape(len(X2v), -1),
        )
    elif arm == "monolithic":
        out["full"] = (
            blocks_tr["z1"],
            blocks_v["z1"],
            blocks_tr["z2"],
            blocks_v["z2"],
        )
    else:
        out["full"] = (
            blocks_tr["z1"],
            blocks_v["z1"],
            blocks_tr["z2"],
            blocks_v["z2"],
        )
        if arm == "djepa":
            out["core"] = (
                blocks_tr["c1"],
                blocks_v["c1"],
                blocks_tr["c2"],
                blocks_v["c2"],
            )
            out["fiber"] = (
                blocks_tr["u1"],
                blocks_v["u1"],
                blocks_tr["u2"],
                blocks_v["u2"],
            )
    return out
