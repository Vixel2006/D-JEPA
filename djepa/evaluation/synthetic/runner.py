from __future__ import annotations

import time

import numpy as np

try:
    from sklearn.manifold import TSNE
except Exception:  # pragma: no cover
    TSNE = None

from ...spec import PID_ARMS, TASKS
from ...training.synthetic import pretrain_arm
from .diagnostics import cka_diagnostics, idmat_arm, idmat_raw
from .features import bundle_tokens, extract_blocks
from .interventions import fiber_swap_arm
from .pid import flow_pid_arm, probe_pid_from_probes
from .probes import fit_fusion_probe


def run_single(
    cfg: dict,
    arm: str,
    seed: int,
    data: dict,
    device,
    dc: int | None = None,
    du: int | None = None,
    probe_tasks=None,
    audits: bool = True,
    subspace: bool = False,
    want_tsne: bool = False,
) -> dict:
    """Pretrain (if needed) one arm/seed and run its full evaluation battery."""
    t0 = time.time()
    c = dict(cfg)
    if dc is not None:
        c["d_c"], c["d_u"] = int(dc), int(du)
    tr, va = data["train"], data["val"]
    X1tr, X2tr, X1v, X2v = tr["X1"], tr["X2"], va["X1"], va["X2"]
    y_tr, y_v, fac_tr, fac_v = tr["y"], va["y"], tr["factors"], va["factors"]
    tasks = list(probe_tasks or TASKS)

    blocks_tr = blocks_v = None
    if arm != "raw":
        ema1, ema2 = pretrain_arm(c, arm, seed, data, device)
        blocks_tr = extract_blocks(ema1, ema2, X1tr, X2tr, device)
        blocks_v = extract_blocks(ema1, ema2, X1v, X2v, device)

    conds = ["v", "t", "joint"] + (["c", "u", "c_u1", "c_u2"] if subspace else [])
    acc: dict = {}
    probes_joint: dict = {}
    fitted: dict = {}
    tok_v_by_cond: dict = {}
    preds_store: dict = {}
    for cond in conds:
        tok_tr = bundle_tokens(blocks_tr, X1tr, X2tr, arm, cond)
        tok_v = bundle_tokens(blocks_v, X1v, X2v, arm, cond)
        tok_v_by_cond[cond] = tok_v
        acc[cond] = {}
        for task in tasks:
            n_cls = 2 if task == "synergy" else 4
            fp = fit_fusion_probe(c, tok_tr, y_tr[task], n_cls, device, seed)
            acc[cond][task] = float((fp.predict(tok_v) == y_v[task]).mean() * 100.0)
            if cond in ("v", "t", "joint"):
                fitted[(cond, task)] = fp
            if cond == "joint":
                probes_joint[task] = fp
                if audits and arm in ("alignment_only", "djepa"):
                    preds_store[task] = fp.predict(tok_v).astype(np.int64).tolist()

    out = {
        "arm": arm,
        "seed": seed,
        "acc": acc,
        "gap": {
            t: float(acc["joint"][t] - max(acc["v"][t], acc["t"][t])) for t in tasks
        },
    }
    out["cka"] = cka_diagnostics(c, seed, blocks_v, X1v, X2v, arm)
    if audits:
        if arm in PID_ARMS:
            out["idmat"] = (
                idmat_raw(X1tr, X2tr, X1v, X2v, fac_tr, fac_v)
                if arm == "raw"
                else idmat_arm(blocks_tr, blocks_v, fac_tr, fac_v, arm)
            )
            out["probe_pid"] = probe_pid_from_probes(
                seed, fitted, tok_v_by_cond, y_v, tasks
            )
            out["flow_pid"] = flow_pid_arm(
                c,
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
                marg_nll_cache={},
            )
        if preds_store:
            out["preds"] = preds_store
            out["y_val"] = {t: y_v[t].astype(np.int64).tolist() for t in preds_store}
        if arm == "djepa" and dc is None and probes_joint:
            out["swap"] = fiber_swap_arm(probes_joint, blocks_v, X1v, X2v, arm, tasks)
        if (
            want_tsne
            and arm == "djepa"
            and dc is None
            and TSNE is not None
            and blocks_v is not None
        ):
            n = min(cfg["tsne_n"], len(X1v))
            perp = float(min(cfg["tsne_perplexity"], max(5, n // 4)))
            out["tsne"] = {}
            for blk in ("c1", "c2", "u1", "u2"):
                emb = TSNE(
                    n_components=2,
                    perplexity=perp,
                    init="pca",
                    random_state=0,
                ).fit_transform(blocks_v[blk][:n])
                out["tsne"][blk] = np.asarray(emb, dtype=np.float32).tolist()
            out["tsne_labels"] = {
                t: y_v[t][:n].astype(np.int64).tolist()
                for t in ("shared", "priv_v", "priv_t")
            }
    out["seconds"] = round(time.time() - t0, 1)
    return out
