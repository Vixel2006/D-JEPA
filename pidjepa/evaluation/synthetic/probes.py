from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from ...models.probes import FusionProbe
from ...utils.runtime import set_seed


class _Std:
    """Per-slot standardizer fitted on train features."""

    def __init__(self, X: np.ndarray):
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-8)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd


class FittedProbe:
    def __init__(self, probe, stds, device):
        self.probe, self.stds, self.device = probe.eval(), stds, device

    @torch.no_grad()
    def _forward(self, tokens: list[np.ndarray]) -> torch.Tensor:
        ts = [
            torch.from_numpy(s(t)).to(self.device).float()
            for s, t in zip(self.stds, tokens)
        ]
        outs = []
        for i in range(0, len(ts[0]), 2048):
            outs.append(self.probe([t[i : i + 2048] for t in ts]))
        return torch.cat(outs)

    @torch.no_grad()
    def predict(self, tokens: list[np.ndarray]) -> np.ndarray:
        return self._forward(tokens).argmax(dim=1).cpu().numpy()

    @torch.no_grad()
    def predict_logits(self, tokens: list[np.ndarray]) -> np.ndarray:
        return self._forward(tokens).cpu().numpy()


def _probe_code(logits: np.ndarray) -> np.ndarray:
    """Discretize a probe's output into (argmax label) x (confidence bin)."""
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)
    am = p.argmax(axis=1)
    conf = p.max(axis=1)
    hi = (conf > np.median(conf)).astype(np.int64)
    return am * 2 + hi


def fit_fusion_probe(cfg, tok_tr, y_tr, n_classes, device, seed) -> FittedProbe:
    """Train Phi_attn on frozen features (best-epoch selection on a train
    held-out split; the val set is never used for selection)."""
    set_seed(10_000 + seed)
    stds = [_Std(t) for t in tok_tr]
    n = len(y_tr)
    n_hold = 0 if n < 2 else min(n - 1, max(256, n // 10))
    rng = np.random.default_rng(seed)
    hold = rng.permutation(n)[:n_hold]
    fitm = np.ones(n, dtype=bool)
    fitm[hold] = False

    T_all = [torch.from_numpy(s(t)).to(device).float() for s, t in zip(stds, tok_tr)]
    fit_idx = torch.from_numpy(np.where(fitm)[0]).to(device)
    hold_idx = torch.from_numpy(hold).to(device)
    T_fit = [t[fit_idx] for t in T_all]
    T_hold = [t[hold_idx] for t in T_all]
    y_fit = torch.from_numpy(y_tr[fitm]).to(device)
    y_hold = torch.from_numpy(y_tr[hold]).to(device)

    probe = FusionProbe(
        [t.shape[1] for t in tok_tr],
        n_classes,
        cfg["d_fuse"],
        cfg["probe_nhead"],
        cfg["probe_depth"],
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=cfg["probe_lr"], weight_decay=1e-4)
    nf = int(fitm.sum())
    bs = max(1, min(cfg["probe_batch"], nf))
    steps_ep = max(1, nf // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["probe_epochs"] * steps_ep
    )
    best_acc, best_state = -1.0, None
    for ep in range(cfg["probe_epochs"]):
        probe.train()
        perm = torch.randperm(nf, device=device)
        for i in range(0, nf - bs + 1, bs):
            idx = perm[i : i + bs]
            logits = probe([t[idx] for t in T_fit])
            loss = F.cross_entropy(logits, y_fit[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if n_hold:
            probe.eval()
            with torch.no_grad():
                acc = float(
                    (probe([t for t in T_hold]).argmax(1) == y_hold).float().mean()
                )
            if acc >= best_acc:
                best_acc = acc
                best_state = deepcopy(probe.state_dict())
    if best_state is not None:
        probe.load_state_dict(best_state)
    return FittedProbe(probe, stds, device)
