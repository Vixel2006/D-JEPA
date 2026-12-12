from __future__ import annotations

import math

import numpy as np


def t_ci95(vals):
    """95% t-CI half-width for n<=3 seeds (df = n-1)."""
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    if n < 2:
        return 0.0
    tcrit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n - 1, 1.96)
    return float(tcrit * a.std(ddof=1) / math.sqrt(n))


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return [
        float(a.mean()),
        float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    ]


def paired_bootstrap(diff: np.ndarray, n_boot: int, seed: int = 0):
    """95% percentile bootstrap CI of the mean of per-sample paired diffs."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        means[i] = diff[idx].mean()
    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]
