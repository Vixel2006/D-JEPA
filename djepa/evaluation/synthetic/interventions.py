from __future__ import annotations

import numpy as np

from ...spec import TASKS
from .features import bundle_tokens


def fiber_swap_arm(probes_joint, blocks_v, X1v, X2v, arm, tasks=TASKS) -> dict:
    """Replace one subspace block with an independent donor's block; report
    the prediction flip rate of the frozen joint fusion probe."""
    donor = (np.arange(len(X1v)) + 7) % len(X1v)
    swap_blocks = (
        ["c1", "u1", "c2", "u2"] if arm not in ("raw", "monolithic") else ["z1", "z2"]
    )
    out = {}
    for task in tasks:
        fp = probes_joint[task]
        base_tokens = bundle_tokens(blocks_v, X1v, X2v, arm, "joint")
        p0 = fp.predict(base_tokens)
        out[task] = {}
        for blk in swap_blocks:
            b2 = dict(blocks_v)
            b2[blk] = blocks_v[blk][donor]
            tokens = bundle_tokens(b2, X1v, X2v, arm, "joint")
            out[task][blk] = float(np.mean(fp.predict(tokens) != p0) * 100.0)
    return out
