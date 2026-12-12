"""Loss functions and regularizers."""

from __future__ import annotations

from .alignment import (
    cosine_align_loss,
    cosine_infonce_loss,
    mse_align_loss,
)
from .regularization import (
    SIGReg,
    cov_decorr_loss,
    independence_loss,
    variance_loss,
)
from .disentanglement import (
    cov_penalty,
)

__all__ = [
    "SIGReg",
    "cosine_align_loss",
    "cosine_infonce_loss",
    "cov_decorr_loss",
    "cov_penalty",
    "independence_loss",
    "mse_align_loss",
    "variance_loss",
]
