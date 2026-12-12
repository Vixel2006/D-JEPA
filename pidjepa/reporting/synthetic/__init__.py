"""Aggregation, figures, and summaries for the synthetic benchmark."""

from __future__ import annotations

from .aggregate import (
    aggregate,
    aggregate_sweep,
)
from .figures import (
    make_figures,
)
from .summary import (
    build_summary,
)

__all__ = [
    "aggregate",
    "aggregate_sweep",
    "build_summary",
    "make_figures",
]
