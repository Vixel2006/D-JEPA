"""D-JEPA experiment suite.

The package is organised by responsibility:

* :mod:`pidjepa.config`      -- YAML loading and override merging
* :mod:`pidjepa.data`        -- dataset builders and frozen-feature caches
* :mod:`pidjepa.models`      -- trainable modules (adapters, probes, flows)
* :mod:`pidjepa.losses`      -- alignment and regularization objectives
* :mod:`pidjepa.training`    -- stage-1 pretraining loops
* :mod:`pidjepa.evaluation`  -- downstream probes, retrieval, and audits
* :mod:`pidjepa.reporting`   -- aggregation, tables, figures, summaries
* :mod:`pidjepa.experiments` -- end-to-end drivers

The drivers are available lazily as attributes, so ``from pidjepa import
synthetic`` keeps working without importing the Hugging Face stack up front.
"""

from __future__ import annotations

from importlib import import_module

__version__ = "0.1.0"

_EXPERIMENTS = {"clevr", "multimodal", "synthetic"}


def __getattr__(name: str):
    if name in _EXPERIMENTS:
        return import_module(f"{__name__}.experiments.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["__version__", *sorted(_EXPERIMENTS)]
