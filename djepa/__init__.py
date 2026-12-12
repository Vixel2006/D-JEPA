"""D-JEPA experiment suite.

The package is organised by responsibility:

* :mod:`djepa.config`      -- YAML loading and override merging
* :mod:`djepa.data`        -- dataset builders and frozen-feature caches
* :mod:`djepa.models`      -- trainable modules (adapters, probes, flows)
* :mod:`djepa.losses`      -- alignment and regularization objectives
* :mod:`djepa.training`    -- stage-1 pretraining loops
* :mod:`djepa.evaluation`  -- downstream probes, retrieval, and audits
* :mod:`djepa.reporting`   -- aggregation, tables, figures, summaries
* :mod:`djepa.experiments` -- end-to-end drivers

The drivers are available lazily as attributes, so ``from djepa import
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
