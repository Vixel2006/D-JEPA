"""Experiment drivers.

Use the package attributes lazily so importing :mod:`pidjepa` does not pull in
the Hugging Face stack::

    from pidjepa.experiments import synthetic
    synthetic.run()
"""

from __future__ import annotations

from importlib import import_module

_EXPERIMENTS = {"clevr", "multimodal", "synthetic"}


def __getattr__(name: str):
    if name in _EXPERIMENTS:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(name)


__all__ = sorted(_EXPERIMENTS)
