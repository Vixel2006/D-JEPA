"""YAML configuration loading and override merging.

The repository-level ``configs/*.yaml`` files are the single source of truth
for experiment defaults.  Drivers call :func:`load_config` so that a Python
call such as ``synthetic.run({"epochs": 5})`` still receives every other
default from YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"

_EXPERIMENTS = {"synthetic", "clevr"}
_MULTIMODAL_DATASETS = {"mm_imdb", "flickr30k"}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got {type(data).__name__}: {path}")
    return data


def default_config_path(experiment: str, dataset: str | None = None) -> Path:
    if experiment == "multimodal":
        name = dataset or "mm_imdb"
        if name not in _MULTIMODAL_DATASETS:
            raise ValueError(
                f"Unknown multimodal dataset {name!r}; "
                f"choose from {sorted(_MULTIMODAL_DATASETS)}"
            )
        return CONFIG_DIR / f"{name}.yaml"
    if experiment not in _EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r}")
    return CONFIG_DIR / f"{experiment}.yaml"


def _auto_cache_dir() -> str:
    return (
        "/kaggle/tmp/feat_cache" if Path("/kaggle/tmp").exists() else "runs/feat_cache"
    )


def load_config(
    experiment: str,
    overrides: dict[str, Any] | None = None,
    *,
    path: str | Path | None = None,
) -> dict:
    """Load standard defaults, then a YAML file, then runtime overrides."""
    overrides = dict(overrides or {})
    custom = read_yaml(Path(path).expanduser()) if path is not None else {}
    dataset = overrides.get("dataset", custom.get("dataset"))
    cfg = read_yaml(default_config_path(experiment, dataset))
    if custom:
        cfg = deep_merge(cfg, custom)
    cfg = deep_merge(cfg, overrides)
    if experiment in {"clevr", "multimodal"} and not cfg.get("cache_dir"):
        cfg["cache_dir"] = _auto_cache_dir()
    return cfg


__all__ = [
    "CONFIG_DIR",
    "deep_merge",
    "read_yaml",
    "default_config_path",
    "load_config",
]
