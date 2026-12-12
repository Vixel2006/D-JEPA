#!/usr/bin/env python
"""Entry point for D-JEPA training and experiments.

Examples
--------
    python main.py synthetic
    python main.py synthetic --config configs/synthetic.yaml --smoke
    python main.py clevr --config configs/clevr.yaml
    python main.py multimodal --config configs/mm_imdb.yaml

Every value in the selected YAML file can be overridden on the command line
with ``--set KEY=VALUE``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from pidjepa.config import load_config


def parse_sets(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        out[key.strip()] = yaml.safe_load(raw)
    return out


def add_common(parser: argparse.ArgumentParser, *, with_device: bool = True):
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config file (default: configs/<experiment>.yaml).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Override the output directory.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Override the seed list.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        help="Override the variant list (arms for the synthetic benchmark).",
    )
    parser.add_argument(
        "--set",
        dest="sets",
        action="append",
        metavar="KEY=VALUE",
        help="Override any YAML key; may be repeated.",
    )
    if with_device:
        parser.add_argument(
            "--device",
            choices=["auto", "cuda", "cpu"],
            help="Torch device (synthetic only).",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "D-JEPA training and experiments: synthetic benchmark, CLEVR, "
            "MM-IMDb / Flickr30K."
        ),
    )
    sub = parser.add_subparsers(dest="experiment", required=True)

    p_syn = sub.add_parser(
        "synthetic", help="Synthetic shared/private-factor benchmark + ablations."
    )
    add_common(p_syn)
    p_syn.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small one-seed end-to-end check.",
    )

    p_clevr = sub.add_parser(
        "clevr", help="CLEVR: stream the zip, cache features, train + probe."
    )
    add_common(p_clevr, with_device=False)
    p_clevr.add_argument(
        "--selftest",
        action="store_true",
        help="Use the tiny synthetic CLEVR cache instead of downloading data.",
    )

    p_mm = sub.add_parser(
        "multimodal", help="MM-IMDb classification or Flickr30K retrieval."
    )
    add_common(p_mm, with_device=False)
    p_mm.add_argument(
        "--dataset",
        choices=["mm_imdb", "flickr30k"],
        help="Dataset to train/evaluate (selects configs/<dataset>.yaml).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = parse_sets(args.sets)

    if args.out_dir is not None:
        key = "out_dir" if args.experiment == "synthetic" else "output_dir"
        overrides[key] = str(args.out_dir)
    if args.seeds is not None:
        overrides["seeds"] = args.seeds
    if args.variants is not None:
        key = "arms" if args.experiment == "synthetic" else "variants"
        overrides[key] = args.variants

    if args.experiment == "synthetic":
        if args.device is not None:
            overrides["device"] = args.device
        if args.smoke:
            overrides["smoke"] = True
        cfg = load_config("synthetic", overrides, path=args.config)
        from pidjepa.experiments.synthetic import run

    elif args.experiment == "clevr":
        if args.selftest:
            overrides["selftest"] = True
        cfg = load_config("clevr", overrides, path=args.config)
        from pidjepa.experiments.clevr import run

    elif args.experiment == "multimodal":
        if args.dataset is not None:
            overrides["dataset"] = args.dataset
        cfg = load_config("multimodal", overrides, path=args.config)
        from pidjepa.experiments.multimodal import run

    else:  # pragma: no cover - argparse enforces the choices
        raise AssertionError(f"unhandled experiment {args.experiment!r}")

    run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
