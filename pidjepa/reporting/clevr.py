"""Markdown summary export for CLEVR runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _fmt_ms(vals: list[float]) -> str:
    vals = [
        v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))
    ]
    return f"{np.mean(vals):.2f} ± {np.std(vals):.2f}" if vals else "—"


def export_summary(all_results: dict, cfg: dict, out_dir: Path):
    variants = [v for v in cfg["variants"] if all_results.get(v)]
    if not variants:
        return

    def cell(v: str, key: str) -> str:
        return _fmt_ms([r["metrics"].get(key) for r in all_results[v]])

    lines = ["# CLEVR downstream (Linear + 2-Layer MLP Probes)", ""]
    for pfx, title in (
        ("", "Linear Probes"),
        ("mlp/", "2-Layer MLP Probes (Captures Synergy)"),
    ):
        lines += [
            f"## {title}",
            "",
            "| Probe | " + " | ".join(variants) + " |",
            "|---" * (len(variants) + 1) + "|",
        ]
        for key in [
            "full",
            "vision_only",
            "text_only",
            "c_only",
            "u_only",
            "raw_ceiling",
            "synergy_gap",
            "full/count",
            "full/attribute",
            "full/yesno",
            "abl/u_zero",
            "abl/u_shuf",
            "abl/c_zero",
            "abl/c_shuf",
        ]:
            lines.append(
                f"| {pfx}{key} | "
                + " | ".join(cell(v, f"{pfx}{key}") for v in variants)
                + " |"
            )
        lines.append("")

    (out_dir / f"{cfg['dataset']}_results.md").write_text("\n".join(lines))

    print("\n================ SEED SUMMARY (CLEVR accuracy, %) ================")
    for pfx, title in (("", "Linear"), ("mlp/", "MLP (Synergy)")):
        print(f"\n[{title}]")
        for key in [
            "full",
            "vision_only",
            "text_only",
            "c_only",
            "u_only",
            "raw_ceiling",
            "synergy_gap",
            "full/count",
            "full/attribute",
            "full/yesno",
        ]:
            print(
                f"  {pfx}{key:14s}: "
                + " | ".join(f"{v}={cell(v, f'{pfx}{key}')}" for v in variants)
            )
