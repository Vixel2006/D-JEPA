"""Fixed synthetic-benchmark metadata (tasks, arms, and paper palette).

These values describe the experiment itself; user-tunable hyperparameters live
in the YAML files under ``configs/``.
"""

from __future__ import annotations

PAL = {
    "blue": "#2E5EAA",
    "bluefill": "#EAF1FB",
    "orange": "#C56A12",
    "orangefill": "#FDF0E3",
    "purple": "#6D4AA5",
    "purplefill": "#F2ECFA",
    "gray": "#5D6673",
    "grayfill": "#F4F6F8",
    "red": "#B03A2E",
    "green": "#2E7D32",
}

ARM_COLORS = {
    "raw": PAL["gray"],
    "alignment_only": PAL["red"],
    "monolithic": "#8A6D3B",
    "djepa": PAL["blue"],
    "no_indep": "#5B8DBE",
    "no_rec": "#7E57C2",
    "joint_sigreg": PAL["orange"],
    "mse_align": "#A04000",
    "cross_mod_indep": PAL["green"],
}

ARM_LABELS = {
    "raw": "Raw",
    "alignment_only": "Alignment-only",
    "monolithic": "Monolithic",
    "djepa": "D-JEPA (Full)",
    "no_indep": "No-Indep",
    "no_rec": "No-Rec",
    "joint_sigreg": "Joint SIGReg",
    "mse_align": "MSE Align",
    "cross_mod_indep": "Cross-Mod Indep",
}

TASKS = ["shared", "priv_v", "priv_t", "synergy"]

TASK_LABELS = {
    "shared": "Shared",
    "priv_v": "Private Vis",
    "priv_t": "Private Txt",
    "synergy": "Synergy",
}

TASK_CHANCE = {"shared": 25.0, "priv_v": 25.0, "priv_t": 25.0, "synergy": 50.0}

PID_ARMS = ["raw", "alignment_only", "monolithic", "djepa"]

__all__ = [
    "PAL",
    "ARM_COLORS",
    "ARM_LABELS",
    "TASKS",
    "TASK_LABELS",
    "TASK_CHANCE",
    "PID_ARMS",
]
