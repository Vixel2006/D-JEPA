"""Paper figures for the synthetic benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...spec import (
    ARM_COLORS,
    ARM_LABELS,
    PAL,
    TASK_CHANCE,
    TASK_LABELS,
    TASKS,
)


def make_figures(cfg: dict, agg: dict, per_run: dict, out_dir: Path):
    if not cfg["run_figures"]:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 110,
        }
    )
    m = agg["main"]

    # ---- fig_ablations ------------------------------------------------------
    order = [
        "raw",
        "alignment_only",
        "monolithic",
        "djepa",
        "no_indep",
        "no_rec",
        "joint_sigreg",
        "mse_align",
        "cross_mod_indep",
    ]
    arms = [a for a in order if a in m]
    fig, ax = plt.subplots(figsize=(7.0, 2.7), constrained_layout=True)
    W = 0.86 / len(arms)
    for i, arm in enumerate(arms):
        xs = np.arange(len(TASKS)) - 0.43 + W * (i + 0.5)
        ys = [m[arm][t][0] for t in TASKS]
        es = [m[arm][t][1] for t in TASKS]
        ax.bar(
            xs,
            ys,
            width=W * 0.92,
            yerr=es,
            error_kw={"lw": 0.8},
            color=ARM_COLORS[arm],
            alpha=1.0
            if arm in ("raw", "alignment_only", "monolithic", "djepa")
            else 0.65,
            label=ARM_LABELS[arm],
        )
    ax.axhline(25.0, color="gray", lw=0.7, ls=":")
    ax.axhline(50.0, color="gray", lw=0.7, ls=":")
    ax.set_xticks(range(len(TASKS)))
    ax.set_xticklabels([TASK_LABELS[t] for t in TASKS])
    ax.set_ylabel("Val accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(
        ncol=5,
        fontsize=6.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
    )
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_ablations.{ext}", dpi=300)
    plt.close(fig)

    # ---- fig_capacity_sweep ---------------------------------------------------
    sw = agg.get("sweep") or {}
    if sw:
        xs = [int(k.split(":")[1]) for k in sw]
        order2 = np.argsort(xs)
        xs = [xs[i] for i in order2]
        keys = [list(sw.keys())[i] for i in order2]
        fig, ax = plt.subplots(figsize=(4.0, 2.8), constrained_layout=True)
        for task, col, lab in (
            ("shared", PAL["blue"], "Shared"),
            ("synergy", PAL["purple"], "Synergy"),
        ):
            ys = np.array([sw[k][task][0] for k in keys])
            es = np.array([sw[k][task][1] for k in keys])
            ax.plot(xs, ys, "-o", color=col, label=lab, ms=3.5, lw=1.4)
            ax.fill_between(xs, ys - es, ys + es, color=col, alpha=0.15, lw=0)
            if "raw" in m:
                ax.axhline(m["raw"][task][0], color=col, ls="--", lw=0.9, alpha=0.6)
            ax.axhline(TASK_CHANCE[task], color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Fiber capacity $d_u$  ($d_c + d_u = 64$)")
        ax.set_ylabel("Val accuracy (%)")
        ax.legend(loc="center right", fontsize=7)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"fig_capacity_sweep.{ext}", dpi=300)
        plt.close(fig)

    # ---- fig_heatmap_r2 ----------------------------------------------------------
    idm = agg.get("idmat", {}).get("djepa")
    if idm:
        rows = ["mod1_core", "mod2_core", "u1", "u2"]
        row_labels = ["$c_1$", "$c_2$", "$u_1$", "$u_2$"]
        cols = ["shared", "priv_v", "priv_t"]
        M = np.array([[idm[r][c] for c in cols] for r in rows])
        fig, ax = plt.subplots(figsize=(3.1, 2.6), constrained_layout=True)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["shared", "priv_v", "priv_t"])
        ax.set_yticks(range(4))
        ax.set_yticklabels(row_labels)
        for i in range(4):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{M[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if M[i, j] > 0.55 else "black",
                )
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("held-out $R^2$", fontsize=7)
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"fig_heatmap_r2.{ext}", dpi=300)
        plt.close(fig)

    # ---- fig_latent_geometry --------------------------------------------------------
    ts = None
    for s in cfg["seeds"]:
        r = per_run.get(("djepa", s))
        if r and "tsne" in r:
            ts = r
            break
    if ts:
        panels = [
            ("c1", "shared", "(a) Shared core $c_1$", PAL["blue"]),
            ("c2", "shared", "(b) Shared core $c_2$", PAL["blue"]),
            ("u1", "priv_v", "(c) Private fiber $u_1$", PAL["orange"]),
            ("u2", "priv_t", "(d) Private fiber $u_2$", PAL["orange"]),
        ]
        fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), constrained_layout=True)
        for ax, (blk, lab, title, col) in zip(axes, panels):
            E = np.asarray(ts["tsne"][blk])
            y = np.asarray(ts["tsne_labels"][lab])
            for k in np.unique(y):
                ax.scatter(
                    E[y == k, 0],
                    E[y == k, 1],
                    s=4,
                    alpha=0.7,
                    color=plt.cm.tab10(int(k)),
                    lw=0,
                )
            ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"fig_latent_geometry.{ext}", dpi=300)
        plt.close(fig)
