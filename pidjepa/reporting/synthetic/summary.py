"""Markdown headline summary for the synthetic benchmark."""

from __future__ import annotations


def build_summary(cfg: dict, agg: dict) -> str:
    m = agg.get("main", {})
    lines = ["# Synthetic benchmark summary (auto-generated)", ""]
    if {"raw", "alignment_only", "monolithic", "djepa"} <= set(m):
        d, a, r = m["djepa"], m["alignment_only"], m["raw"]
        lines += [
            "## Headline (Table 1, mean +/- std over "
            f"{len(cfg['seeds'])} seeds {cfg['seeds']})",
            "",
            f"- Shared: D-JEPA {d['shared'][0]:.2f} +/- {d['shared'][1]:.2f}% "
            f"vs Alignment-only {a['shared'][0]:.2f} +/- {a['shared'][1]:.2f}% "
            f"(Raw {r['shared'][0]:.2f}%)",
            f"- Private Vis: D-JEPA {d['priv_v'][0]:.2f} vs "
            f"Alignment-only {a['priv_v'][0]:.2f} (Raw {r['priv_v'][0]:.2f}%)",
            f"- Private Txt: D-JEPA {d['priv_t'][0]:.2f} vs "
            f"Alignment-only {a['priv_t'][0]:.2f} (Raw {r['priv_t'][0]:.2f}%)",
            f"- Synergy: D-JEPA {d['synergy'][0]:.2f} +/- {d['synergy'][1]:.2f}% "
            f"vs Alignment-only {a['synergy'][0]:.2f} +/- {a['synergy'][1]:.2f}% "
            f"(Raw ceiling {r['synergy'][0]:.2f} +/- {r['synergy'][1]:.2f}%)",
            f"- Monolithic Private Txt (coordinate conflict): "
            f"{m['monolithic']['priv_t'][0]:.2f} +/- {m['monolithic']['priv_t'][1]:.2f}%",
            f"- Synergy gap (joint - max(v,t)): Raw {r['gap'][0]:+.2f}, "
            f"Alignment-only {a['gap'][0]:+.2f}, D-JEPA {d['gap'][0]:+.2f} pp",
        ]
    st = agg.get("stats", {})
    if "djepa_vs_alignment" in st:
        lines += ["", "## Paired D-JEPA vs Alignment-only (joint condition)"]
        for t, e in st["djepa_vs_alignment"].items():
            bci = e["bootstrap_ci_pp"]
            txt = (
                f"- {t}: {e['mean_pp']:+.2f} pp "
                f"(bootstrap 95% CI [{bci[0]:.2f}, {bci[1]:.2f}])"
            )
            if e.get("t_ci_pp") is not None:
                h = e["t_ci_pp"]
                txt += (
                    f"; over seeds {e['per_seed_pp']} -> t-CI "
                    f"[{e['mean_pp'] - h:.2f}, {e['mean_pp'] + h:.2f}]"
                )
            lines.append(txt)
    if "synergy_recovery" in st:
        e = st["synergy_recovery"]
        lines += [
            "",
            "## Synergy-gap recovery",
            f"- Raw gap {e['raw_gap_pp']:+.2f} pp, Alignment-only "
            f"{e['alignment_gap_pp']:+.2f} pp, D-JEPA {e['djepa_gap_pp']:+.2f} pp",
            f"- Recovered {e['recovered_pp']:+.2f} pp "
            f"({100 * e['recovery_fraction']:.0f}% of the raw gap)"
            if e["recovery_fraction"] is not None
            else "- Recovery: n/a",
        ]
    if agg.get("swap"):
        lines += ["", "## Fiber-swap flip rates (%) (D-JEPA Full)"]
        for t, e in agg["swap"].items():
            lines.append(
                "- " + t + ": " + ", ".join(f"{b}={v:.1f}" for b, v in e.items())
            )
    if agg.get("sweep"):
        lines += ["", "## Capacity sweep (d_c:d_u)"]
        for k, e in agg["sweep"].items():
            lines.append(
                f"- {k}: Shared {e['shared'][0]:.2f} +/- {e['shared'][1]:.2f}, "
                f"Synergy {e['synergy'][0]:.2f} +/- {e['synergy'][1]:.2f}"
            )
    lines += [
        "",
        "## Files",
        "- synthetic_results.json -- every number (per-seed + aggregated)",
        "- fig_ablations.png/.pdf, fig_capacity_sweep.png/.pdf,",
        "  fig_heatmap_r2.png/.pdf, fig_latent_geometry.png/.pdf",
        "- per-run JSONs under runs/ (resume-safe unless force=True)",
        "",
    ]
    return "\n".join(lines)
