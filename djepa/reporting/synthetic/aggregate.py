"""Aggregate per-run synthetic results and compute paper statistics."""

from __future__ import annotations

import numpy as np

from ...spec import PID_ARMS, TASKS
from ...utils.stats import mean_std, paired_bootstrap, t_ci95


def _sel(runs, arm, seeds):
    return [runs[(arm, s)] for s in seeds if (arm, s) in runs]


def _acc(rs, cond, task):
    return mean_std([r["acc"][cond][task] for r in rs if cond in r["acc"]])


def _gap(rs, task):
    vals = [r["gap"][task] for r in rs if "gap" in r]
    return mean_std(vals) if vals else None


def aggregate(cfg: dict, runs: dict) -> dict:
    seeds = cfg["seeds"]
    arms_found = [
        a
        for a in (
            "raw",
            "alignment_only",
            "monolithic",
            "djepa",
            "no_indep",
            "no_rec",
            "joint_sigreg",
            "mse_align",
            "cross_mod_indep",
        )
        if any(k[0] == a for k in runs)
    ]
    agg = {
        "main": {},
        "per_condition": {},
        "subspace": {},
        "idmat": {},
        "probe_pid": {},
        "flow_pid": {},
        "swap": {},
        "sweep": {},
        "stats": {},
    }
    # ---- main table -------------------------------------------------------
    for arm in arms_found:
        rs = _sel(runs, arm, seeds)
        if not rs:
            continue
        ent = {t: _acc(rs, "joint", t) for t in TASKS}
        ent["v"] = {t: _acc(rs, "v", t) for t in TASKS if "v" in rs[0]["acc"]}
        ent["t"] = {t: _acc(rs, "t", t) for t in TASKS if "t" in rs[0]["acc"]}
        ent["gap"] = _gap(rs, "synergy")
        ck = [r["cka"]["cka_c1_c2"] for r in rs if "cka" in r]
        ku = [r["cka"]["cka_u1_u2"] for r in rs if "cka" in r]
        kn = [r["cka"]["cka_null"] for r in rs if "cka" in r]
        ent["cka_c"] = float(np.mean(ck)) if ck else None
        ent["cka_u"] = float(np.mean(ku)) if ku else None
        ent["cka_null"] = float(np.mean(kn)) if kn else None
        agg["main"][arm] = ent
        agg["per_condition"][arm] = {
            t: {c: _acc(rs, c, t) for c in ("v", "t", "joint") if c in rs[0]["acc"]}
            for t in TASKS
        }
    # ---- isolated subspace probes (D-JEPA) ---------------------------------
    rs = _sel(runs, "djepa", seeds)
    conds = ["c", "c_u1", "c_u2", "u", "joint"]
    agg["subspace"] = {
        c: {t: _acc(rs, c, t) for t in TASKS} for c in conds if rs and c in rs[0]["acc"]
    }
    # ---- identification matrices -------------------------------------------
    for arm in PID_ARMS:
        rs = _sel(runs, arm, seeds)
        if not rs or "idmat" not in rs[0]:
            continue
        agg["idmat"][arm] = {}
        for row in rs[0]["idmat"]:
            agg["idmat"][arm][row] = {
                f: float(np.mean([r["idmat"][row][f] for r in rs]))
                for f in ("shared", "priv_v", "priv_t")
            }
    # ---- Probe-PID / Flow-PID ----------------------------------------------
    for arm in PID_ARMS:
        rs = _sel(runs, arm, seeds)
        if not rs or "probe_pid" not in rs[0]:
            continue
        agg["probe_pid"][arm] = {
            t: {
                k: float(
                    np.mean(
                        [r["probe_pid"][t][k] for r in rs if k in r["probe_pid"][t]]
                    )
                )
                for k in (
                    "red",
                    "unq1",
                    "unq2",
                    "syn",
                    "total",
                    "null_syn",
                    "null_red",
                )
            }
            for t in TASKS
        }
        if "flow_pid" in rs[0] and rs[0]["flow_pid"]:
            agg["flow_pid"][arm] = {}
            for stream in rs[0]["flow_pid"]:
                agg["flow_pid"][arm][stream] = {
                    k: float(np.mean([r["flow_pid"][stream][k] for r in rs]))
                    for k in ("I1", "I2", "I12", "red", "syn")
                }
    # ---- fiber swap (D-JEPA full) ------------------------------------------
    rs = _sel(runs, "djepa", seeds)
    if rs and "swap" in rs[0]:
        agg["swap"] = {
            t: {
                b: float(np.mean([r["swap"][t][b] for r in rs if "swap" in r]))
                for b in rs[0]["swap"][t]
            }
            for t in rs[0]["swap"]
        }
    # ---- paired stats: D-JEPA vs Alignment-only ----------------------------
    sta = {}
    for task in TASKS:
        d_a, d_j, ys = [], [], []
        for s in seeds:
            a, j = runs.get(("alignment_only", s)), runs.get(("djepa", s))
            if a and j and task in a.get("preds", {}) and task in j.get("preds", {}):
                pa, pj = (
                    np.array(a["preds"][task]),
                    np.array(j["preds"][task]),
                )
                yv = np.array(a["y_val"][task])
                d_a.append(pa == yv)
                d_j.append(pj == yv)
                ys.append(yv)
        if d_a:
            diff = np.mean(np.stack(d_j), 0) - np.mean(np.stack(d_a), 0)
            per_seed = [
                float(dj.mean() - da.mean()) * 100.0 for da, dj in zip(d_a, d_j)
            ]
            sta[task] = {
                "mean_pp": float(diff.mean() * 100.0),
                "per_seed_pp": [round(v, 2) for v in per_seed],
                "t_ci_pp": (round(t_ci95(per_seed), 2) if len(per_seed) > 1 else None),
                "bootstrap_ci_pp": [
                    round(v * 100.0, 2)
                    for v in paired_bootstrap(diff, cfg["bootstrap"], seed=0)
                ],
            }
    agg["stats"]["djepa_vs_alignment"] = sta
    mg = agg["main"]
    if all(a in mg for a in ("raw", "alignment_only", "djepa")):
        rg, ag, dg = (
            mg["raw"]["gap"][0],
            mg["alignment_only"]["gap"][0],
            mg["djepa"]["gap"][0],
        )
        agg["stats"]["synergy_recovery"] = {
            "raw_gap_pp": rg,
            "alignment_gap_pp": ag,
            "djepa_gap_pp": dg,
            "recovered_pp": dg - ag,
            "recovery_fraction": (dg - ag) / (rg - ag) if abs(rg - ag) > 1e-9 else None,
            "raw_ceiling_synergy": mg["raw"]["synergy"][0],
            "djepa_synergy": mg["djepa"]["synergy"][0],
            "alignment_synergy": mg["alignment_only"]["synergy"][0],
        }
    return agg


def aggregate_sweep(cfg, runs, sweep_runs) -> dict:
    seeds = cfg["seeds"]
    out = {}
    for dc, du in cfg["sweep"]:
        rs = (
            [runs[("djepa", s)] for s in seeds if ("djepa", s) in runs]
            if [dc, du] == [cfg["d_c"], cfg["d_u"]]
            else [sweep_runs[(dc, du, s)] for s in seeds if (dc, du, s) in sweep_runs]
        )
        if not rs:
            continue
        out[f"{dc}:{du}"] = {t: _acc(rs, "joint", t) for t in ("shared", "synergy")}
    return out
