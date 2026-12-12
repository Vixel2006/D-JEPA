from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..data.synthetic import generate_synthetic
from ..evaluation.synthetic.runner import run_single
from ..reporting.synthetic.aggregate import aggregate, aggregate_sweep
from ..reporting.synthetic.figures import make_figures
from ..reporting.synthetic.summary import build_summary
from ..spec import PID_ARMS


def _to_py(o):
    if isinstance(o, dict):
        return {str(k): _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return _to_py(o.tolist())
    return o


def run(config: dict | None = None) -> dict:
    cfg = load_config("synthetic", config)
    if cfg.pop("smoke", False):
        cfg.update(
            {
                "seeds": [0],
                "arms": ["raw", "alignment_only", "monolithic", "djepa"],
                "n_train": 1200,
                "n_val": 600,
                "epochs": 6,
                "probe_epochs": 4,
                "flow_epochs": 40,
                "bootstrap": 300,
                "sweep": [[32, 32]],
                "tsne_n": 400,
            }
        )
    dev = cfg["device"]
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    out_dir = Path(cfg["out_dir"])
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[synthetic] device={device} out={out_dir} seeds={cfg['seeds']} "
        f"arms={cfg['arms']}",
        flush=True,
    )

    data = {s: generate_synthetic(s, cfg) for s in cfg["seeds"]}
    runs: dict = {}
    t0 = time.time()
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            path = runs_dir / f"{arm}_seed{seed}.json"
            if path.exists() and not cfg["force"]:
                runs[(arm, seed)] = json.loads(path.read_text())
                print(f"  [{arm}|s{seed}] cached ({path.name})", flush=True)
                continue
            print(f"  [{arm}|s{seed}] running ...", flush=True)
            r = run_single(
                cfg,
                arm,
                seed,
                data[seed],
                device,
                audits=arm in PID_ARMS,
                subspace=(arm == "djepa"),
                want_tsne=(
                    cfg["run_tsne"] and arm == "djepa" and seed == cfg["seeds"][0]
                ),
            )
            runs[(arm, seed)] = r
            path.write_text(json.dumps(_to_py(r)))
    # merge any cached runs from previous invocations (resume-safe)
    for p in sorted(runs_dir.glob("*_seed*.json")):
        if p.name.startswith("sweep_"):
            continue
        try:
            rr = json.loads(p.read_text())
        except Exception:
            continue
        key = (rr.get("arm"), rr.get("seed"))
        if key not in runs and key[0] is not None:
            runs[key] = rr
            print(f"  [{key[0]}|s{key[1]}] merged from cache ({p.name})", flush=True)
    # ---- capacity sweep -----------------------------------------------------
    sweep_runs: dict = {}
    for p in sorted(runs_dir.glob("sweep_*_seed*.json")):
        try:
            rr = json.loads(p.read_text())
        except Exception:
            continue
        dc, du, sd = p.stem.replace("sweep_", "").rsplit("_seed", 1)
        sweep_runs[(int(dc), int(du), int(sd))] = rr
    if cfg["run_sweep"]:
        for dc, du in cfg["sweep"]:
            if [dc, du] == [cfg["d_c"], cfg["d_u"]]:
                continue
            for seed in cfg["seeds"]:
                path = runs_dir / f"sweep_{dc}_{du}_seed{seed}.json"
                if path.exists() and not cfg["force"]:
                    sweep_runs[(dc, du, seed)] = json.loads(path.read_text())
                    continue
                r = run_single(
                    cfg,
                    "djepa",
                    seed,
                    data[seed],
                    device,
                    dc=dc,
                    du=du,
                    probe_tasks=["shared", "synergy"],
                    audits=False,
                    subspace=False,
                    want_tsne=False,
                )
                sweep_runs[(dc, du, seed)] = r
                path.write_text(json.dumps(_to_py(r)))
                print(
                    f"  [sweep {dc}:{du}|s{seed}] shared="
                    f"{r['acc']['joint']['shared']:.2f} "
                    f"synergy={r['acc']['joint']['synergy']:.2f}",
                    flush=True,
                )

    agg = aggregate(cfg, runs)
    agg["sweep"] = aggregate_sweep(cfg, runs, sweep_runs)
    results = {
        "config": {k: v for k, v in cfg.items() if k != "force"},
        "per_run": {f"{a}_seed{s}": r for (a, s), r in runs.items()},
        "aggregate": agg,
    }
    (out_dir / "synthetic_results.json").write_text(json.dumps(_to_py(results)))
    (out_dir / "summary_synthetic.md").write_text(build_summary(cfg, agg))
    make_figures(cfg, agg, runs, out_dir)
    print(f"[synthetic] done in {time.time() - t0:.0f}s -> {out_dir}", flush=True)
    return results
