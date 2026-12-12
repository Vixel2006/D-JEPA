from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ..config import load_config
from ..data.clevr import (
    _cache_dir,
    _load_split,
    _split_cache_complete,
    _write_synthetic_cache,
    build_clevr_splits,
)
from ..evaluation.clevr import evaluate_variant
from ..reporting.clevr import export_summary
from ..training.clevr import pretrain_variant
from ..utils.diagnostics import count_params, flatten_numeric
from ..utils.distributed import _barrier, _init_distributed


def run(config: dict | None = None) -> dict:
    cfg = load_config("clevr", config)
    rank, world, local = _init_distributed()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")

    cache_dir = _cache_dir(cfg)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        dev_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        )
        print(
            f"Device: {device} ({dev_name}) x{world} | Dataset: {cfg['dataset']} "
            f"| Variants: {cfg['variants']}"
        )
        print(f"Cache: {cache_dir} | Output: {out_dir}")

    if cfg["selftest"]:
        if rank == 0:
            _write_synthetic_cache(cfg)
        _barrier()
        backbones = (None, None, None, None)
    else:
        need_extract = any(
            not _split_cache_complete(cache_dir, n) for n in ("corpus", "eval")
        )
        backbones = (None, None, None, None)
        if need_extract:
            if rank == 0:
                print(
                    f"Loading frozen unimodal backbones: {cfg['dinov2_name']} "
                    f"+ {cfg['bert_name']} ..."
                )
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

            img_proc = AutoImageProcessor.from_pretrained(
                cfg["dinov2_name"],
                size={"height": cfg["vis_img_size"], "width": cfg["vis_img_size"]},
            )
            dinov2 = AutoModel.from_pretrained(cfg["dinov2_name"]).to(device).eval()
            tok = AutoTokenizer.from_pretrained(cfg["bert_name"])
            bert = AutoModel.from_pretrained(cfg["bert_name"]).to(device).eval()
            backbones = (img_proc, dinov2, tok, bert)

        t0 = time.time()
        build_clevr_splits(cfg, rank, world, device, backbones)
        if rank == 0:
            print(f"[Cache] all splits ready in {time.time() - t0:.0f}s")
        if backbones[1] is not None:
            del backbones, img_proc, dinov2, tok, bert
            backbones = (None, None, None, None)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    corpus = _load_split(cache_dir, "corpus")
    eval_split = _load_split(cache_dir, "eval")
    if rank == 0:
        print(
            f"[Labels] corpus: {len(corpus['labels']):,} pairs | "
            f"eval: {len(eval_split['labels']):,} questions | "
            f"{len(set(corpus['labels']))} classes"
        )

    wb = None
    if cfg["wandb_mode"] != "disabled" and rank == 0:
        import wandb

        wb = wandb

    all_results = {v: [] for v in cfg["variants"]}
    for variant in cfg["variants"]:
        for seed in cfg["seeds"]:
            if rank == 0:
                print(f"\n=== [{cfg['dataset']}] Variant={variant} | Seed={seed} ===")
            wb_run = (
                wb.init(
                    project=cfg["wandb_project"],
                    mode=cfg["wandb_mode"],
                    name=f"{cfg['dataset']}_pt_{variant}_s{seed}",
                    config=cfg,
                    reinit=True,
                )
                if wb and rank == 0
                else None
            )

            t0 = time.time()
            vis_enc, txt_enc = pretrain_variant(
                cfg, variant, seed, corpus, device, rank, world
            )

            if rank == 0:
                n_params = count_params(vis_enc) + count_params(txt_enc)
                print(
                    f"  Trainable adapter params: {n_params / 1e6:.2f}M | "
                    f"Stage-1 time: {time.time() - t0:.0f}s"
                )

                metrics, health = evaluate_variant(
                    cfg, variant, seed, corpus, eval_split, vis_enc, txt_enc, device
                )
                print(
                    f"  [Linear] full={metrics['full']:.2f} | "
                    f"c={metrics['c_only']:.2f} | raw={metrics['raw_ceiling']:.2f} | "
                    f"gap={metrics['synergy_gap']:+.2f}pp"
                )
                print(
                    f"  [MLP   ] full={metrics['mlp/full']:.2f} | "
                    f"c={metrics['mlp/c_only']:.2f} | "
                    f"raw={metrics['mlp/raw_ceiling']:.2f} | "
                    f"gap={metrics['mlp/synergy_gap']:+.2f}pp"
                )
                print(
                    "  Health:",
                    {k.split("/")[1]: round(v, 2) for k, v in health.items()},
                )

                if wb_run is not None:
                    wb_run.log({**health, **flatten_numeric(metrics, "eval")})
                    wb_run.finish()

                all_results[variant].append(
                    {
                        "seed": seed,
                        "metrics": metrics,
                        "health": health,
                        "n_params": n_params,
                    }
                )
                (out_dir / f"{cfg['dataset']}_results.json").write_text(
                    json.dumps({"config": cfg, "results": all_results}, indent=2)
                )
            _barrier()

    if rank == 0:
        export_summary(all_results, cfg, out_dir)
        results_json = out_dir / f"{cfg['dataset']}_results.json"
        results_md = out_dir / f"{cfg['dataset']}_results.md"
        print(f"\n[Done] results: {results_json} | table: {results_md}")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return all_results
