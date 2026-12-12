from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from ..config import load_config
from ..data.multimodal import _get_hf_splits, extract_and_cache_split
from ..evaluation.multimodal import encode_split, eval_flickr30k, eval_mmimdb
from ..training.multimodal import pretrain_variant
from ..utils.diagnostics import compute_health, flatten_numeric


def run(config: dict | None = None):
    cfg = load_config("multimodal", config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | Dataset: {cfg['dataset']} | Variants: {cfg['variants']}")

    tr_hf, va_hf, te_hf = _get_hf_splits(cfg["dataset"])

    # Load frozen unimodal backbones once (only actually runs forward pass if
    # the cache doesn't exist yet)
    cache_dir = Path(cfg["cache_dir"]) / f"{cfg['dataset']}_dinov2_bert"
    need_extract = not all(
        (cache_dir / f"{sp}_vis.npy").exists() for sp in ("train", "val", "test")
    )
    if need_extract:
        print(
            f"Loading frozen unimodal backbones: {cfg['dinov2_name']} "
            f"+ {cfg['bert_name']} ..."
        )
        img_proc = AutoImageProcessor.from_pretrained(cfg["dinov2_name"])
        dinov2 = AutoModel.from_pretrained(cfg["dinov2_name"]).to(device).eval()
        tok = AutoTokenizer.from_pretrained(cfg["bert_name"])
        bert = AutoModel.from_pretrained(cfg["bert_name"]).to(device).eval()
    else:
        img_proc = dinov2 = tok = bert = None

    tr_v, tr_t, tr_m, tr_y = extract_and_cache_split(
        tr_hf,
        name=cfg["dataset"],
        split="train",
        cfg=cfg,
        device=device,
        img_proc=img_proc,
        dinov2=dinov2,
        tok=tok,
        bert=bert,
    )
    va_v, va_t, va_m, va_y = extract_and_cache_split(
        va_hf,
        name=cfg["dataset"],
        split="val",
        cfg=cfg,
        device=device,
        img_proc=img_proc,
        dinov2=dinov2,
        tok=tok,
        bert=bert,
    )
    te_v, te_t, te_m, te_y = extract_and_cache_split(
        te_hf,
        name=cfg["dataset"],
        split="test",
        cfg=cfg,
        device=device,
        img_proc=img_proc,
        dinov2=dinov2,
        tok=tok,
        bert=bert,
    )
    del dinov2, bert
    if device.type == "cuda":
        torch.cuda.empty_cache()

    wb = None
    if cfg["wandb_mode"] != "disabled":
        import wandb

        wb = wandb

    all_results = {}
    for variant in cfg["variants"]:
        all_results[variant] = []
        for seed in cfg["seeds"]:
            print(f"\n=== [{cfg['dataset']}] Variant={variant} | Seed={seed} ===")
            wb_run = (
                wb.init(
                    project=cfg["wandb_project"],
                    mode=cfg["wandb_mode"],
                    name=f"{cfg['dataset']}_pt_{variant}_s{seed}",
                    config=cfg,
                    reinit=True,
                )
                if wb
                else None
            )

            vis_enc, txt_enc = pretrain_variant(
                cfg, variant, seed, tr_v, tr_t, tr_m, device
            )
            tr_f = encode_split(tr_v, tr_t, tr_m, vis_enc, txt_enc, device, variant)
            va_f = encode_split(va_v, va_t, va_m, vis_enc, txt_enc, device, variant)
            te_f = encode_split(te_v, te_t, te_m, vis_enc, txt_enc, device, variant)

            health = compute_health(va_f)
            print(
                "  Health:", {k.split("/")[1]: round(v, 2) for k, v in health.items()}
            )

            if cfg["dataset"].lower() == "flickr30k":
                metrics = eval_flickr30k(tr_f, va_f, te_f, cfg, device)
            else:
                metrics = eval_mmimdb(
                    tr_f, va_f, te_f, tr_y, va_y, te_y, variant, cfg, device
                )

            print("  Eval:", json.dumps(metrics, indent=2))
            if wb_run is not None:
                wb_run.log({**health, **flatten_numeric(metrics, "eval")})
                wb_run.finish()

            all_results[variant].append(
                {"seed": seed, "health": health, "metrics": metrics}
            )
            (out_dir / f"{cfg['dataset']}_results.json").write_text(
                json.dumps(all_results, indent=2)
            )

    # Print clean 3-seed mean ± std summary
    print("\n================ 3-SEED SUMMARY ================")
    for variant, runs in all_results.items():
        flat_keys = list(flatten_numeric(runs[0]["metrics"]).keys())
        print(f"\n[{variant}]")
        for fk in flat_keys:
            vals = [flatten_numeric(r["metrics"])[fk] for r in runs]
            print(f"  {fk:32s}: {np.mean(vals):.2f} ± {np.std(vals):.2f}")
    return all_results
