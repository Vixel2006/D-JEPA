from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from datasets import load_dataset
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

_TEXT_COLS = (
    "text",
    "utterance",
    "sentence",
    "transcript",
    "caption",
    "captions",
    "plot",
    "synopsis",
    "premise",
)
_LABEL_COLS = (
    "label",
    "labels",
    "genre",
    "genres",
    "sentiment",
    "sarcasm",
    "humor",
    "target",
)


def _get_hf_splits(name: str):
    norm = name.lower().replace("-", "")
    if norm == "flickr30k":
        ds = load_dataset("noonamkha/flickr30k-karpathy")
        return ds["train"], ds["validation"], ds["test"]
    if norm == "mm_imdb":
        src = load_dataset("pranavmr/MM-IMDb", split="train")
        p1 = src.train_test_split(test_size=0.40, seed=42)
        p2 = p1["test"].train_test_split(
            test_size=0.75, seed=42
        )  # ~60% train / 10% val / 30% test
        return p1["train"], p2["train"], p2["test"]
    raise ValueError(f"Unsupported dataset: {name!r}")


get_hf_splits = _get_hf_splits


@torch.inference_mode()
def extract_and_cache_split(
    hf_ds,
    *,
    name: str,
    split: str,
    cfg: dict,
    device: torch.device,
    img_proc,
    dinov2,
    tok,
    bert,
):
    cache_dir = Path(cfg["cache_dir"]) / f"{name}_dinov2_bert"
    cache_dir.mkdir(parents=True, exist_ok=True)
    v_path = cache_dir / f"{split}_vis.npy"
    t_path = cache_dir / f"{split}_txt.npy"
    m_path = cache_dir / f"{split}_mask.npy"
    y_path = cache_dir / f"{split}_lbl.json"

    if v_path.exists() and t_path.exists() and m_path.exists():
        print(f"[Cache] Loading {name}/{split} from {cache_dir}")
        vis = np.load(v_path)
        txt = np.load(t_path)
        msk = np.load(m_path)
        lbls = json.loads(y_path.read_text()) if y_path.exists() else None
        return vis, txt, msk, lbls

    cols = set(hf_ds.column_names)
    text_col = next((c for c in _TEXT_COLS if c in cols), None)
    lbl_col = next((c for c in _LABEL_COLS if c in cols), None)
    n = len(hf_ds)
    bs = cfg["extract_batch_size"]

    vis_mm = np.lib.format.open_memmap(
        v_path.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16, shape=(n, 16, 384)
    )
    txt_mm = np.lib.format.open_memmap(
        t_path.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16, shape=(n, 32, 768)
    )
    msk_mm = np.lib.format.open_memmap(
        m_path.with_suffix(".tmp.npy"), mode="w+", dtype=np.bool_, shape=(n, 32)
    )
    labels = []

    for s in tqdm.tqdm(range(0, n, bs), desc=f"Extracting {name}/{split}"):
        e = min(s + bs, n)
        pil_list, str_list = [], []
        for i in range(s, e):
            row = hf_ds[i]
            im = row["image"]
            if not isinstance(im, Image.Image):
                im = Image.open(im["path"] if isinstance(im, dict) else im)
            pil_list.append(im.convert("RGB"))

            raw_t = row[text_col] if text_col else ""
            if isinstance(raw_t, (list, tuple)):
                raw_t = str(raw_t[0]) if raw_t else ""
            str_list.append(str(raw_t or ""))

            if lbl_col is not None:
                lv = row[lbl_col]
                if isinstance(lv, (list, tuple)):
                    labels.append("|".join(str(x) for x in lv))
                else:
                    labels.append(str(lv))

        # Vision: DINOv2 ViT-S/14 -> 16x16 patches -> avg_pool 4x4 -> (B, 16, 384)
        vin = img_proc(images=pil_list, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            v_out = dinov2(**vin).last_hidden_state[:, 1:, :]  # (B, 256, 384)
        v_grid = v_out.transpose(1, 2).reshape(len(pil_list), 384, 16, 16)
        v_4x4 = (
            F.avg_pool2d(v_grid, kernel_size=4, stride=4).flatten(2).transpose(1, 2)
        )  # (B, 16, 384)
        vis_mm[s:e] = v_4x4.half().cpu().numpy()

        # Text: BERT-base 64 tokens -> pairwise pool -> (B, 32, 768)
        tin = tok(
            str_list,
            max_length=64,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            t_out = bert(**tin).last_hidden_state  # (B, 64, 768)
        am = tin["attention_mask"].reshape(len(str_list), 32, 2, 1).float()
        t_pair = t_out.float().reshape(len(str_list), 32, 2, 768)
        denom = am.sum(dim=2).clamp_min(1.0)
        t_32 = (t_pair * am).sum(dim=2) / denom
        m_32 = am.sum(dim=2).squeeze(-1) > 0
        t_32 = t_32 * m_32.unsqueeze(-1).float()
        txt_mm[s:e] = t_32.half().cpu().numpy()
        msk_mm[s:e] = m_32.cpu().numpy()

    vis_mm.flush()
    del vis_mm
    txt_mm.flush()
    del txt_mm
    msk_mm.flush()
    del msk_mm
    os.replace(v_path.with_suffix(".tmp.npy"), v_path)
    os.replace(t_path.with_suffix(".tmp.npy"), t_path)
    os.replace(m_path.with_suffix(".tmp.npy"), m_path)
    if lbl_col is not None:
        y_path.write_text(json.dumps(labels))
    else:
        labels = None
    return np.load(v_path), np.load(t_path), np.load(m_path), labels
