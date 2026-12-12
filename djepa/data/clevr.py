from __future__ import annotations

import gc
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from PIL import Image

try:
    from remotezip import RemoteZip
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "remotezip"])
    from remotezip import RemoteZip

from ..utils.distributed import _barrier


class ClevrStreamReader:
    def __init__(self, url: str, local_zip: str = ""):
        self.url = url
        self.local_zip = local_zip if (local_zip and Path(local_zip).exists()) else ""
        self._tls = threading.local()
        self._names = None
        self._prefix = ""
        self._img_index = None

    def _get_zf(self):
        zf = getattr(self._tls, "zf", None)
        if zf is None:
            zf = (
                zipfile.ZipFile(self.local_zip)
                if self.local_zip
                else RemoteZip(self.url)
            )
            self._tls.zf = zf
        return zf

    def _build_index(self):
        if self._img_index is not None:
            return
        names = self._get_zf().namelist()
        self._names = names
        prefix = ""
        for n in names:
            # e.g. "CLEVR_v1.0/images/train/..." -> "CLEVR_v1.0/"
            idx = n.find("images/")
            if idx >= 0:
                prefix = n[:idx]
                break
        self._prefix = prefix
        self._img_index = {"train": {}, "val": {}}
        for split in ("train", "val"):
            p = f"{prefix}images/{split}/"
            for n in names:
                if n.startswith(p) and n.lower().endswith((".png", ".jpg", ".jpeg")):
                    stem = Path(n).stem
                    try:
                        self._img_index[split][int(stem.rsplit("_", 1)[1])] = n
                    except (IndexError, ValueError):
                        continue

    def image(self, split: str, image_index: int) -> Image.Image:
        self._build_index()
        member = self._img_index[split].get(int(image_index))
        if member is None:
            raise KeyError(f"image {image_index} not found for split {split}")
        for attempt in range(3):
            try:
                data = self._get_zf().read(member)
                return Image.open(io.BytesIO(data)).convert("RGB")
            except Exception:
                if attempt == 2:
                    raise
                self._tls.zf = None
                time.sleep(0.3)

    def fetch_batch_images(
        self, split: str, img_ids: list[int], max_workers: int = 6
    ) -> list[Image.Image]:
        self._build_index()
        if self.local_zip or max_workers <= 1:
            return [self.image(split, gid) for gid in img_ids]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(lambda gid: self.image(split, gid), img_ids))

    def questions(self, split: str) -> list[dict]:
        self._build_index()
        cand = [n for n in self._names if n.endswith(f"CLEVR_{split}_questions.json")]
        if not cand:
            raise RuntimeError(f"CLEVR {split} questions json not found in zip")
        member = cand[0]
        print(f"[CLEVR] streaming {member} ...")
        with self._get_zf().open(member) as f:
            return json.load(f)["questions"]


def _qtype(answer: str) -> str:
    a = str(answer).strip().lower()
    if a.isdigit():
        return "count"
    if a in ("yes", "no"):
        return "yesno"
    return "attribute"


def _cache_dir(cfg: dict) -> Path:
    if cfg["selftest"]:
        sub = f"clevr_g{cfg['vis_grid']}_synthetic"
    else:
        sub = (
            f"clevr_g{cfg['vis_grid']}_ti{cfg['train_images']}_qpi{cfg['questions_per_image']}"
            f"_eq{cfg['eval_questions']}"
        )
    d = Path(cfg["cache_dir"]) / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


_SPLIT_FILES = (
    "vis.npy",
    "txt.npy",
    "mask.npy",
    "qimg.npy",
    "captions.json",
    "labels.json",
    "meta.json",
)


def _split_cache_complete(cache_dir: Path, name: str) -> bool:
    return all((cache_dir / f"{name}_{f}").exists() for f in _SPLIT_FILES)


def _load_split(cache_dir: Path, name: str) -> dict:
    meta = json.loads((cache_dir / f"{name}_meta.json").read_text())
    return {
        "vis": np.load(cache_dir / f"{name}_vis.npy", mmap_mode="r"),
        "txt": np.load(cache_dir / f"{name}_txt.npy", mmap_mode="r"),
        "mask": np.load(cache_dir / f"{name}_mask.npy", mmap_mode="r"),
        "qimg": np.load(cache_dir / f"{name}_qimg.npy", mmap_mode="r"),
        "captions": json.loads((cache_dir / f"{name}_captions.json").read_text()),
        "labels": json.loads((cache_dir / f"{name}_labels.json").read_text()),
        "meta": meta,
    }


@torch.inference_mode()
def _extract_vision_batch(
    pil_list, img_proc, dinov2, device: torch.device, grid: int
) -> torch.Tensor:
    vin = img_proc(images=pil_list, return_tensors="pt").to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        v_out = dinov2(**vin).last_hidden_state[:, 1:, :]
    b, p, c = v_out.shape
    side = int(round(p**0.5))
    v_grid = v_out.transpose(1, 2).reshape(b, c, side, side).float()
    if (side, side) != (grid, grid):
        v_grid = F.adaptive_avg_pool2d(v_grid, (grid, grid))
    return v_grid.flatten(2).transpose(1, 2)


@torch.inference_mode()
def _extract_text_batch(
    str_list, tok, bert, device: torch.device, txt_len: int, max_tokens: int
):
    tin = tok(
        str_list,
        max_length=max_tokens,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        t_out = bert(**tin).last_hidden_state
    b = len(str_list)
    am = tin["attention_mask"].reshape(b, txt_len, max_tokens // txt_len, 1).float()
    t_pair = t_out.float().reshape(b, txt_len, max_tokens // txt_len, 768)
    denom = am.sum(dim=2).clamp_min(1.0)
    t_pool = (t_pair * am).sum(dim=2) / denom
    m_pool = am.sum(dim=2).squeeze(-1) > 0
    return t_pool * m_pool.unsqueeze(-1).float(), m_pool


def _extract_split(
    cfg: dict,
    name: str,
    rank: int,
    world: int,
    device: torch.device,
    backbones,
    n_vis: int,
    n_txt: int,
    batch_vis_fn,
):
    cache_dir = _cache_dir(cfg)
    if _split_cache_complete(cache_dir, name):
        if rank == 0:
            print(f"[Cache] {name}: complete, reusing {cache_dir}")
        return
    img_proc, dinov2, tok, bert = backbones
    grid, txt_len = cfg["vis_grid"], cfg["txt_len"]
    vis_len = grid * grid

    tmp_vis = cache_dir / f"{name}_vis.tmp.npy"
    tmp_txt = cache_dir / f"{name}_txt.tmp.npy"
    tmp_msk = cache_dir / f"{name}_mask.tmp.npy"
    if rank == 0:
        np.lib.format.open_memmap(
            tmp_vis, mode="w+", dtype=np.float16, shape=(n_vis, vis_len, cfg["vis_dim"])
        )
        np.lib.format.open_memmap(
            tmp_txt, mode="w+", dtype=np.float16, shape=(n_txt, txt_len, cfg["txt_dim"])
        )
        np.lib.format.open_memmap(
            tmp_msk, mode="w+", dtype=np.bool_, shape=(n_txt, txt_len)
        )
    _barrier()

    vis_mm = np.lib.format.open_memmap(
        tmp_vis, mode="r+", dtype=np.float16, shape=(n_vis, vis_len, cfg["vis_dim"])
    )
    rows = list(range(rank, n_vis, world))
    for s in tqdm.tqdm(
        range(0, len(rows), cfg["extract_batch_size"]),
        desc=f"[R{rank}] {name} vision",
        disable=(rank != 0),
    ):
        chunk = rows[s : s + cfg["extract_batch_size"]]
        pil_list = batch_vis_fn([int(r) for r in chunk])
        v = _extract_vision_batch(pil_list, img_proc, dinov2, device, grid)
        for j, r in enumerate(chunk):
            vis_mm[r] = v[j].half().cpu().numpy()
    vis_mm.flush()
    del vis_mm
    _barrier()

    captions = json.loads((cache_dir / f"{name}_captions.json").read_text())
    txt_mm = np.lib.format.open_memmap(
        tmp_txt, mode="r+", dtype=np.float16, shape=(n_txt, txt_len, cfg["txt_dim"])
    )
    msk_mm = np.lib.format.open_memmap(
        tmp_msk, mode="r+", dtype=np.bool_, shape=(n_txt, txt_len)
    )
    rows = list(range(rank, n_txt, world))
    for s in tqdm.tqdm(
        range(0, len(rows), cfg["extract_batch_size"]),
        desc=f"[R{rank}] {name} text",
        disable=(rank != 0),
    ):
        chunk = rows[s : s + cfg["extract_batch_size"]]
        t, m = _extract_text_batch(
            [str(captions[i]) for i in chunk],
            tok,
            bert,
            device,
            txt_len,
            cfg["txt_max_tokens"],
        )
        for j, i in enumerate(chunk):
            txt_mm[i] = t[j].half().cpu().numpy()
            msk_mm[i] = m[j].cpu().numpy()
    txt_mm.flush()
    del txt_mm
    msk_mm.flush()
    del msk_mm
    _barrier()

    if rank == 0:
        os.replace(tmp_vis, cache_dir / f"{name}_vis.npy")
        os.replace(tmp_txt, cache_dir / f"{name}_txt.npy")
        os.replace(tmp_msk, cache_dir / f"{name}_mask.npy")
        print(f"[Cache] {name}: done ({n_vis:,} images, {n_txt:,} questions).")
    _barrier()


def _init_split_arrays(
    cfg: dict,
    name: str,
    n_vis: int,
    n_txt: int,
    qimg: np.ndarray,
    captions: list[str],
    labels: list[str],
    groups: list[str],
    rank: int,
):
    if rank != 0:
        return
    cd = _cache_dir(cfg)
    np.save(cd / f"{name}_qimg.npy", np.asarray(qimg, dtype=np.int32))
    (cd / f"{name}_captions.json").write_text(json.dumps([str(c) for c in captions]))
    (cd / f"{name}_labels.json").write_text(
        json.dumps([str(label) for label in labels])
    )
    (cd / f"{name}_meta.json").write_text(
        json.dumps({"n_vis": n_vis, "n_txt": n_txt, "groups": groups})
    )


def _select_questions(
    questions: list[dict], n_images: int, per_image: int, rng: np.random.Generator
):
    by_img: dict[int, list[dict]] = {}
    for q in questions:
        by_img.setdefault(int(q["image_index"]), []).append(q)
    img_ids = sorted(by_img)
    if len(img_ids) > n_images:
        img_ids = [int(i) for i in rng.choice(img_ids, size=n_images, replace=False)]
    global_ids = sorted(img_ids)
    pos = {g: k for k, g in enumerate(global_ids)}
    sel, local = [], []
    for gi in global_ids:
        qs = by_img[gi]
        take = (
            qs
            if len(qs) <= per_image
            else [qs[i] for i in rng.choice(len(qs), size=per_image, replace=False)]
        )
        for q in take:
            sel.append(q)
            local.append(pos[gi])
    return sel, local, global_ids


def build_clevr_splits(
    cfg: dict, rank: int, world: int, device: torch.device, backbones
):
    cache_dir = _cache_dir(cfg)
    if all(_split_cache_complete(cache_dir, n) for n in ("corpus", "eval")):
        return
    reader = ClevrStreamReader(cfg["clevr_url"], cfg["clevr_zip"])
    rng = np.random.default_rng(cfg["sample_seed"])

    if not _split_cache_complete(cache_dir, "corpus"):
        all_tr_q = reader.questions("train")
        qs, local, gids = _select_questions(
            all_tr_q, cfg["train_images"], cfg["questions_per_image"], rng
        )
        del all_tr_q
        gc.collect()
        captions = [str(q["question"]) for q in qs]
        labels = [str(q["answer"]) for q in qs]
        groups = [_qtype(q["answer"]) for q in qs]
        n_vis = len(gids)
        if rank == 0:
            print(
                f"[Corpus] {n_vis:,} train images x <= {cfg['questions_per_image']} "
                f"questions -> {len(qs):,} asymmetric pairs"
            )
        _init_split_arrays(
            cfg, "corpus", n_vis, len(qs), local, captions, labels, groups, rank
        )
        _barrier()
        _extract_split(
            cfg,
            "corpus",
            rank,
            world,
            device,
            backbones,
            n_vis,
            len(qs),
            batch_vis_fn=lambda idxs: reader.fetch_batch_images(
                "train", [gids[i] for i in idxs], cfg["stream_workers"]
            ),
        )

    if not _split_cache_complete(cache_dir, "eval"):
        questions = reader.questions("val")
        if len(questions) > cfg["eval_questions"]:
            idx = rng.choice(len(questions), size=cfg["eval_questions"], replace=False)
            qs = [questions[int(i)] for i in idx]
        else:
            qs = questions
        del questions
        gc.collect()
        gids = sorted({int(q["image_index"]) for q in qs})
        pos = {g: k for k, g in enumerate(gids)}
        local = [pos[int(q["image_index"])] for q in qs]
        captions = [str(q["question"]) for q in qs]
        labels = [str(q["answer"]) for q in qs]
        groups = [_qtype(q["answer"]) for q in qs]
        n_vis = len(gids)
        if rank == 0:
            print(f"[Eval] {len(qs):,} val questions over {n_vis:,} images")
        _init_split_arrays(
            cfg, "eval", n_vis, len(qs), local, captions, labels, groups, rank
        )
        _barrier()
        _extract_split(
            cfg,
            "eval",
            rank,
            world,
            device,
            backbones,
            n_vis,
            len(qs),
            batch_vis_fn=lambda idxs: reader.fetch_batch_images(
                "val", [gids[i] for i in idxs], cfg["stream_workers"]
            ),
        )


def _write_synthetic_cache(cfg: dict):
    cache_dir = _cache_dir(cfg)
    if _split_cache_complete(cache_dir, "corpus") and _split_cache_complete(
        cache_dir, "eval"
    ):
        return
    rng = np.random.default_rng(0)
    grid, txt_len = cfg["vis_grid"], cfg["txt_len"]
    vis_len = grid * grid
    K = 5

    def write(name, n_vis, n_txt, qimg):
        np.save(
            cache_dir / f"{name}_vis.npy",
            (rng.standard_normal((n_vis, vis_len, cfg["vis_dim"])) * 0.3).astype(
                np.float16
            ),
        )
        np.save(
            cache_dir / f"{name}_txt.npy",
            (rng.standard_normal((n_txt, txt_len, cfg["txt_dim"])) * 0.3).astype(
                np.float16
            ),
        )
        msk = rng.random((n_txt, txt_len)) > 0.3
        msk[:, 0] = True
        np.save(cache_dir / f"{name}_mask.npy", msk.astype(np.bool_))
        np.save(cache_dir / f"{name}_qimg.npy", np.asarray(qimg, dtype=np.int32))
        (cache_dir / f"{name}_captions.json").write_text(
            json.dumps([f"question {i}" for i in range(n_txt)])
        )
        (cache_dir / f"{name}_labels.json").write_text(
            json.dumps([str(rng.integers(0, K)) for _ in range(n_txt)])
        )
        (cache_dir / f"{name}_meta.json").write_text(
            json.dumps(
                {
                    "n_vis": n_vis,
                    "n_txt": n_txt,
                    "groups": [
                        ["count", "yesno", "attribute"][i % 3] for i in range(n_txt)
                    ],
                }
            )
        )

    write("corpus", 40, 160, [i // 4 for i in range(160)])
    write("eval", 20, 80, [i // 4 for i in range(80)])
    print("[Selftest] synthetic corpus/eval caches written")
