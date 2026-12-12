from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..training.clevr import PairedFeatDataset
from ..utils.diagnostics import compute_health


@torch.inference_mode()
def encode_split(
    split: dict, vis_enc, txt_enc, device: torch.device, num_workers: int = 2
) -> dict:
    vis_enc.eval()
    txt_enc.eval()
    cv_l, uv_l, rv_l, ct_l, ut_l, rt_l = [], [], [], [], [], []
    for bv, bt, bm in DataLoader(
        PairedFeatDataset(split),
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
    ):
        bv, bt, bm = bv.to(device).float(), bt.to(device).float(), bm.to(device)
        _, cv, uv = vis_enc(bv)
        _, ct, ut = txt_enc(bt, mask=bm)
        m = bm.unsqueeze(-1).float()
        cv_l.append(cv.cpu())
        uv_l.append(uv.cpu())
        rv_l.append(bv.mean(1).cpu())
        ct_l.append(ct.cpu())
        ut_l.append(ut.cpu())
        rt_l.append(((bt * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu())
    return {
        "c_v": torch.cat(cv_l),
        "u_v": torch.cat(uv_l),
        "raw_v": torch.cat(rv_l),
        "c_t": torch.cat(ct_l),
        "u_t": torch.cat(ut_l),
        "raw_t": torch.cat(rt_l),
    }


_PROBE_MODES = {
    "raw_ceiling": ("raw_v", "raw_t"),
    "c_only": ("c_v", "c_t"),
    "u_only": ("u_v", "u_t"),
    "full": ("c_v", "u_v", "c_t", "u_t"),
    "vision_only": ("c_v", "u_v"),
    "text_only": ("c_t", "u_t"),
}


def _build_probe_features(
    feats: dict, mode: str, blocks_override: dict | None = None
) -> torch.Tensor:
    src = dict(feats)
    if blocks_override:
        src.update(blocks_override)
    return torch.cat([src[b] for b in _PROBE_MODES[mode]], dim=-1)


class _Standardizer:
    def __init__(self, feats: dict, blocks: tuple[str, ...]):
        self.stats = {
            b: (
                feats[b].mean(0, keepdim=True),
                feats[b].std(0, keepdim=True).clamp_min(1e-6),
            )
            for b in blocks
        }

    def apply(self, feats: dict) -> dict:
        out = {}
        for b in feats:
            if b in self.stats:
                mu, sd = self.stats[b]
                out[b] = (feats[b] - mu) / sd
            else:
                out[b] = feats[b]
        return out


def train_probe(
    cfg: dict,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    n_classes: int,
    device: torch.device,
    seed: int,
    nonlinear: bool = False,
) -> nn.Module:
    torch.manual_seed(seed)
    d_in = x_tr.size(1)
    if nonlinear:
        probe = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        ).to(device)
    else:
        probe = nn.Linear(d_in, n_classes).to(device)

    opt = torch.optim.AdamW(
        probe.parameters(), lr=cfg["probe_lr"], weight_decay=cfg["probe_wd"]
    )
    n = len(x_tr)
    for _ in range(cfg["probe_epochs"]):
        probe.train()
        for idx in torch.randperm(n).split(cfg["probe_batch"]):
            if len(idx) < 4:
                continue
            xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(probe(xb), yb).backward()
            opt.step()
    return probe.eval()


@torch.inference_mode()
def probe_accuracy(
    probe: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch: int = 4096,
) -> float:
    hits = []
    for s in range(0, len(x), batch):
        logits = probe(x[s : s + batch].to(device))
        hits.append((logits.argmax(-1).cpu() == y[s : s + batch]).float())
    return float(torch.cat(hits).mean().item()) * 100.0


def evaluate_variant(
    cfg: dict,
    variant: str,
    seed: int,
    corpus: dict,
    eval_split: dict,
    vis_enc,
    txt_enc,
    device: torch.device,
) -> tuple[dict, dict]:
    tr = encode_split(corpus, vis_enc, txt_enc, device, num_workers=cfg["num_workers"])
    ev = encode_split(
        eval_split, vis_enc, txt_enc, device, num_workers=cfg["num_workers"]
    )

    if variant == "alignment_only":
        tr["u_v"] = torch.zeros_like(tr["u_v"])
        tr["u_t"] = torch.zeros_like(tr["u_t"])
        ev["u_v"] = torch.zeros_like(ev["u_v"])
        ev["u_t"] = torch.zeros_like(ev["u_t"])

    train_labels = corpus["labels"]
    classes = sorted(set(train_labels))
    cls_to_id = {c: i for i, c in enumerate(classes)}
    y_tr = torch.tensor([cls_to_id[a] for a in train_labels], dtype=torch.long)
    y_ev = torch.tensor(
        [cls_to_id.get(a, -1) for a in eval_split["labels"]], dtype=torch.long
    )
    keep = y_ev >= 0
    y_ev_k = y_ev[keep]
    groups_ev = np.asarray(eval_split["meta"]["groups"])[keep.numpy()]

    std_ = _Standardizer(tr, ("c_v", "u_v", "c_t", "u_t", "raw_v", "raw_t"))
    tr_s, ev_s = std_.apply(tr), std_.apply(ev)

    results: dict[str, float] = {
        "n_classes": len(classes),
        "n_eval": int(keep.sum().item()),
    }

    for nl_flag, pfx in ((False, ""), (True, "mlp/")):
        probes: dict[str, nn.Module] = {}
        for mode in _PROBE_MODES:
            if variant == "alignment_only" and mode == "u_only":
                continue
            x_tr = _build_probe_features(tr_s, mode)
            x_ev = _build_probe_features(ev_s, mode)[keep]
            probe = train_probe(
                cfg, x_tr, y_tr, len(classes), device, seed, nonlinear=nl_flag
            )
            acc = probe_accuracy(probe, x_ev, y_ev_k, device)
            results[f"{pfx}{mode}"] = acc
            probes[mode] = probe

        x_full_ev = _build_probe_features(ev_s, "full")[keep]
        if "full" in probes:
            with torch.inference_mode():
                logits = torch.cat(
                    [
                        probes["full"](x_full_ev[s : s + 4096].to(device))
                        for s in range(0, len(x_full_ev), 4096)
                    ]
                )
            hit = (logits.argmax(-1).cpu() == y_ev_k).numpy()
            for g in ("count", "yesno", "attribute"):
                m = groups_ev == g
                if m.any():
                    results[f"{pfx}full/{g}"] = float(hit[m].mean() * 100.0)
                    if not nl_flag:
                        results[f"full/{g}_n"] = int(m.sum())

            n_ev = len(ev_s["c_v"])
            for abl in ("u_zero", "c_zero", "u_shuf", "c_shuf"):
                if abl.startswith("u_"):
                    over = (
                        {
                            "u_v": torch.zeros_like(ev_s["u_v"]),
                            "u_t": torch.zeros_like(ev_s["u_t"]),
                        }
                        if abl.endswith("zero")
                        else {
                            "u_v": ev_s["u_v"][torch.randperm(n_ev)],
                            "u_t": ev_s["u_t"][torch.randperm(n_ev)],
                        }
                    )
                else:
                    over = (
                        {
                            "c_v": torch.zeros_like(ev_s["c_v"]),
                            "c_t": torch.zeros_like(ev_s["c_t"]),
                        }
                        if abl.endswith("zero")
                        else {
                            "c_v": ev_s["c_v"][torch.randperm(n_ev)],
                            "c_t": ev_s["c_t"][torch.randperm(n_ev)],
                        }
                    )
                x_abl = _build_probe_features(ev_s, "full", blocks_override=over)[keep]
                results[f"{pfx}abl/{abl}"] = probe_accuracy(
                    probes["full"], x_abl, y_ev_k, device
                )

        if (
            f"{pfx}full" in results
            and f"{pfx}vision_only" in results
            and f"{pfx}text_only" in results
        ):
            results[f"{pfx}synergy_gap"] = results[f"{pfx}full"] - max(
                results[f"{pfx}vision_only"], results[f"{pfx}text_only"]
            )

    health = compute_health(tr)
    return results, health
