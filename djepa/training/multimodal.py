from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ..losses.alignment import cosine_infonce_loss
from ..losses.regularization import (
    SIGReg,
    cov_decorr_loss,
    independence_loss,
    variance_loss,
)
from ..models.adapter import AdapterEncoder, Predictor
from ..utils.ema import update_ema


def pretrain_variant(
    cfg: dict,
    variant: str,
    seed: int,
    tr_vis,
    tr_txt,
    tr_msk,
    device: torch.device,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    mono = variant == "monolithic"

    vis_enc = AdapterEncoder(
        384, 16, cfg["d_model"], cfg["proj_dim"], monolithic=mono
    ).to(device)
    txt_enc = AdapterEncoder(
        768, 32, cfg["d_model"], cfg["proj_dim"], monolithic=mono
    ).to(device)
    vis_ema = copy.deepcopy(vis_enc).eval()
    txt_ema = copy.deepcopy(txt_enc).eval()
    for m in (vis_ema, txt_ema):
        for p in m.parameters():
            p.requires_grad_(False)

    vis_pred = Predictor(cfg["proj_dim"], cfg["d_model"]).to(device)
    txt_pred = Predictor(cfg["proj_dim"], cfg["d_model"]).to(device)
    sigreg = SIGReg().to(device)

    mods = (vis_enc, txt_enc, vis_pred, txt_pred)
    params = [p for m in mods for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    ds = TensorDataset(
        torch.from_numpy(tr_vis),
        torch.from_numpy(tr_txt),
        torch.from_numpy(tr_msk),
    )
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    steps_ep = max(1, len(loader))
    tot_steps = steps_ep * cfg["epochs"]
    warmup = min(steps_ep * 2, max(tot_steps - 1, 1))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(opt, 0.1, total_iters=warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(tot_steps - warmup, 1)
            ),
        ],
        milestones=[warmup],
    )

    ckpt_dir = Path(cfg["output_dir"]) / f"{cfg['dataset']}_{variant}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "checkpoint.pt"
    start_ep = 0
    if cfg["resume"] and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        vis_enc.load_state_dict(ck["vis_enc"])
        txt_enc.load_state_dict(ck["txt_enc"])
        vis_ema.load_state_dict(ck["vis_ema"])
        txt_ema.load_state_dict(ck["txt_ema"])
        vis_pred.load_state_dict(ck["vis_pred"])
        txt_pred.load_state_dict(ck["txt_pred"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = ck["epoch"] + 1
        print(f"  [Resume] Loaded {ckpt_path} at epoch {start_ep}/{cfg['epochs']}")

    for ep in range(start_ep, cfg["epochs"]):
        for m in mods:
            m.train()
        sums = {"total": 0.0, "align": 0.0, "jepa": 0.0, "cov": 0.0, "ind": 0.0}
        for bv, bt, bm in loader:
            bv = bv.to(device).float()
            bt = bt.to(device).float()
            bm = bm.to(device)

            # Create masked JEPA context view (keep token 0 always unmasked so
            # attention is non-empty)
            vm = torch.rand(bv.size(0), bv.size(1), device=device) > 0.45
            vm[:, 0] = True
            tm = (torch.rand(bt.size(0), bt.size(1), device=device) > 0.40) & bm
            tm[:, 0] = bm[:, 0]
            bv_ctx = bv * vm.unsqueeze(-1).float() + 0.02 * torch.randn_like(bv)
            bt_ctx = bt * tm.unsqueeze(-1).float() + 0.02 * torch.randn_like(bt)

            with torch.no_grad():
                tv_lat = F.layer_norm(vis_ema.encode_backbone(bv), (cfg["d_model"],))
                tt_lat = F.layer_norm(
                    txt_ema.encode_backbone(bt, mask=bm), (cfg["d_model"],)
                )

            _, cv, uv = vis_enc(bv_ctx, mask=vm)
            _, ct, ut = txt_enc(bt_ctx, mask=tm)
            pv, pt = vis_pred(cv, uv), txt_pred(ct, ut)

            l_al = cosine_infonce_loss(cv, ct)
            l_jp = F.mse_loss(pv, tv_lat) + F.mse_loss(pt, tt_lat)

            if variant == "alignment_only":
                l_var = variance_loss(cv) + variance_loss(ct)
                l_cov = cov_decorr_loss(cv) + cov_decorr_loss(ct)
                l_sig = sigreg(cv) + sigreg(ct)
                l_ind = torch.zeros((), device=device)
                loss = (
                    cfg["w_align"] * l_al
                    + cfg["w_var"] * l_var
                    + cfg["w_cov"] * l_cov
                    + cfg["w_sigreg"] * l_sig
                )
            elif variant == "monolithic":
                l_var = (
                    variance_loss(cv)
                    + variance_loss(ct)
                    + variance_loss(uv)
                    + variance_loss(ut)
                )
                l_cov = (
                    cov_decorr_loss(cv)
                    + cov_decorr_loss(ct)
                    + cov_decorr_loss(uv)
                    + cov_decorr_loss(ut)
                )
                l_sig = sigreg(cv) + sigreg(ct) + sigreg(uv) + sigreg(ut)
                l_ind = torch.zeros((), device=device)
                loss = (
                    cfg["w_align"] * l_al
                    + cfg["w_jepa"] * l_jp
                    + cfg["w_var"] * l_var
                    + cfg["w_cov"] * l_cov
                    + cfg["w_sigreg"] * l_sig
                )
            else:
                l_var = (
                    variance_loss(cv)
                    + variance_loss(ct)
                    + variance_loss(uv)
                    + variance_loss(ut)
                )
                l_cov = (
                    cov_decorr_loss(cv)
                    + cov_decorr_loss(ct)
                    + cov_decorr_loss(uv)
                    + cov_decorr_loss(ut)
                )
                l_sig = sigreg(cv) + sigreg(ct) + sigreg(uv) + sigreg(ut)
                l_ind = independence_loss(cv, uv) + independence_loss(ct, ut)
                loss = (
                    cfg["w_align"] * l_al
                    + cfg["w_jepa"] * l_jp
                    + cfg["w_ind"] * l_ind
                    + cfg["w_var"] * l_var
                    + cfg["w_cov"] * l_cov
                    + cfg["w_sigreg"] * l_sig
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            update_ema(vis_ema, vis_enc, cfg["ema_decay"])
            update_ema(txt_ema, txt_enc, cfg["ema_decay"])

            sums["total"] += float(loss.item())
            sums["align"] += float(l_al.item())
            sums["jepa"] += float(l_jp.item())
            sums["cov"] += float(l_cov.item())
            sums["ind"] += float(l_ind.item())

        n_b = len(loader)
        if (ep + 1) % max(1, cfg["epochs"] // 5) == 0 or ep == cfg["epochs"] - 1:
            print(
                f"  [{variant}|s={seed}] Ep {ep + 1:02d}/{cfg['epochs']} | "
                f"tot={sums['total'] / n_b:.3f} al={sums['align'] / n_b:.3f} "
                f"jepa={sums['jepa'] / n_b:.3f} cov={sums['cov'] / n_b:.3f} "
                f"ind={sums['ind'] / n_b:.4f}"
            )
        if (ep + 1) % max(1, cfg["epochs"] // 2) == 0 or ep == cfg["epochs"] - 1:
            torch.save(
                {
                    "epoch": ep,
                    "vis_enc": vis_enc.state_dict(),
                    "txt_enc": txt_enc.state_dict(),
                    "vis_ema": vis_ema.state_dict(),
                    "txt_ema": txt_ema.state_dict(),
                    "vis_pred": vis_pred.state_dict(),
                    "txt_pred": txt_pred.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                },
                ckpt_path,
            )

    return vis_enc, txt_enc
