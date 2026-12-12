from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F

from ..losses.alignment import (
    cosine_align_loss,
    cosine_infonce_loss,
    mse_align_loss,
)
from ..losses.disentanglement import cov_penalty
from ..losses.regularization import SIGReg
from ..models.synthetic import SynEncoder, SynPredictor
from ..utils.ema import update_ema
from ..utils.runtime import set_seed


def arm_flags(arm: str) -> dict:
    """Loss configuration per arm (paper Section 4.1, 'Baselines and Full
    Ablation Matrix')."""
    if arm == "no_rec":
        return {
            "align": "cos",
            "rec": False,
            "sig_c": True,
            "sig_u": True,
            "sig_joint": False,
            "ind": True,
            "cross_ind": False,
            "monolithic": False,
            "is_split": True,
        }
    return {
        # alignment term: none | cosine | euclidean MSE
        "align": "none" if arm == "raw" else ("mse" if arm == "mse_align" else "cos"),
        # masked JEPA prediction
        "rec": arm
        in (
            "monolithic",
            "djepa",
            "no_indep",
            "joint_sigreg",
            "mse_align",
            "cross_mod_indep",
        ),
        # SIGReg on the shared core (paper: 'cosine alignment + SIGReg on c')
        "sig_c": arm not in ("raw", "monolithic"),
        "sig_u": arm in ("djepa", "no_indep", "no_rec", "mse_align", "cross_mod_indep"),
        "sig_joint": arm == "joint_sigreg",  # SIGReg over [c_i || u_i] jointly
        "ind": arm
        in ("djepa", "no_rec", "joint_sigreg", "mse_align", "cross_mod_indep"),
        "cross_ind": arm == "cross_mod_indep",  # also penalize Cov(u1, u2)
        "monolithic": arm == "monolithic",
        "is_split": arm not in ("raw", "monolithic"),
    }


def pretrain_arm(cfg: dict, arm: str, seed: int, data: dict, device: torch.device):
    """Train one (arm, seed); returns EMA encoders (frozen, eval mode)."""
    set_seed(seed)
    fl = arm_flags(arm)
    d_c, d_u = cfg["d_c"], cfg["d_u"]
    enc1 = SynEncoder(
        cfg["token_dim"],
        cfg["n_tokens"],
        cfg["d_model"],
        d_c,
        d_u,
        fl["monolithic"],
        cfg["nhead"],
        cfg["depth"],
    ).to(device)
    enc2 = SynEncoder(
        cfg["token_dim"],
        cfg["n_tokens"],
        cfg["d_model"],
        d_c,
        d_u,
        fl["monolithic"],
        cfg["nhead"],
        cfg["depth"],
    ).to(device)
    ema1, ema2 = deepcopy(enc1).eval(), deepcopy(enc2).eval()
    for m in (ema1, ema2):
        for p in m.parameters():
            p.requires_grad_(False)
    if fl["rec"]:
        pred1 = SynPredictor(d_c, d_u, cfg["d_model"]).to(device)
        pred2 = SynPredictor(d_c, d_u, cfg["d_model"]).to(device)
        mods = (enc1, enc2, pred1, pred2)
    else:
        mods = (enc1, enc2)
    params = [p for m in mods for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    X1 = torch.from_numpy(data["train"]["X1"]).to(device)
    X2 = torch.from_numpy(data["train"]["X2"]).to(device)
    N, T = X1.shape[0], X1.shape[1]
    bs = cfg["batch_size"]
    steps_ep = max(1, N // bs)
    tot = steps_ep * cfg["epochs"]
    warm = min(2 * steps_ep, max(tot - 1, 1))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(opt, 0.1, total_iters=warm),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(tot - warm, 1)),
        ],
        milestones=[warm],
    )
    sig = SIGReg().to(device)

    for ep in range(cfg["epochs"]):
        enc1.train()
        enc2.train()
        if fl["rec"]:
            pred1.train()
            pred2.train()
        perm = torch.randperm(N, device=device)
        run_loss = 0.0
        for i in range(0, N - bs + 1, bs):
            idx = perm[i : i + bs]
            x1, x2 = X1[idx], X2[idx]
            # complementary context / target views (2 of 4 target tokens)
            pt = torch.rand(bs, T, device=device).argsort(dim=1)
            tgt_m = torch.zeros(bs, T, dtype=torch.bool, device=device).scatter_(
                1, pt[:, : T // 2], True
            )
            ctx_m = ~tgt_m
            x1_ctx = x1 * ctx_m.unsqueeze(-1).float()
            x2_ctx = x2 * ctx_m.unsqueeze(-1).float()

            with torch.no_grad():  # abstract target-backbone latents (EMA)
                t1 = F.layer_norm(
                    ema1.encode_backbone(x1, mask=tgt_m), (cfg["d_model"],)
                )
                t2 = F.layer_norm(
                    ema2.encode_backbone(x2, mask=tgt_m), (cfg["d_model"],)
                )

            fctx1, fctx2 = enc1(x1_ctx, mask=ctx_m), enc2(x2_ctx, mask=ctx_m)
            fful1, fful2 = enc1(x1), enc2(x2)

            loss = torch.zeros((), device=device)
            terms = {}
            # --- alignment ---
            if fl["align"] == "cos":
                if cfg.get("align_mode", "infonce") == "cosine":
                    l_al = cosine_align_loss(fful1["c"], fful2["c"])
                else:  # reference implementation: 0.7 InfoNCE + 0.3 cosine
                    l_al = cosine_infonce_loss(fful1["c"], fful2["c"])
            elif fl["align"] == "mse":
                l_al = mse_align_loss(fful1["c"], fful2["c"])
            else:
                l_al = torch.zeros((), device=device)
            if fl["align"] != "none":
                loss = loss + cfg["w_align"] * l_al
                terms["align"] = float(l_al.item())
            # --- masked JEPA prediction ---
            if fl["rec"]:
                if fl["monolithic"]:
                    p1 = pred1(fctx1["c"], fctx1["u"])
                    p2 = pred2(fctx2["c"], fctx2["u"])
                else:
                    p1 = pred1(fctx1["c"].detach(), fctx1["u"])
                    p2 = pred2(fctx2["c"].detach(), fctx2["u"])
                l_rec = F.mse_loss(p1, t1) + F.mse_loss(p2, t2)
                loss = loss + cfg["w_rec"] * l_rec
                terms["rec"] = float(l_rec.item())
            # --- SIGReg capacity constraints ---
            if fl["sig_joint"]:
                # Joint SIGReg ablation: regularize [c_i || u_i] as one vector
                l_sig = sig(fful1["z"]) + sig(fful2["z"])
                loss = loss + cfg["w_sig_c"] * l_sig
                terms["sig"] = float(l_sig.item())
            else:
                if fl["sig_c"]:
                    l_sig = sig(fful1["c"]) + sig(fful2["c"])
                    loss = loss + cfg["w_sig_c"] * l_sig
                    terms["sig"] = float(l_sig.item())
                if fl["sig_u"]:
                    l_sigu = sig(fful1["u"]) + sig(fful2["u"])
                    loss = loss + cfg["w_sig_u"] * l_sigu
                    terms["sig_u"] = float(l_sigu.item())
                if fl["monolithic"]:
                    # monolithic: SIGReg on the unsplit z (not on its halves)
                    l_sigz = sig(fful1["z"]) + sig(fful2["z"])
                    loss = loss + cfg["w_sig_c"] * l_sigz
                    terms["sig"] = float(l_sigz.item())
            # --- independence penalties (sg(c); gradients push u) ---
            if fl["ind"]:
                l_ind = cov_penalty(
                    fful1["c"], fful1["u"], detach_a=True
                ) + cov_penalty(fful2["c"], fful2["u"], detach_a=True)
                loss = loss + cfg["w_ind"] * l_ind
                terms["ind"] = float(l_ind.item())
            if fl["cross_ind"]:
                l_xind = cov_penalty(fful1["u"], fful2["u"])
                loss = loss + cfg["w_ind"] * l_xind
                terms["xind"] = float(l_xind.item())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            update_ema(ema1, enc1, cfg["ema_decay"])
            update_ema(ema2, enc2, cfg["ema_decay"])
            run_loss += float(loss.item())
        if (ep + 1) % max(1, cfg["epochs"] // 5) == 0 or ep == cfg["epochs"] - 1:
            tstr = " ".join(f"{k}={v:.3f}" for k, v in terms.items())
            print(
                f"    [{arm}|s{seed}] ep {ep + 1:02d}/{cfg['epochs']} "
                f"loss={run_loss / steps_ep:.4f} {tstr}",
                flush=True,
            )
    return ema1.eval(), ema2.eval()
