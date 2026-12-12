from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from ..losses.alignment import cosine_infonce_loss
from ..models.task_projector import TaskProjector


@torch.inference_mode()
def encode_split(vis_np, txt_np, msk_np, vis_enc, txt_enc, device, variant: str):
    vis_enc.eval()
    txt_enc.eval()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(vis_np),
            torch.from_numpy(txt_np),
            torch.from_numpy(msk_np),
        ),
        batch_size=256,
    )
    cv_l, uv_l, ct_l, ut_l, raw_v_l, raw_t_l = [], [], [], [], [], []
    for bv, bt, bm in loader:
        bv, bt, bm = bv.to(device).float(), bt.to(device).float(), bm.to(device)
        _, cv, uv = vis_enc(bv)
        _, ct, ut = txt_enc(bt, mask=bm)
        raw_v_l.append(bv.mean(1).cpu())
        m = bm.unsqueeze(-1).float()
        raw_t_l.append(((bt * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu())
        cv_l.append(cv.cpu())
        ct_l.append(ct.cpu())
        if variant == "alignment_only":
            uv_l.append(torch.zeros_like(uv).cpu())
            ut_l.append(torch.zeros_like(ut).cpu())
        else:
            uv_l.append(uv.cpu())
            ut_l.append(ut.cpu())
    return {
        "c_v": torch.cat(cv_l),
        "u_v": torch.cat(uv_l),
        "c_t": torch.cat(ct_l),
        "u_t": torch.cat(ut_l),
        "raw_v": torch.cat(raw_v_l),
        "raw_t": torch.cat(raw_t_l),
    }


def _recall_metrics(zv: torch.Tensor, zt: torch.Tensor) -> dict:
    sim = (F.normalize(zv, dim=-1) @ F.normalize(zt, dim=-1).T).numpy()
    gt = np.arange(len(sim))[:, None]
    r_i2t, r_t2i = np.argsort(-sim, axis=1), np.argsort(-sim.T, axis=1)
    return {
        f"{d}_R@{k}": float(np.any(arr[:, :k] == gt, axis=1).mean()) * 100.0
        for d, arr in (("i2t", r_i2t), ("t2i", r_t2i))
        for k in (1, 5, 10)
    }


def eval_flickr30k(
    tr_f: dict, va_f: dict, te_f: dict, cfg: dict, device: torch.device
) -> dict:
    out = {"c_only_zeroshot": _recall_metrics(te_f["c_v"], te_f["c_t"])}

    # Linear raw-ceiling retrieval baseline on frozen DINOv2 + BERT
    hv_p = nn.Linear(384, 128).to(device)
    ht_p = nn.Linear(768, 128).to(device)
    opt_r = torch.optim.AdamW(
        [*hv_p.parameters(), *ht_p.parameters()], lr=2e-3, weight_decay=1e-4
    )
    rv_tr, rt_tr = tr_f["raw_v"].to(device), tr_f["raw_t"].to(device)
    for _ in range(cfg["eval_epochs"]):
        for idx in torch.randperm(len(rv_tr), device=device).split(256):
            if len(idx) < 4:
                continue
            opt_r.zero_grad(set_to_none=True)
            loss = cosine_infonce_loss(hv_p(rv_tr[idx]), ht_p(rt_tr[idx]))
            loss.backward()
            opt_r.step()
    with torch.no_grad():
        out["raw_ceiling"] = _recall_metrics(
            hv_p(te_f["raw_v"].to(device)).cpu(), ht_p(te_f["raw_t"].to(device)).cpu()
        )

    # Stage-2 TaskProjector
    pv = TaskProjector(cfg["proj_dim"], cfg["task_dim"], use_vib=True).to(device)
    pt = TaskProjector(cfg["proj_dim"], cfg["task_dim"], use_vib=True).to(device)
    opt = torch.optim.AdamW(
        [*pv.parameters(), *pt.parameters()], lr=2e-3, weight_decay=1e-4
    )
    cv_tr, uv_tr = tr_f["c_v"].to(device), tr_f["u_v"].to(device)
    ct_tr, ut_tr = tr_f["c_t"].to(device), tr_f["u_t"].to(device)
    best_r1, best_st = -1.0, None
    for _ in range(cfg["eval_epochs"]):
        pv.train()
        pt.train()
        for idx in torch.randperm(len(cv_tr), device=device).split(256):
            if len(idx) < 4:
                continue
            opt.zero_grad(set_to_none=True)
            zv, klv = pv(cv_tr[idx], uv_tr[idx])
            zt, klt = pt(ct_tr[idx], ut_tr[idx])
            (cosine_infonce_loss(zv, zt) + cfg["beta_task_kl"] * (klv + klt)).backward()
            opt.step()
        pv.eval()
        pt.eval()
        with torch.no_grad():
            r1 = _recall_metrics(
                pv(va_f["c_v"].to(device), va_f["u_v"].to(device))[0].cpu(),
                pt(va_f["c_t"].to(device), va_f["u_t"].to(device))[0].cpu(),
            )["i2t_R@1"]
            if r1 > best_r1:
                best_r1, best_st = (
                    r1,
                    (
                        copy.deepcopy(pv.state_dict()),
                        copy.deepcopy(pt.state_dict()),
                    ),
                )
    pv.load_state_dict(best_st[0])
    pt.load_state_dict(best_st[1])
    pv.eval()
    pt.eval()
    with torch.no_grad():
        tp_res = _recall_metrics(
            pv(te_f["c_v"].to(device), te_f["u_v"].to(device))[0].cpu(),
            pt(te_f["c_t"].to(device), te_f["u_t"].to(device))[0].cpu(),
        )
    tp_res["gates_vis_c_u"] = list(pv.gates())
    tp_res["gates_txt_c_u"] = list(pt.gates())
    out["task_projector"] = tp_res
    return out


def _score_mmimdb(y_va, p_va, y_te, p_te):
    ths = np.zeros(y_va.shape[1])
    grid = np.linspace(0.10, 0.85, 31)
    for c in range(y_va.shape[1]):
        ths[c] = grid[
            int(
                np.argmax(
                    [
                        f1_score(
                            y_va[:, c],
                            (p_va[:, c] >= t).astype(int),
                            zero_division=0,
                        )
                        for t in grid
                    ]
                )
            )
        ]
    preds = (p_te >= ths[None, :]).astype(int)
    return {
        "macro_f1": float(f1_score(y_te, preds, average="macro", zero_division=0))
        * 100.0,
        "micro_f1": float(f1_score(y_te, preds, average="micro", zero_division=0))
        * 100.0,
        "mAP": float(average_precision_score(y_te, p_te, average="macro")) * 100.0,
    }


def eval_mmimdb(
    tr_f: dict,
    va_f: dict,
    te_f: dict,
    tr_lbls,
    va_lbls,
    te_lbls,
    variant: str,
    cfg: dict,
    device: torch.device,
) -> dict:
    classes = sorted({g for label in tr_lbls for g in str(label).split("|") if g})
    lookup = {g: i for i, g in enumerate(classes)}

    def to_mat(lbls):
        y = torch.zeros(len(lbls), len(classes))
        for r, label in enumerate(lbls):
            for g in str(label).split("|"):
                if g in lookup:
                    y[r, lookup[g]] = 1.0
        return y

    y_tr, y_va, y_te = to_mat(tr_lbls), to_mat(va_lbls), to_mat(te_lbls)
    pos_c = y_tr.sum(0).clamp_min(1.0)
    pos_w = ((len(y_tr) - pos_c) / pos_c).clamp(1.0, 3.0).to(device)
    modes = (
        ["raw_ceiling", "c_only", "drop_vision", "drop_text"]
        if variant == "alignment_only"
        else [
            "raw_ceiling",
            "c_only",
            "u_only",
            "full",
            "drop_vision",
            "drop_text",
        ]
    )
    results = {}

    def get_x(f, mode):
        if mode == "raw_ceiling":
            return torch.cat((f["raw_v"], f["raw_t"]), dim=-1)
        if mode == "c_only":
            return torch.cat((f["c_v"], f["c_t"]), dim=-1)
        if mode == "u_only":
            return torch.cat((f["u_v"], f["u_t"]), dim=-1)
        if mode == "drop_vision":
            return (
                f["c_t"]
                if variant == "alignment_only"
                else torch.cat((f["c_t"], f["u_t"]), dim=-1)
            )
        if mode == "drop_text":
            return (
                f["c_v"]
                if variant == "alignment_only"
                else torch.cat((f["c_v"], f["u_v"]), dim=-1)
            )
        return torch.cat((f["c_v"], f["c_t"], f["u_v"], f["u_t"]), dim=-1)

    for mode in modes:
        x_tr, x_va, x_te = get_x(tr_f, mode), get_x(va_f, mode), get_x(te_f, mode)
        head = nn.Sequential(
            nn.LayerNorm(x_tr.shape[-1]),
            nn.Linear(x_tr.shape[-1], 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, len(classes)),
        ).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        best_va, best_st = -1.0, None
        x_tr_d, y_tr_d = x_tr.to(device), y_tr.to(device)
        for _ in range(cfg["eval_epochs"]):
            head.train()
            for idx in torch.randperm(len(x_tr_d), device=device).split(256):
                opt.zero_grad(set_to_none=True)
                loss_fn(head(x_tr_d[idx]), y_tr_d[idx]).backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                p_va = head(x_va.to(device)).sigmoid().cpu().numpy()
            f1_m = f1_score(
                y_va.numpy(),
                (p_va >= 0.45).astype(int),
                average="macro",
                zero_division=0,
            )
            if f1_m > best_va:
                best_va, best_st = f1_m, copy.deepcopy(head.state_dict())
        head.load_state_dict(best_st)
        head.eval()
        with torch.no_grad():
            results[mode] = _score_mmimdb(
                y_va.numpy(),
                head(x_va.to(device)).sigmoid().cpu().numpy(),
                y_te.numpy(),
                head(x_te.to(device)).sigmoid().cpu().numpy(),
            )

    # Stage-2 Gated VIB TaskProjector
    pv = TaskProjector(cfg["proj_dim"], cfg["task_dim"], use_vib=True).to(device)
    pt = TaskProjector(cfg["proj_dim"], cfg["task_dim"], use_vib=True).to(device)
    tp_head = nn.Sequential(
        nn.LayerNorm(2 * cfg["task_dim"]),
        nn.Dropout(0.3),
        nn.Linear(2 * cfg["task_dim"], len(classes)),
    ).to(device)
    opt = torch.optim.AdamW(
        [*pv.parameters(), *pt.parameters(), *tp_head.parameters()],
        lr=2e-3,
        weight_decay=1e-4,
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    cv_tr, uv_tr = tr_f["c_v"].to(device), tr_f["u_v"].to(device)
    ct_tr, ut_tr = tr_f["c_t"].to(device), tr_f["u_t"].to(device)
    y_tr_d = y_tr.to(device)
    best_va, best_tp = -1.0, None
    for _ in range(cfg["eval_epochs"]):
        pv.train()
        pt.train()
        tp_head.train()
        for idx in torch.randperm(len(y_tr_d), device=device).split(256):
            opt.zero_grad(set_to_none=True)
            zv, klv = pv(cv_tr[idx], uv_tr[idx])
            zt, klt = pt(ct_tr[idx], ut_tr[idx])
            (
                loss_fn(tp_head(torch.cat((zv, zt), -1)), y_tr_d[idx])
                + cfg["beta_task_kl"] * (klv + klt)
            ).backward()
            opt.step()
        pv.eval()
        pt.eval()
        tp_head.eval()
        with torch.no_grad():
            p_va = (
                tp_head(
                    torch.cat(
                        (
                            pv(va_f["c_v"].to(device), va_f["u_v"].to(device))[0],
                            pt(va_f["c_t"].to(device), va_f["u_t"].to(device))[0],
                        ),
                        -1,
                    )
                )
                .sigmoid()
                .cpu()
                .numpy()
            )
        f1_m = f1_score(
            y_va.numpy(), (p_va >= 0.45).astype(int), average="macro", zero_division=0
        )
        if f1_m > best_va:
            best_va, best_tp = (
                f1_m,
                (
                    copy.deepcopy(pv.state_dict()),
                    copy.deepcopy(pt.state_dict()),
                    copy.deepcopy(tp_head.state_dict()),
                ),
            )
    pv.load_state_dict(best_tp[0])
    pt.load_state_dict(best_tp[1])
    tp_head.load_state_dict(best_tp[2])
    pv.eval()
    pt.eval()
    tp_head.eval()
    with torch.no_grad():
        p_va = (
            tp_head(
                torch.cat(
                    (
                        pv(va_f["c_v"].to(device), va_f["u_v"].to(device))[0],
                        pt(va_f["c_t"].to(device), va_f["u_t"].to(device))[0],
                    ),
                    -1,
                )
            )
            .sigmoid()
            .cpu()
            .numpy()
        )
        p_te = (
            tp_head(
                torch.cat(
                    (
                        pv(te_f["c_v"].to(device), te_f["u_v"].to(device))[0],
                        pt(te_f["c_t"].to(device), te_f["u_t"].to(device))[0],
                    ),
                    -1,
                )
            )
            .sigmoid()
            .cpu()
            .numpy()
        )
    tp_s = _score_mmimdb(y_va.numpy(), p_va, y_te.numpy(), p_te)
    tp_s["gates_vis_c_u"] = list(pv.gates())
    tp_s["gates_txt_c_u"] = list(pt.gates())
    results["task_projector"] = tp_s
    return results
