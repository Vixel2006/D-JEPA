from __future__ import annotations

import os

import torch
import torch.nn as nn


def _init_distributed() -> tuple[int, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if (
        world > 1
        and torch.distributed.is_available()
        and not torch.distributed.is_initialized()
    ):
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    else:
        rank, world = 0, 1
    local = int(os.environ.get("LOCAL_RANK", str(rank % max(world, 1))))
    if torch.cuda.is_available() and world > 1:
        torch.cuda.set_device(local)
    return rank, world, local


def _barrier():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def _ddp_wrap(module: nn.Module, world: int, device: torch.device) -> nn.Module:
    if world > 1 and device.type == "cuda":
        return torch.nn.parallel.DistributedDataParallel(
            module, device_ids=[device.index or 0], find_unused_parameters=True
        )
    return module


def _unwrap(module: nn.Module) -> nn.Module:
    return module.module if hasattr(module, "module") else module
