"""
bhaskera.distributed.ddp
========================
DDP wrap. MoE-aware: forces find_unused_parameters=True for MoE so routing
to a subset of experts per forward pass doesn't crash DDP.


"""
from __future__ import annotations

import logging

import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from bhaskera.introspect import ModelProfile
from .activation_ckpt import apply_activation_checkpointing

logger = logging.getLogger(__name__)


def _ddp_flags(ddp_cfg, profile: ModelProfile) -> tuple[bool, bool]:
    """(find_unused_parameters, static_graph) as they will be used."""
    # MoE forces find_unused_parameters on: expert routing touches a different subset of parameters on every forward.
    find_unused = ddp_cfg.find_unused_parameters
    if profile.is_moe and not find_unused:
        logger.warning(
            "MoE detected: forcing find_unused_parameters=True for DDP "
            "(not all expert params are used every forward pass)."
        )
        find_unused = True

    # DDP needs find_unused_parameters=False for static_graph=True: log it and turn static_graph off instead of crashing.
    static_graph = ddp_cfg.static_graph
    if static_graph and find_unused:
        logger.warning(
            "DDP: static_graph=True is incompatible with "
            "find_unused_parameters=True (MoE forces the latter). "
            "Disabling static_graph for this run."
        )
        static_graph = False
    return find_unused, static_graph


def expert_slices(model: nn.Module) -> list[str]:
    """Names of the expert tensors that expert parallelism shared out (expert_parallel.py records them in _bk_sliced)."""
    names = []
    for module_name, module in model.named_modules():
        for key in getattr(module, "_bk_sliced", {}):
            names.append(f"{module_name}.{key}" if module_name else key)
    return names


def keep_expert_slices(model: nn.Module) -> int:
    """Tell DDP to leave the shared-out experts alone. At start-up DDP copies every parameter of rank 0 to all GPUs,
    frozen ones too; with expert parallelism each GPU holds different experts, so that copy would give every GPU rank 0's
    experts under its own expert numbers (the run trains, but on a broken model). The experts are frozen, so they need no
    gradient exchange either. Returns the number of tensors left out."""
    names = expert_slices(model)
    if names:
        DDP._set_params_and_buffers_to_ignore_for_model(model, names)
    return len(names)


def wrap_ddp(model: nn.Module, cfg, local_rank: int, profile: ModelProfile) -> nn.Module:
    ddp_cfg = cfg.training.distributed.ddp
    find_unused, static_graph = _ddp_flags(ddp_cfg, profile)

    # Activation checkpointing goes in BEFORE the DDP wrap: per expert on MoE models, per decoder layer on dense ones.
    # Non-reentrant checkpointing is gradient-correct under DDP's collectives.
    if ddp_cfg.activation_checkpointing:
        apply_activation_checkpointing(
            model, profile, profile.decoder_layer_cls
        )
        logger.info(
            "DDP: activation checkpointing applied "
            f"({'per-expert' if profile.is_moe else 'per-decoder-layer'})"
        )

    # .to() and DDP() are separate statements so the checkpointing hooks are installed before DDP snapshots the parameter graph.
    model = model.to(local_rank)
    kept = keep_expert_slices(model)
    if kept:
        logger.info(f"DDP: {kept} expert tensors shared out by expert parallelism are left out of DDP's copy and exchange")

    wrapped = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=find_unused,
        gradient_as_bucket_view=ddp_cfg.gradient_as_bucket_view,
        broadcast_buffers=ddp_cfg.broadcast_buffers,
        static_graph=static_graph,
    )

    # The training loop reads the effective static_graph from here, under a name that is the same on every PyTorch version.
    try:
        wrapped._bhaskera_static_graph = static_graph
    except Exception:
        pass

    logger.info(
        f"DDP wrap complete | find_unused={find_unused} "
        f"| ac={ddp_cfg.activation_checkpointing} "
        f"| static_graph={static_graph} "
        f"| moe={profile.is_moe}"
    )
    return wrapped
