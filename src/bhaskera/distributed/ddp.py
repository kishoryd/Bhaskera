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
