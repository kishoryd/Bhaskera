"""
bhaskera.models.lora
====================
LoRA application with MoE awareness.

DTYPE NOTE (important — do not remove the cast below):
    PEFT initialises LoRA A/B in float32 for numerical stability.  FSDP2's
    `_init_mp_dtypes()` requires every parameter inside a shard group to
    share the same ORIGINAL dtype — MixedPrecisionPolicy only controls
    forward-time casting, not shard-init uniformity.  If the base model
    is loaded in bf16, leaving LoRA params in fp32 raises:

        AssertionError: FSDP expects uniform original parameter dtype
        but got {torch.float32, torch.bfloat16}

    So we cast LoRA params (the only trainable ones) to match the base
    dtype at apply time **under FSDP only**.  This is the same pattern
    HF Trainer and PEFT's own FSDP examples use.

    Trade-off (FSDP path): AdamW moments for LoRA are stored in bf16
    instead of fp32, which is slightly noisier.  In practice this is
    fine for LoRA SFT — the loss of precision is small and
    `reduce_dtype=float32` in the FSDP MixedPrecisionPolicy keeps
    gradient reductions in fp32.

    If you need true fp32 master weights for LoRA, load the BASE model
    in fp32 instead (set `model.dtype: float32` in your config) and let
    MixedPrecisionPolicy(param_dtype=bf16) cast at forward time.  That
    costs ~2x the base-param memory but everything is uniform fp32 at
    shard-init so no manual cast is needed.

DDP-parity fix (this revision):
    DDP has no dtype-uniformity requirement, and casting LoRA params
    to bf16 under DDP is actively harmful:

      * AdamW state (exp_avg, exp_avg_sq) is allocated to match the
        param dtype. With params in bf16 and β₂=0.95, the second-moment
        update `v ← β₂·v + (1-β₂)·g²` quantises most LoRA gradients to
        zero at typical LRs (~2e-4), starving the optimiser.
      * The DDP forward already uses torch.autocast (see trainer/loop.py
        line ~9893), which expects fp32 master weights and casts to bf16
        inside the forward. Pre-casting defeats this design.

    So under DDP we keep LoRA params in PEFT's default fp32. Works for
    both dense and MoE — the dtype concern is purely an FSDP shard-init
    constraint.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from bhaskera.introspect import _EXPERT_LEAF_NAMES, ModelProfile

logger = logging.getLogger(__name__)


# PEFT refuses an adapter on these Mamba layer parts (their fused kernels read the weights directly).
MAMBA_NO_LORA = ("out_proj", "conv1d")


def _has_mamba(model: nn.Module) -> bool:
    """True when the model has Mamba layers (Nemotron-H, Jamba, ...)."""
    return any("mamba" in type(module).__name__.lower() for module in model.modules())


def _without_mamba_parts(model: nn.Module, targets: Optional[list[str]]) -> Optional[list[str]]:
    """The targets less the Mamba parts PEFT refuses, when the model has Mamba layers."""
    if not targets or not _has_mamba(model):
        return targets
    kept = [name for name in targets if name not in MAMBA_NO_LORA]
    if len(kept) < len(targets):
        logger.info(f"LoRA: left out {sorted(set(targets) - set(kept))}, which PEFT does not allow on Mamba layers")
    return kept


def _auto_targets(cfg) -> bool:
    return cfg.lora.target_modules == ["auto"] or cfg.lora.target_modules == "auto"


def _lora_targets(model: nn.Module, cfg, profile: ModelProfile) -> Optional[list[str]]:
    """The module names that get an adapter; None leaves the choice to PEFT's defaults."""
    configured = cfg.lora.target_modules
    if _auto_targets(cfg):
        targets: Optional[list[str]] = list(profile.lora_targets) if profile.lora_targets else None
        if targets is None:
            logger.warning("Auto LoRA targets: introspection found nothing, falling back to PEFT defaults")
        targets = _without_mamba_parts(model, targets)
    else:
        targets = list(configured)

    # Auto-detection samples one language-model decoder layer, whose linear names (q_proj, ...) differ from an encoder
    # block's (qkv, proj, linear_fc1, ...). Without this, listing an encoder in lora.encoders would create no adapter on it.
    if profile.is_multimodal and _auto_targets(cfg):
        wanted = set(getattr(cfg.lora, "encoders", []) or [])
        extra: set[str] = set()
        for enc in profile.encoders:
            if enc.modality in wanted and enc.blocks:
                extra |= {n.split(".")[-1] for n, m in enc.blocks[0].named_modules() if isinstance(m, nn.Linear)}
        if extra:
            targets = sorted(set(targets or []) | extra)
            logger.info(f"LoRA: auto targets extended with encoder linears {sorted(extra)}")

    # MoE with include_experts: add the experts' own linears to a hand-written list.
    if profile.is_moe and getattr(cfg.lora, "include_experts", False):
        if targets and configured != ["auto"]:
            expert_linears = _find_expert_linear_names(model, profile)
            for short_name in expert_linears:
                if short_name not in targets:
                    targets.append(short_name)
            logger.info(f"Added expert LoRA targets: {expert_linears}")
    return targets


def _lora_exclude_pattern(cfg, profile: ModelProfile) -> str | None:
    """A regular expression for the modules that must not get an adapter (PEFT full-matches it against each module path)."""
    exclude: str | None = None

    # PEFT matches by name, so the MLP names would also hit every expert. Exclude experts unless include_experts.
    if profile.is_moe and profile.expert_modules and not getattr(cfg.lora, "include_experts", False):
        containers = "|".join(sorted(_EXPERT_LEAF_NAMES))
        exclude = rf"(.*\.)?({containers})\.\d+\..*"
        logger.info(f"LoRA: excluding expert modules (include_experts=false): {exclude}")

    # Multimodal models: adapters go on the language model only. Encoder linears use other names (qkv, proj,
    # linear_fc1), but a name match must never reach an encoder by accident. Encoders listed in lora.encoders are the exception.
    if profile.is_multimodal:
        from .multimodal import encoder_exclude_regex
        allowed = set(getattr(cfg.lora, "encoders", []) or [])
        skipped = [e.modality for e in profile.encoders if e.modality not in allowed]
        encoder_exclude = encoder_exclude_regex(skipped)
        if encoder_exclude:
            exclude = encoder_exclude if exclude is None else f"(?:{exclude})|(?:{encoder_exclude})"
            logger.info(f"LoRA: excluding encoders {skipped} (add to lora.encoders to train them)")
    return exclude


def _set_lora_dtype(model: nn.Module, cfg, profile: ModelProfile) -> None:
    """Under FSDP, cast the LoRA weights to the base model's dtype (see the note at the top of this file); under DDP, leave them in fp32."""
    strategy = cfg.training.distributed.strategy.lower()
    if strategy == "fsdp":
        target_dtype = profile.model_dtype
        cast_count = 0
        for _, param in model.named_parameters():
            if param.requires_grad and param.dtype != target_dtype:
                param.data = param.data.to(target_dtype)
                cast_count += 1
        if cast_count:
            logger.info(
                f"FSDP: cast {cast_count} LoRA parameter tensors to {target_dtype} "
                "(FSDP2 requires uniform param dtype within a shard group)"
            )
    else:
        fp32_count = sum(1 for _, p in model.named_parameters() if p.requires_grad and p.dtype == torch.float32)
        logger.info(
            f"{strategy.upper()}: keeping {fp32_count} LoRA parameter tensors in fp32 "
            "(autocast handles forward-time bf16; AdamW master weights stay fp32)"
        )


def _exact_targets_beside_stacked_experts(model: nn.Module, cfg, profile: ModelProfile, target_modules) -> list:
    """transformers 5 stores a block's experts as stacked 3-D weights. For MoE model types it knows, PEFT turns a bare
    name such as "down_proj" into a target on those weights, which puts LoRA on every expert again. Without
    lora.include_experts, name the matching nn.Linear layers outside the expert containers by full path instead:
    PEFT never rewrites full paths."""
    if (not profile.is_moe or not getattr(profile, "fused_expert_modules", None)
            or getattr(cfg.lora, "include_experts", False) or not isinstance(target_modules, (list, tuple))):
        return []
    wanted = set(target_modules)
    return [n for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in wanted
            and not any(part.lower() in _EXPERT_LEAF_NAMES for part in n.split(".")[:-1])]


def apply_lora(model: nn.Module, cfg, profile: ModelProfile) -> nn.Module:
    """Wrap the model with LoRA adapters; on MoE models the router is then frozen."""
    try:
        from peft import LoraConfig as PeftLoraConfig
        from peft import TaskType, get_peft_model
    except ImportError as e:
        raise ImportError("pip install peft  # required for LoRA") from e

    target_modules = _lora_targets(model, cfg, profile)
    exclude_modules = _lora_exclude_pattern(cfg, profile)

    peft_kwargs = dict(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias="none",
    )
    if target_modules is not None:
        peft_kwargs["target_modules"] = target_modules
    if exclude_modules is not None:
        peft_kwargs["exclude_modules"] = exclude_modules
    exact = _exact_targets_beside_stacked_experts(model, cfg, profile, target_modules)
    if exact:
        peft_kwargs["target_modules"] = exact
        logger.info(f"LoRA: {len(exact)} linear layers targeted by full name (stacked experts left frozen)")
    modules_to_save = getattr(cfg.lora, "modules_to_save", [])
    if modules_to_save:
        peft_kwargs["modules_to_save"] = list(modules_to_save)

    model = get_peft_model(model, PeftLoraConfig(**peft_kwargs))
    _set_lora_dtype(model, cfg, profile)

    # Freeze router / gate weights: critical for MoE stability.
    if profile.is_moe and router_frozen(cfg):
        _freeze_router_weights(model, profile)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info(
        f"LoRA applied | targets={target_modules} | "
        f"trainable={trainable:,} ({100 * trainable / total:.2f}%)"
    )
    return model


_ROUTER_LEAVES = ("gate", "router", "gating", "switch", "shared_expert_gate")


def router_frozen(cfg) -> bool:
    """Router weights stay frozen unless lora.freeze_router or moe.freeze_router is false."""
    return (bool(getattr(getattr(cfg, "lora", None), "freeze_router", True))
            and bool(getattr(getattr(cfg, "moe", None), "freeze_router", True)))


def is_router_param(pname: str, profile: ModelProfile) -> bool:
    """True for a router/gate weight. Matches the owning module's name, never a substring of
    the parameter path: "gate" is inside every SwiGLU gate_proj (and its LoRA tensors)."""
    if "lora_" in pname:
        return False
    module = pname.rsplit(".", 1)[0]
    if any(module == r or module.endswith("." + r) for r in profile.router_module_names):
        return True
    return module.rsplit(".", 1)[-1] in _ROUTER_LEAVES


def _freeze_router_weights(model: nn.Module, profile: ModelProfile) -> None:
    """Freeze all gate/router parameters to prevent MoE routing collapse."""
    frozen = 0
    for pname, param in model.named_parameters():
        if is_router_param(pname, profile) and param.requires_grad:
            param.requires_grad_(False)
            frozen += 1
    if frozen:
        logger.info(f"Froze {frozen} router/gate parameter tensors")


def _find_expert_linear_names(model: nn.Module, profile: ModelProfile) -> list[str]:
    if not profile.expert_modules:
        return []
    sample = profile.expert_modules[0]
    names: set[str] = set()
    for name, mod in sample.named_modules():
        if isinstance(mod, nn.Linear):
            names.add(name.split(".")[-1])
    return sorted(names)
