"""
bhaskera.introspect
===================
Auto-detect model architecture properties — MoE topology, layer classes,
LoRA targets, dtype, aux-loss support — by walking the module tree once.

Returns a ModelProfile consumed by models/, distributed/, and trainer/.
Zero hardcoded class names. Works for any HuggingFace CausalLM.

Router-detection fix (this revision):
    Previously routers were identified by substring matching against
    {"gate", "router", "switch", "gating"} on every nn.Module leaf name.
    The substring "gate" matches "gate_proj" → every SwiGLU model
    (Llama, Mistral, Qwen, Gemma, etc.) had its gate_proj mis-flagged
    as an MoE router and excluded from LoRA targets.

    The fix is structural: a real MoE router is always a parameter-bearing
    sibling of an `experts` ModuleList. We find the parents of expert
    containers first, then only look for routers inside those parents.
    SwiGLU's gate_proj is a sibling of up_proj/down_proj — never a sibling
    of an experts container — so it's correctly classified as a regular
    projection.

    Works generically for any architecture: dense models get no routers
    detected (correct), MoE models get exactly their gate/router modules
    detected (correct), and LoRA target auto-discovery picks up all
    non-router nn.Linear leaves in the decoder layer.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# Profile dataclass — everything the pipeline needs to know

@dataclass
class ModelProfile:
    # Architecture type
    is_moe: bool = False
    num_experts: int = 0
    num_shared_experts: int = 0
    experts_per_token: int = 0

    # Layer classes (resolved types, not strings)
    decoder_layer_cls: Optional[type] = None
    expert_module_cls: Optional[type] = None

    # Actual module references for FSDP per-expert sharding
    expert_modules: list[nn.Module] = field(default_factory=list)
    # Fused experts (Qwen3-VL-MoE, transformers >= 5 MoE): one module per layer holding
    # every expert as a 3-D weight [num_experts, ...] instead of a ModuleList of experts.
    # Not LoRA targets (no nn.Linear inside) and not shardable per expert.
    fused_expert_modules: list[nn.Module] = field(default_factory=list)
    # parameters of experts stored stacked for training (moe_experts.stack_experts_for_training); 0 when not stacked
    stacked_expert_numel: int = 0

    # Router / gate module names for freezing
    router_module_names: list[str] = field(default_factory=list)

    has_aux_loss: bool = False
    fused_ce: bool = False                   # the LM head computes the loss itself (models/fused_ce.py)
    aux_loss_attr: str = "aux_loss"          # "aux_loss" or "router_logits" style

    lora_targets: list[str] = field(default_factory=list)

    model_dtype: torch.dtype = torch.bfloat16

    num_hidden_layers: int = 0
    model_type: str = ""

    # Multimodal models (models/multimodal.py): every encoder tower (vision, audio) with its
    # blocks. Encoder blocks are their own FSDP shard units and are never LoRA targets by default.
    is_multimodal: bool = False
    encoders: list = field(default_factory=list)   # list[bhaskera.models.multimodal.Encoder]


# Main entry point

def introspect_model(model: nn.Module) -> ModelProfile:
    """
    Walk a loaded model ONCE and populate a ModelProfile.
    No hardcoded class names — pure structural detection.
    """
    profile = ModelProfile()

    config = getattr(model, "config", None)
    if config is None:
        logger.warning("Model has no .config — introspection will be limited")
        profile.model_dtype = _detect_dtype_from_params(model)
        return profile

    # ── Basic metadata ──────────────────────────────────────────────
    # Multimodal models keep layer counts, experts and the like under
    # config.text_config; for text-only models that is the config itself.
    from bhaskera.models.multimodal import find_encoders, is_multimodal_config, text_config
    tcfg = text_config(config)
    profile.model_type = getattr(config, "model_type", "")
    profile.num_hidden_layers = getattr(tcfg, "num_hidden_layers", 0)
    profile.model_dtype = _resolve_dtype(model, config)

    # ── Encoders (vision, audio towers) ─────────────────────────────
    if is_multimodal_config(config):
        profile.encoders = find_encoders(model, config)
        profile.is_multimodal = bool(profile.encoders)

    # ── MoE detection from config ───────────────────────────────────
    profile.is_moe = _detect_moe_from_config(tcfg)
    if profile.is_moe:
        profile.num_experts = _read_num_experts(tcfg)
        profile.num_shared_experts = _read_num_shared_experts(tcfg)
        profile.experts_per_token = _read_experts_per_token(tcfg)

    # ── Structural detection from module tree ───────────────────────
    decoder_cls = _find_decoder_layer_cls(model, profile.num_hidden_layers)
    profile.decoder_layer_cls = decoder_cls

    # MoE structural detection (validates / supplements config detection)
    expert_cls, expert_modules, router_names, fused = _find_moe_components(model)
    profile.fused_expert_modules = fused
    if fused:
        profile.router_module_names = router_names
    if expert_modules:
        profile.is_moe = True  # structural override — always trust the tree
        profile.expert_module_cls = expert_cls
        profile.expert_modules = expert_modules
        profile.router_module_names = router_names
        if profile.num_experts == 0:
            profile.num_experts = len(expert_modules) // max(profile.num_hidden_layers, 1)

    # ── Aux loss detection ──────────────────────────────────────────
    profile.has_aux_loss = _detect_aux_loss(tcfg)
    profile.aux_loss_attr = _detect_aux_loss_attr(tcfg)

    # ── LoRA targets ────────────────────────────────────────────────
    profile.lora_targets = _find_lora_targets(model, decoder_cls, profile.router_module_names)

    _log_profile(profile)
    return profile


# MoE config detection

_MOE_CONFIG_KEYS = [
    "num_local_experts",  # Mixtral, Qwen2MoE, Param2
    "num_experts",        # some custom models
    "n_routed_experts",   # DeepSeek
    "num_experts_per_tok",
    "num_moe_experts",
]


def _detect_moe_from_config(config) -> bool:
    """Check if HF config has any MoE-related attributes."""
    for key in _MOE_CONFIG_KEYS:
        val = getattr(config, key, None)
        if val is not None and val > 0:
            return True
    # Some models just set model_type with "moe" in it
    model_type = getattr(config, "model_type", "")
    if "moe" in model_type.lower():
        return True
    return False


def _read_num_experts(config) -> int:
    """Read total number of experts from config — tries multiple attribute names."""
    for key in ["num_local_experts", "num_experts", "n_routed_experts", "num_moe_experts"]:
        val = getattr(config, key, None)
        if val is not None and val > 0:
            return int(val)
    return 0


def _read_num_shared_experts(config) -> int:
    for key in ["num_shared_experts", "n_shared_experts", "num_shared_expert"]:
        val = getattr(config, key, None)
        if val is not None and val > 0:
            return int(val)
    return 0


def _read_experts_per_token(config) -> int:
    for key in ["num_experts_per_tok", "top_k", "num_selected_experts", "experts_per_token"]:
        val = getattr(config, key, None)
        if val is not None and val > 0:
            return int(val)
    return 2  # default for most MoE models


# Structural detection — decoder layers

# Common attribute names for the main layer container across architectures
_LAYER_CONTAINER_ATTRS = [
    ("model", "layers"),       # LLaMA, Mistral, Mixtral, Qwen, Param2
    ("transformer", "h"),      # GPT-2, Falcon
    ("gpt_neox", "layers"),    # GPT-NeoX, Pythia
    ("model", "decoder", "layers"),  # BART / OPT-style
    ("model", "language_model", "layers"),  # image-text: Qwen2/3-VL, Llava-style (transformers >= 4.52)
    ("language_model", "model", "layers"),  # image-text: older Llava / PaliGemma layout
    ("thinker", "model", "layers"),         # Qwen2.5/3-Omni (the thinker is the part that reads audio, image, text)
]


def _find_decoder_layer_cls(model: nn.Module, expected_count: int) -> Optional[type]:
    """
    Find the decoder layer class by locating the container that holds
    exactly `expected_count` children of the same type.
    Tries known attribute paths first, then brute-force walks.
    """
    # Fast path: try common attribute paths
    for attr_path in _LAYER_CONTAINER_ATTRS:
        container = model
        for attr in attr_path:
            container = getattr(container, attr, None)
            if container is None:
                break
        if container is not None and isinstance(container, nn.ModuleList):
            children = list(container.children())
            if len(children) >= 1:
                cls = type(children[0])
                # Verify all are the same class
                if all(type(c) == cls for c in children):
                    if expected_count == 0 or len(children) == expected_count:
                        logger.info(
                            f"Decoder layer class: {cls.__name__} "
                            f"({len(children)} layers via fast path)"
                        )
                        return cls

    # Slow path: brute-force walk — find any ModuleList whose children
    # all share a type and whose count matches expected_count
    if expected_count > 0:
        for name, module in model.named_modules():
            if isinstance(module, nn.ModuleList):
                children = list(module.children())
                if len(children) == expected_count:
                    cls = type(children[0])
                    if all(type(c) == cls for c in children):
                        logger.info(
                            f"Decoder layer class: {cls.__name__} "
                            f"({len(children)} layers via brute-force)"
                        )
                        return cls

    logger.warning("Could not auto-detect decoder layer class")
    return None


# Structural detection — MoE experts and routers
#
# Design (this revision):
#   1. Walk the tree once collecting all parameter-bearing leaf modules
#      whose leaf name signals "experts container" (an nn.ModuleList).
#   2. Record the dotted parent path of each experts container.
#   3. ONLY inside those parent paths, look for parameter-bearing modules
#      whose leaf name signals "router/gate". This guarantees we never
#      match SwiGLU's gate_proj (its parent is the MLP block, not an MoE
#      expert container).
#   4. Handle shared experts as a separate, structural pass.
#
# The result generalises:
#   * Dense models (Llama, Mistral, Qwen, Gemma, Phi, ...): no expert
#     containers → no routers detected → gate_proj/up_proj/down_proj all
#     reach LoRA targets correctly.
#   * MoE models (Mixtral, Qwen2-MoE, DeepSeek-MoE, Param2, ...): every
#     experts ModuleList found → its sibling gate/router/switch/gating
#     module detected → router excluded from LoRA targets.

_EXPERT_LEAF_NAMES = {"experts", "local_experts", "routed_experts"}
_SHARED_EXPERT_HINTS = ("shared_expert", "shared_experts")
_ROUTER_LEAF_HINTS = ("gate", "router", "switch", "gating")
# Names ending in these are projections, never routers — even if their
# leaf name happens to contain a router keyword as a substring.
_PROJECTION_SUFFIXES = ("_proj", "_projection", "_linear", "_in", "_out")


def _looks_like_projection(leaf_name_lower: str) -> bool:
    """A leaf name like 'gate_proj' is a projection, not a router."""
    return any(leaf_name_lower.endswith(s) for s in _PROJECTION_SUFFIXES)


def _looks_like_router(leaf_name_lower: str) -> bool:
    """True iff leaf_name suggests a router/gate AND isn't a projection."""
    if _looks_like_projection(leaf_name_lower):
        return False
    return any(hint in leaf_name_lower for hint in _ROUTER_LEAF_HINTS)


def _leaf_of(name: str) -> str:
    """Last part of a dotted module name, lower case ("" for the model itself)."""
    return name.split(".")[-1].lower() if name else ""


def _parent_of(name: str) -> str:
    return ".".join(name.split(".")[:-1])


@dataclass
class _MoeScan:
    """What the walk over the model has found so far."""
    expert_cls: Optional[type] = None
    expert_modules: list = field(default_factory=list)
    fused_experts: list = field(default_factory=list)
    expert_parent_paths: set = field(default_factory=set)  # a router can only sit next to one of these


def _find_expert_lists(model: nn.Module, scan: _MoeScan) -> None:
    """Step 1: every "experts" ModuleList with at least two experts."""
    for name, module in model.named_modules():
        if _leaf_of(name) in _EXPERT_LEAF_NAMES and isinstance(module, nn.ModuleList):
            children = list(module.children())
            if len(children) >= 2:
                if scan.expert_cls is None:
                    scan.expert_cls = type(children[0])
                scan.expert_modules.extend(children)
                scan.expert_parent_paths.add(_parent_of(name))


def _find_fused_experts(model: nn.Module, scan: _MoeScan) -> None:
    """Step 2: an "experts" module with no per-expert children whose own weights are 3-D (first dimension = expert).
    Its parent is an MoE block too, so the router next to it is found by the router step."""
    for name, module in model.named_modules():
        if _leaf_of(name) in _EXPERT_LEAF_NAMES and not isinstance(module, nn.ModuleList):
            own = list(module.parameters(recurse=False))
            # children without weights (e.g. the activation function) are fine
            has_weighted_children = any(True for c in module.children() for _ in c.parameters())
            if own and all(p.dim() == 3 for p in own) and not has_weighted_children:
                scan.fused_experts.append(module)
                scan.expert_parent_paths.add(_parent_of(name))


def _find_shared_experts(model: nn.Module, scan: _MoeScan) -> None:
    """Step 3: shared-expert blocks, found by a name hint. They sit next to (or instead of) the main experts,
    so their parent counts as an MoE block for router detection."""
    for name, module in model.named_modules():
        if not any(hint in _leaf_of(name) for hint in _SHARED_EXPERT_HINTS):
            continue
        if isinstance(module, nn.ModuleList):
            for child in module.children():
                if child not in scan.expert_modules:
                    scan.expert_modules.append(child)
            scan.expert_parent_paths.add(_parent_of(name))
        elif list(module.parameters()) and module not in scan.expert_modules:  # a single-module shared expert
            scan.expert_modules.append(module)
            scan.expert_parent_paths.add(_parent_of(name))


def _find_routers(model: nn.Module, scan: _MoeScan) -> list[str]:
    """Step 4: router modules, looked for only next to an experts container. SwiGLU's gate_proj has the MLP
    block as its parent, not an MoE block, so it is correctly left out."""
    router_names: list[str] = []
    if not scan.expert_parent_paths:
        return router_names
    for name, module in model.named_modules():
        if not name or _parent_of(name) not in scan.expert_parent_paths:
            continue
        if _looks_like_router(_leaf_of(name)) and list(module.parameters()):
            router_names.append(name)
    return router_names


def _find_moe_components(
    model: nn.Module,
) -> tuple[Optional[type], list[nn.Module], list[str], list[nn.Module]]:
    """
    Walk the model tree structurally to identify expert modules and
    their associated router/gate modules.

    Returns:
        expert_cls:      type of individual expert (or None)
        expert_modules:  flat list of all expert nn.Module instances
        router_names:    list of full dotted names of router/gate modules
                         (only those sitting next to an experts container)
        fused_experts:   expert containers that hold all experts as 3-D weights
    """
    scan = _MoeScan()
    _find_expert_lists(model, scan)
    _find_fused_experts(model, scan)
    _find_shared_experts(model, scan)
    router_names = _find_routers(model, scan)

    if scan.expert_modules:
        class_name = scan.expert_cls.__name__ if scan.expert_cls else "N/A"
        logger.info(
            f"MoE detected: {len(scan.expert_modules)} expert modules, "
            f"expert class={class_name}, "
            f"{len(router_names)} router modules, "
            f"{len(scan.expert_parent_paths)} expert-block parents"
        )
    if scan.fused_experts:
        logger.info(f"MoE detected: {len(scan.fused_experts)} fused expert blocks "
                    f"({type(scan.fused_experts[0]).__name__}), {len(router_names)} router modules")
    return scan.expert_cls, scan.expert_modules, router_names, scan.fused_experts


# Aux loss detection

def _detect_aux_loss(config) -> bool:
    """Check if the model config indicates auxiliary loss support."""
    # HuggingFace standard: router_aux_loss_coef > 0
    coef = getattr(config, "router_aux_loss_coef", None)
    if coef is not None and coef > 0:
        return True
    # Some models use these
    for attr in ["aux_loss_alpha", "moe_aux_loss_coeff", "output_router_logits"]:
        val = getattr(config, attr, None)
        if val is not None and val:
            return True
    # If it's MoE, assume aux loss is available
    if _detect_moe_from_config(config):
        return True
    return False


def _detect_aux_loss_attr(config) -> str:
    """Determine how the model exposes auxiliary loss."""
    # Most HF MoE models put it in output.aux_loss when output_router_logits=True
    if hasattr(config, "output_router_logits"):
        return "aux_loss"
    # DeepSeek-style: separate attribute
    if hasattr(config, "aux_loss_alpha"):
        return "aux_loss"
    return "aux_loss"  # safe default


# LoRA target discovery

def _find_lora_targets(
    model: nn.Module,
    decoder_cls: Optional[type],
    router_names: list[str],
) -> list[str]:
    """
    Inspect one decoder layer to find all nn.Linear module names.
    Excludes router/gate modules (identified STRUCTURALLY via router_names,
    not via fragile substring matching against the leaf name).

    Returns short names like ['q_proj', 'k_proj', 'v_proj', 'o_proj',
    'gate_proj', 'up_proj', 'down_proj'].
    """
    if decoder_cls is None:
        return []

    # Grab one decoder layer instance
    sample_layer = None
    for module in model.modules():
        if isinstance(module, decoder_cls):
            sample_layer = module
            break
    if sample_layer is None:
        return []

    # Build set of leaf names that are routers (precise structural list
    # from _find_moe_components — for dense models this is empty).
    router_leaf_names: set[str] = set()
    for rn in router_names:
        if rn:
            router_leaf_names.add(rn.split(".")[-1])

    targets: set[str] = set()
    for name, mod in sample_layer.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        short_name = name.split(".")[-1]
        # ONLY excludes leaf names that the structural router pass
        # explicitly identified. No fragile substring matching here.
        if short_name in router_leaf_names:
            continue
        targets.add(short_name)

    result = sorted(targets)
    logger.info(f"Auto-detected LoRA targets: {result}")
    return result


# Dtype resolution

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _resolve_dtype(model: nn.Module, config) -> torch.dtype:
    """
    Determine the model's native dtype.
    Priority: config.torch_dtype > first parameter dtype > bfloat16 fallback.
    """
    # HF stores this as a string or torch.dtype
    cfg_dtype = getattr(config, "torch_dtype", None)
    if cfg_dtype is not None:
        if isinstance(cfg_dtype, torch.dtype):
            return cfg_dtype
        if isinstance(cfg_dtype, str) and cfg_dtype in _DTYPE_MAP:
            return _DTYPE_MAP[cfg_dtype]

    return _detect_dtype_from_params(model)


def _detect_dtype_from_params(model: nn.Module) -> torch.dtype:
    """Read dtype from the first parameter."""
    for p in model.parameters():
        return p.dtype
    return torch.bfloat16


# Logging

def _log_profile(profile: ModelProfile) -> None:
    lines = [
        f"  model_type       = {profile.model_type}",
        f"  is_moe           = {profile.is_moe}",
        f"  num_experts      = {profile.num_experts}",
        f"  shared_experts   = {profile.num_shared_experts}",
        f"  experts_per_tok  = {profile.experts_per_token}",
        f"  decoder_cls      = {profile.decoder_layer_cls.__name__ if profile.decoder_layer_cls else 'None'}",
        f"  expert_cls       = {profile.expert_module_cls.__name__ if profile.expert_module_cls else 'None'}",
        f"  expert_modules   = {len(profile.expert_modules)}"
        + (f" (+{len(profile.fused_expert_modules)} fused expert blocks)" if profile.fused_expert_modules else ""),
        f"  router_modules   = {len(profile.router_module_names)}",
        f"  has_aux_loss     = {profile.has_aux_loss}",
        f"  lora_targets     = {profile.lora_targets}",
        f"  model_dtype      = {profile.model_dtype}",
        f"  hidden_layers    = {profile.num_hidden_layers}",
        f"  multimodal       = {profile.is_multimodal}"
        + (" (" + ", ".join(f"{e.modality}: {len(e.blocks)} x {e.block_cls.__name__ if e.block_cls else 'None'}"
                              for e in profile.encoders) + ")"
           if profile.is_multimodal else ""),
    ]
    logger.info("ModelProfile:\n" + "\n".join(lines))
