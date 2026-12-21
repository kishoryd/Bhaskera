"""
bhaskera.models.multimodal
==========================
Helpers for models that read more than text (Qwen3-VL for images and video,
Qwen2.5-Omni for audio as well): telling them apart from text-only models,
finding every *encoder* (the vision tower, the audio tower), and the settings
checks that must fail before any GPU is allocated.

An encoder turns one modality into embeddings that the language model reads next
to the text. Each one is a tower of identical transformer blocks plus a few small
layers (patch embedding, merger). ExaAI treats them all the same way:

  * every encoder block is its own FSDP shard unit (distributed/fsdp.py),
  * encoders are frozen by default and are never LoRA targets by default,
  * the data path has one processor plugin per modality (data/).

So adding a modality means adding one row to `ENCODER_SPECS` and one data plugin,
not new code in the trainer or the sharding.

A text-only model is built from `AutoModelForCausalLM`, an image-text model (a
`vision_config` in its Hugging Face config) from `AutoModelForImageTextToText`, an Omni
model from its thinker class (see `model_class_and_config`).
Everything else in ExaAI reads the ModelProfile, which carries `encoders`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, Optional

import torch.nn as nn

logger = logging.getLogger(__name__)

from bhaskera.mm_settings import (DATA_MODALITIES, _KIND_ALIASES, normalize_kind,  # noqa: E402,F401  (re-exported)
                                  check_multimodal_settings)

# modality -> (attribute of the HF config that marks it, names the tower goes by in the module tree)
ENCODER_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "vision": ("vision_config", ("visual", "vision_tower", "vision_model")),
    "audio":  ("audio_config",  ("audio_tower", "audio_encoder", "audio_model")),
}
MODALITIES = tuple(ENCODER_SPECS)               # encoder modalities a model can have
_BLOCK_LIST_NAMES = ("blocks", "layers")


@dataclass
class Encoder:
    """One encoder tower of a multimodal model."""
    modality: str                                   # a key of ENCODER_SPECS
    tower: nn.Module
    block_cls: Optional[type] = None                # class of the tower's repeated blocks
    blocks: list[nn.Module] = field(default_factory=list)


# ── config helpers ─────────────────────────────────────────────────────

def _root_config(config):
    """Qwen2.5/3-Omni keep everything under thinker_config (the talker makes speech, which
    ExaAI does not train); other models are their own root."""
    return getattr(config, "thinker_config", None) or config


def text_config(config):
    """The text sub-config of a multimodal model, or the config itself for a text model."""
    root = _root_config(config)
    sub = getattr(root, "text_config", None)
    return sub if sub is not None else root


def config_modalities(config) -> list[str]:
    """Encoder modalities this config declares, e.g. ["vision"] or ["vision", "audio"]."""
    root = _root_config(config)
    return [m for m, (attr, _) in ENCODER_SPECS.items() if getattr(root, attr, None) is not None]


def is_multimodal_config(config) -> bool:
    return bool(config_modalities(config))


def resolve_kind(kind: str, model_config) -> str:
    """`auto` -> multimodal when the config declares an encoder, else causal_lm."""
    kind = normalize_kind(kind)
    if kind == "auto":
        return "multimodal" if is_multimodal_config(model_config) else "causal_lm"
    return kind


# Omni models: ExaAI trains the thinker (reads text, images, video, audio; writes text).
# The talker / token2wav (speech output) are not loaded.
_THINKER_CLASSES = {
    "qwen2_5_omni":   "Qwen2_5OmniThinkerForConditionalGeneration",
    "qwen3_omni_moe": "Qwen3OmniMoeThinkerForConditionalGeneration",
}


def model_class_and_config(kind: str, model_config):
    """(model class, config to build it with) for the resolved kind.

    * text: AutoModelForCausalLM, config unchanged
    * Omni (thinker_config): the thinker class with config.thinker_config
    * image(-video) models: AutoModelForImageTextToText
    * any other multimodal model (audio-only and the like): the class named in
      config.architectures, when transformers has it
    """
    if kind != "multimodal":
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM, model_config
    import transformers

    model_type = getattr(model_config, "model_type", "")
    if getattr(model_config, "thinker_config", None) is not None:
        name = _THINKER_CLASSES.get(model_type)
        if name is None or not hasattr(transformers, name):
            raise NotImplementedError(f"No thinker class known for {model_type!r}; register a loader "
                                      "with @register_model")
        return getattr(transformers, name), model_config.thinker_config
    if "vision" in config_modalities(model_config):
        return auto_model_class(kind, model_config), model_config
    for arch in getattr(model_config, "architectures", None) or []:
        if hasattr(transformers, arch):
            return getattr(transformers, arch), model_config
    raise NotImplementedError(f"No model class found for the {'+'.join(config_modalities(model_config))} "
                              f"model {model_type!r}; register a loader with @register_model")


def auto_model_class(kind: str, model_config=None):
    """Hugging Face Auto class for text (AutoModelForCausalLM) or image-text models."""
    if kind == "multimodal":
        try:
            from transformers import AutoModelForImageTextToText
            return AutoModelForImageTextToText
        except ImportError:                       # transformers < 4.45
            from transformers import AutoModelForVision2Seq
            return AutoModelForVision2Seq
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


# ── finding encoders in the module tree ────────────────────────────────

def _find_tower(model: nn.Module, names: tuple[str, ...]) -> Optional[nn.Module]:
    """The tower, found by name so DDP / FSDP / PEFT wrappers do not matter."""
    for name, mod in model.named_modules():
        if name.split(".")[-1] in names and any(True for _ in mod.parameters()):
            return mod
    return None


def _find_blocks(tower: nn.Module) -> tuple[Optional[type], list[nn.Module]]:
    """Largest same-class list of blocks inside the tower (its transformer layers)."""
    best: list[nn.Module] = []
    for name, mod in tower.named_modules():
        if isinstance(mod, nn.ModuleList) and name.split(".")[-1] in _BLOCK_LIST_NAMES:
            kids = list(mod.children())
            if len(kids) >= 1 and all(type(k) is type(kids[0]) for k in kids) and len(kids) > len(best):
                best = kids
    return (type(best[0]) if best else None), best


def find_encoders(model: nn.Module, config=None) -> list[Encoder]:
    """Every encoder of the model. With a config, only the modalities it declares are looked for
    (and a missing tower is reported); without one, all known modalities are tried."""
    wanted = config_modalities(config) if config is not None else list(MODALITIES)
    found: list[Encoder] = []
    for modality in wanted:
        tower = _find_tower(model, ENCODER_SPECS[modality][1])
        if tower is None:
            if config is not None:
                logger.warning(f"Config declares a {modality} encoder but no tower was found in the module tree")
            continue
        cls, blocks = _find_blocks(tower)
        found.append(Encoder(modality=modality, tower=tower, block_cls=cls, blocks=blocks))
    return found


def encoder_block_classes(encoders: Iterable[Encoder]) -> list[type]:
    """Distinct block classes across encoders, in order (one FSDP unit per instance of each)."""
    out: list[type] = []
    for e in encoders:
        if e.block_cls is not None and e.block_cls not in out:
            out.append(e.block_cls)
    return out


# ── model output hygiene ───────────────────────────────────────────────

_MM_TOKEN_KINDS = ((1, "image_token_id"), (2, "video_token_id"), (3, "audio_token_id"))


def add_mm_token_type_ids(model: nn.Module) -> bool:
    """transformers 5 image-text models (Qwen3-VL and similar) need ``mm_token_type_ids`` (0 text, 1 image, 2 video,
    3 audio) next to ``input_ids`` to place the multimodal RoPE positions. Their processor returns it, but caches
    tokenised by ExaAI (and by transformers 4) do not hold it. Fill it in from the model's own media token ids when a
    batch with media arrives without it. The forward is wrapped on the instance because PEFT calls
    ``model.forward`` directly (hooks would be skipped). Returns True when the model takes the argument."""
    import inspect

    import torch
    try:
        if "mm_token_type_ids" not in inspect.signature(type(model).forward).parameters:
            return False
    except (TypeError, ValueError):
        return False
    cfg = getattr(model, "config", None)
    kinds = [(k, getattr(cfg, a)) for k, a in _MM_TOKEN_KINDS if isinstance(getattr(cfg, a, None), int)]
    if not kinds or getattr(model, "_bk_mm_types", False):
        return bool(kinds)
    inner = model.forward

    def forward(*args, **kwargs):
        if kwargs.get("mm_token_type_ids") is None and (
                kwargs.get("image_grid_thw") is not None or kwargs.get("video_grid_thw") is not None):
            ids = kwargs.get("input_ids", args[0] if args else None)
            if isinstance(ids, torch.Tensor):
                types = torch.zeros_like(ids, dtype=torch.int32)
                for kind, tok in kinds:
                    types[ids == tok] = kind
                kwargs["mm_token_type_ids"] = types
        return inner(*args, **kwargs)

    model.forward = forward
    model._bk_mm_types = True
    return True


def _slow_conv3d_runtime() -> bool:
    """torch 2.9 stops using cuDNN for bf16/fp16 Conv3d when cuDNN is older than 9.15 and falls back to a generic
    kernel that is thousands of times slower (a Qwen3-VL patch embedding went from 5 ms to 33 s per step).
    BHASKERA_CONV3D_AS_LINEAR=1 or 0 forces the choice."""
    import os

    import torch
    forced = os.environ.get("BHASKERA_CONV3D_AS_LINEAR", "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    try:
        major, minor = (int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    except ValueError:
        return False
    if (major, minor) < (2, 9) or not torch.cuda.is_available():
        return False
    ver = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return ver is None or ver < 91500


def patch_conv3d_as_linear(model: nn.Module, force: Optional[bool] = None) -> int:
    """Run patch-embedding Conv3d layers (kernel == stride, no padding, one patch per input) as a matrix multiply
    on the same weights, only on runtimes where Conv3d is slow (see _slow_conv3d_runtime). The result is the same
    convolution, the parameters and checkpoint keys do not change, and inputs of any other shape still go
    through the normal Conv3d. Returns the number of layers patched."""
    import torch
    import torch.nn.functional as F
    if not (_slow_conv3d_runtime() if force is None else force):
        return 0
    n = 0
    for mod in model.modules():
        if type(mod) is not nn.Conv3d or getattr(mod, "_bk_conv_linear", False):
            continue
        no_padding = not isinstance(mod.padding, str) and not any(mod.padding)
        if (tuple(mod.kernel_size) != tuple(mod.stride) or not no_padding
                or tuple(mod.dilation) != (1, 1, 1) or mod.groups != 1):
            continue

        def forward(x, _m=mod):
            if x.dim() == 5 and tuple(x.shape[-3:]) == tuple(_m.kernel_size):
                w = _m.weight
                out = F.linear(x.reshape(x.shape[0], -1).to(w.dtype), w.reshape(w.shape[0], -1), _m.bias)
                return out.view(x.shape[0], w.shape[0], 1, 1, 1)
            return nn.Conv3d.forward(_m, x)

        mod.forward = forward
        mod._bk_conv_linear = True
        n += 1
    if n:
        logger.info("Conv3d: %d patch-embedding layer(s) run as a matmul (torch %s, cuDNN %s is slow for Conv3d)",
                    n, torch.__version__, torch.backends.cudnn.version())
    return n


def strip_undeclared_output_keys(model: nn.Module) -> nn.Module:
    """
    Make the model's forward return an output holding only the fields its class declares.

    Hugging Face's output-recording decorator adds collected tensors (e.g. `router_logits` when
    output_router_logits=True) to the returned ModelOutput as extra keys. For Qwen3-VL-MoE the
    output class has no such field, and FSDP2's post-forward hook flattens and rebuilds the output
    through the class constructor: `TypeError: ...__init__() got an unexpected keyword argument
    'router_logits'`. The router load-balancing loss is already inside the output as `aux_loss`,
    so dropping the raw logits loses nothing the trainer reads. A no-op for outputs without extras.
    """
    import dataclasses
    import functools

    if getattr(model, "_bhaskera_clean_output", False):
        return model
    orig = model.forward

    @functools.wraps(orig)
    def forward(*args, **kwargs):
        out = orig(*args, **kwargs)
        if dataclasses.is_dataclass(out):
            declared = {f.name for f in dataclasses.fields(out)}
            if set(out.keys()) - declared:
                out = type(out)(**{n: getattr(out, n, None) for n in declared})
        return out

    model.forward = forward
    model._bhaskera_clean_output = True
    return model


# ── freezing and counting ──────────────────────────────────────────────

def _selected(encoders: list[Encoder], modalities) -> list[Encoder]:
    if modalities is None or modalities == "all" or "all" in list(modalities):
        return encoders
    unknown = set(modalities) - set(MODALITIES)
    if unknown:
        raise ValueError(f"Unknown encoder modality {sorted(unknown)}; known: {list(MODALITIES)}")
    return [e for e in encoders if e.modality in set(modalities)]


def encoder_param_counts(model: nn.Module) -> dict[str, tuple[int, int]]:
    """{modality: (total, trainable)} parameter counts of every encoder."""
    out = {}
    for e in find_encoders(model):
        params = list(e.tower.parameters())
        out[e.modality] = (sum(p.numel() for p in params),
                           sum(p.numel() for p in params if p.requires_grad))
    return out


def freeze_encoders(model: nn.Module, modalities=None) -> dict[str, int]:
    """requires_grad=False on the given encoders' parameters (all by default).
    Returns {modality: number of tensors changed}."""
    changed: dict[str, int] = {}
    for e in _selected(find_encoders(model), modalities):
        n = 0
        for p in e.tower.parameters():
            if p.requires_grad:
                p.requires_grad_(False)
                n += 1
        changed[e.modality] = n
    return changed


def encoder_exclude_regex(modalities: Iterable[str]) -> Optional[str]:
    """Regex (fully matched against a module path) selecting every module inside the given
    encoders, for PEFT's `exclude_modules`."""
    names = [n for m in modalities for n in ENCODER_SPECS[m][1]]
    return rf"(.*\.)?({'|'.join(names)})\..*" if names else None


# ── settings that cannot work with non-text data: bhaskera.mm_settings (no torch needed) ──

