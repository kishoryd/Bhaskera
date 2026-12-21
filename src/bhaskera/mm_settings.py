"""
Settings checks for model kinds and multimodal data that only read the config.

Kept apart from ``bhaskera.models`` so the page can check a recipe without importing torch and
transformers (about 12 s on a shared file system). ``bhaskera.models.multimodal`` re-exports these.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("bhaskera.models.multimodal")

DATA_MODALITIES = ("text", "image", "video", "audio")   # what a data row can carry

_KIND_ALIASES = {"image_text": "multimodal", "vit": "image_classifier", "image_classification": "image_classifier"}


def normalize_kind(kind: str) -> str:
    kind = _KIND_ALIASES.get((kind or "auto").lower(), (kind or "auto").lower())
    if kind not in ("auto", "causal_lm", "multimodal", "image_classifier"):
        raise ValueError(f"model.kind must be auto, causal_lm, multimodal or image_classifier, got {kind!r}")
    return kind


# ── settings that cannot work with non-text data ───────────────────────

def check_multimodal_settings(cfg) -> None:
    """
    Fail early, with a plain message, on settings that cannot work with image, video or
    audio data. Called by the launcher on the driver and by every worker.
    """
    modalities = [str(m).lower() for m in (getattr(cfg.data, "modalities", None) or ["text"])]
    unknown = [m for m in modalities if m not in DATA_MODALITIES]
    if unknown:
        raise ValueError(f"data.modalities has unknown entries {unknown}; allowed: {list(DATA_MODALITIES)}")
    kind = normalize_kind(getattr(cfg.model, "kind", "auto"))
    if kind == "image_classifier":                 # checked by trainer/vision_loop.check_settings instead
        return
    non_text = [m for m in modalities if m != "text"]
    if not non_text and kind != "multimodal":
        return
    strategy = str(cfg.training.distributed.strategy).lower()
    problems = []
    if non_text and kind == "causal_lm":
        problems.append(f"data.modalities has {non_text} but model.kind is causal_lm")
    if strategy == "pipeline":
        problems.append("training.distributed.strategy: pipeline does not support multimodal models yet (use fsdp or ddp)")
    if getattr(cfg.data, "runtime_packing", False):
        problems.append("data.runtime_packing is text-only; set it to false for multimodal data")
    if str(getattr(cfg.model, "quantization", "none")).lower() != "none":
        problems.append("model.quantization (QLoRA) is not supported for multimodal models yet")
    if non_text and not getattr(cfg.data, "tokenized_path", None) and not getattr(cfg.data, "cache_dir", None):
        # live tokenisation works but re-decodes every image / audio file on every run
        logger.warning("multimodal data without data.tokenized_path decodes every media file at start-up; "
                       "run bhaskera-tokenize first")
    if problems:
        raise ValueError("Multimodal settings problem(s):\n  - " + "\n  - ".join(problems))
