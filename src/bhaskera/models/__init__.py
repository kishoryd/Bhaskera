"""
bhaskera.models
===============
Model loading + introspection + optional LoRA.

Public API:
    build_model(cfg, device) -> (model, profile)
    register_model(name)     -> decorator for custom non-HF models
"""
from __future__ import annotations

from .compat import grouped_mm_bf16_only, hub_kernels_off_by_default

hub_kernels_off_by_default()
grouped_mm_bf16_only()          # every model built in this process, also on the meta device and by expert parallel

__all__ = ["build_model", "register_model"]


def __getattr__(name):
    # The loader needs torch. Load it on first use, so the dashboard and chat server can import
    # bhaskera.models.compat on a machine without torch.
    if name in __all__:
        from . import loader
        return getattr(loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
