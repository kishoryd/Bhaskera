"""
bhaskera.data
=============
Ray Data–native dataset pipeline. Sub-modules:

    registry   — REGISTRY, @register, build_ray_dataset, build_val_ray_dataset
    tokenize   — TokenizerActor + tokenisation pipeline (pad-safe labels)
    datasets/  — built-in dataset builders (import triggers @register)
"""
from __future__ import annotations

__all__ = ["REGISTRY", "register", "build_ray_dataset", "build_val_ray_dataset"]

try:
    import ray.data  # noqa: F401
except ImportError:          # no Ray here (a login-node tool): light sub-modules such as bhaskera.data.formats still import
    pass
else:
    from .registry import REGISTRY, register, build_ray_dataset, build_val_ray_dataset  # noqa: F401
    # Importing the datasets package triggers each @register decorator so the
    # built-in keys ("ultrachat", "openassistant", "redpajama") appear in REGISTRY.
    from . import datasets  # noqa: F401
