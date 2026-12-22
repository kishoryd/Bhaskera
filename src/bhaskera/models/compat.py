"""Compatibility shims for models whose custom code (trust_remote_code) targets another transformers version.

Only names that newer transformers releases removed are re-created, and only when they are missing, so
nothing changes for models that do not need them.
"""
from __future__ import annotations

import os
from typing import Optional, TypedDict


def hub_kernels_off_by_default() -> None:
    """transformers 5 swaps layers (RMSNorm, rotary, activations) for kernels downloaded from the Hugging Face Hub
    whenever the `kernels` package is installed. Compute nodes are usually offline, so loading fails, and the swapped
    layers change the numbers a run produces. Keep the model's own layers unless USE_HUB_KERNELS is set."""
    os.environ.setdefault("USE_HUB_KERNELS", "NO")



def grouped_mm_bf16_only(moe_module=None, torch_version: Optional[str] = None) -> bool:
    """transformers 5 runs stacked MoE experts with torch._grouped_mm on Hopper. Before torch 2.9 that kernel takes
    only bf16, so a float32 or float16 MoE run on an H100 stopped with "Expected mat_a to be BFloat16". Send other
    dtypes to transformers' own fallback (the same maths, batched) on those torch versions. Returns True if patched."""
    try:
        import torch
    except ImportError:                                        # a login node or CI without torch: nothing to patch
        return False
    from packaging.version import Version
    ver = Version((torch_version or torch.__version__).split("+")[0])
    if ver >= Version("2.9"):
        return False
    if moe_module is None:
        try:
            from transformers.integrations import moe as moe_module
        except ImportError:
            return False
    orig = getattr(moe_module, "_can_use_grouped_mm", None)
    if orig is None or getattr(orig, "_bhaskera_bf16_only", False):
        return False

    def _can_use_grouped_mm(input, weight, offs):
        return weight.dtype == torch.bfloat16 and orig(input, weight, offs)

    _can_use_grouped_mm._bhaskera_bf16_only = True
    moe_module._can_use_grouped_mm = _can_use_grouped_mm
    return True

def patch_transformers_for_remote_code() -> None:
    import transformers.utils as tu

    if not hasattr(tu, "LossKwargs"):
        # Removed in transformers 4.56; BharatGen Param-1-7B (written for 4.51) imports it.
        class LossKwargs(TypedDict, total=False):
            num_items_in_batch: Optional[int]

        tu.LossKwargs = LossKwargs
