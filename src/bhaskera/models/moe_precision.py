"""
bhaskera.models.moe_precision
=============================
Router precision.

restore_router_buffers: from_pretrained(dtype=bf16) casts every floating tensor, buffers included, unless the model
lists them in _keep_in_fp32_modules (remote-code models often don't). A router's persistent fp32 buffer, such as the
expert-score correction bias of sigmoid routers, is then rounded to bf16: near-tied top-k choices flip, and exported
checkpoints differ from the source. Each such buffer gets its checkpoint dtype back. Ranks built on the meta device
get an empty buffer of the same dtype, so every rank holds the same tensors before the FSDP broadcast.

fp32_routers (moe.router_dtype: float32): every nn.Linear router computes its logits in fp32 with autocast off. Its
own forward is replaced, so __call__, its hooks (router capture) and FSDP all still see the module.

Both after upstream Bhaskera (models/loader.py _restore_buffer_precision, moe.router_dtype).
"""
from __future__ import annotations

import json
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _weight_map(src: str):
    """{tensor name: file} of a local safetensors checkpoint, {} for one file, None when there is none."""
    idx = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            return json.load(f)["weight_map"]
    if os.path.exists(os.path.join(src, "model.safetensors")):
        return {}
    return None


def restore_router_buffers(model: nn.Module, src: str, routers: list) -> int:
    if not routers or not isinstance(src, str) or not os.path.isdir(src):
        return 0
    try:
        from safetensors import safe_open
        weight_map = _weight_map(src)
    except Exception as e:
        logger.debug(f"router buffer precision not restored: {e}")
        return 0
    if weight_map is None:
        return 0
    fixed, handles = 0, {}
    roots = tuple(routers)
    try:
        for mname, mod in model.named_modules():
            if not any(mname == r or mname.startswith(r + ".") for r in roots):
                continue
            skip = getattr(mod, "_non_persistent_buffers_set", set())
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf is None or bname in skip or not buf.is_floating_point():
                    continue
                key = f"{mname}.{bname}"
                fname = weight_map.get(key, "model.safetensors" if not weight_map else None)
                path = os.path.join(src, fname) if fname else None
                if not path or not os.path.exists(path):
                    continue
                try:
                    h = handles.get(path) or handles.setdefault(path, safe_open(path, "pt"))
                    if key not in h.keys():
                        continue
                    sl = h.get_slice(key)
                    dtype = {"F32": torch.float32, "F64": torch.float64, "BF16": torch.bfloat16,
                             "F16": torch.float16}.get(sl.get_dtype())
                    if dtype is None or dtype == buf.dtype or list(sl.get_shape()) != list(buf.shape):
                        continue
                    if buf.is_meta:
                        mod._buffers[bname] = torch.empty(buf.shape, dtype=dtype, device="meta")
                    else:
                        mod._buffers[bname] = h.get_tensor(key).to(buf.device)
                    fixed += 1
                except Exception:
                    continue
    finally:
        handles.clear()
    if fixed:
        logger.info(f"MoE: {fixed} router buffer(s) given back their checkpoint precision (bf16 loading had cast them)")
    return fixed


def _fp32_forward(self, x):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.linear(x.float(), self.weight.float(), None if self.bias is None else self.bias.float())


def _fp32_router_forward(self, x, *args, **kwargs):
    """transformers 5 router modules (a bare ``weight`` and their own top-k): run the original forward on fp32
    copies of the input and of the router's own floating-point parameters. The copies are made with ``.float()``,
    so the gradient still reaches the stored (bf16) parameters."""
    saved = {k: p for k, p in self._parameters.items() if p is not None and p.is_floating_point()}
    try:
        for k, p in saved.items():
            self._parameters[k] = p.float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            return type(self).forward(self, x.float(), *args, **kwargs)
    finally:
        self._parameters.update(saved)


def _is_v5_router(mod: nn.Module) -> bool:
    w = mod._parameters.get("weight")
    return (not isinstance(mod, nn.Linear) and isinstance(w, torch.Tensor) and w.dim() == 2
            and hasattr(mod, "top_k") and not any(True for _ in mod.children()))


def fp32_routers(model: nn.Module, routers: list) -> int:
    """moe.router_dtype: float32. Returns the routers changed."""
    if not routers:
        return 0
    n = 0
    roots = set(routers)
    for name, mod in model.named_modules():
        if name not in roots or getattr(mod, "_bk_fp32", False):
            continue
        if type(mod) is nn.Linear:
            mod.forward = _fp32_forward.__get__(mod, nn.Linear)
        elif _is_v5_router(mod):
            mod.forward = _fp32_router_forward.__get__(mod, type(mod))
        else:
            continue
        mod._bk_fp32 = True
        n += 1
    if n:
        logger.info(f"MoE: {n} router(s) compute their logits in fp32 (moe.router_dtype: float32)")
    return n
