"""
bhaskera.trainer.optim
======================
Optimizer and LR-scheduler factories.

Changes vs v1:
  * AdamW(fused=True) on CUDA — ~10-20 % faster; works with FSDP2 DTensors
    in torch >= 2.4.
  * Parameter grouping: weight_decay applied only to 2-D+ tensors
    (i.e. not to bias / LayerNorm / embeddings), following the standard
    GPT training recipe.
"""
from __future__ import annotations

import logging

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    SequentialLR,
)

logger = logging.getLogger(__name__)


def _param_groups(model: torch.nn.Module, weight_decay: float) -> list:
    """2-D+ tensors decay, 1-D ones (bias, norm gains) do not. No empty group: with LoRA every trainable tensor is
    2-D, and resuming restores groups through their parameters, which gave an empty group back without betas/eps
    (KeyError: 'betas' at the first optimizer step)."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    return [g for g in ({"params": decay, "weight_decay": weight_decay},
                        {"params": no_decay, "weight_decay": 0.0}) if g["params"]]


_get_default_param_groups = _param_groups      # the name upstream's plugins import


def load_optimizer_plugins(modules) -> None:
    """Import the modules listed in plugins.optimizers; each registers its optimizers by name."""
    import importlib
    for name in modules or []:
        try:
            importlib.import_module(name)
        except Exception as e:
            raise ImportError(f"plugins.optimizers: could not import {name!r}: {e}") from e


def build_optimizer(model: torch.nn.Module, train_cfg, plugins=None) -> torch.optim.Optimizer:
    """
    training.optimizer.backend:
      default  fused AdamW, betas (0.9, 0.95); training.optimizer.kwargs (betas, eps, weight_decay, lr) override.
      torch    any torch.optim class by class_name, with kwargs.
      plugin   an optimizer registered by name: muon, ademamix, adan, lion, galore built in, or one from a module
               listed in plugins.optimizers.
    """
    opt_cfg = getattr(train_cfg, "optimizer", None)
    backend = str(getattr(opt_cfg, "backend", "default") or "default").lower()
    kw = dict(getattr(opt_cfg, "kwargs", None) or {})

    if backend == "default":
        groups = _param_groups(model, float(kw.pop("weight_decay", train_cfg.weight_decay)))
        if "betas" in kw:
            kw["betas"] = tuple(float(b) for b in kw["betas"])
        kw.setdefault("lr", train_cfg.lr)
        kw.setdefault("betas", (0.9, 0.95))
        kw.setdefault("fused", torch.cuda.is_available())
        n = [sum(p.numel() for p in g["params"]) for g in groups]
        logger.info(f"AdamW: {n[0] if n else 0:,} decayed params, {n[1] if len(n) > 1 else 0:,} no-decay params, "
                    f"fused={kw['fused']}" + (f", {kw}" if set(kw) - {"lr", "betas", "fused"} else ""))
        return AdamW(groups, **kw)

    if backend == "torch":
        name = getattr(opt_cfg, "class_name", None)
        cls = getattr(torch.optim, name, None) if name else None
        if not (isinstance(cls, type) and issubclass(cls, torch.optim.Optimizer)):
            known = sorted(n for n in dir(torch.optim) if isinstance(getattr(torch.optim, n), type)
                           and issubclass(getattr(torch.optim, n), torch.optim.Optimizer) and n != "Optimizer")
            raise ValueError(f"training.optimizer.class_name={name!r} is not a torch.optim optimizer. "
                             f"Known: {', '.join(known)}")
        groups = _param_groups(model, float(kw.pop("weight_decay", train_cfg.weight_decay)))
        if "betas" in kw:
            kw["betas"] = tuple(float(b) for b in kw["betas"])
        kw.setdefault("lr", train_cfg.lr)
        logger.info(f"Optimizer: torch.optim.{name} {kw}")
        return cls(groups, **kw)

    if backend == "plugin":
        from .optimizer_registry import OPTIMIZER_REGISTRY
        load_optimizer_plugins(plugins)
        name = getattr(opt_cfg, "name", None)
        if name and name not in OPTIMIZER_REGISTRY:
            import importlib
            try:                                       # the built-in ones need no plugins entry
                importlib.import_module(f"bhaskera.plugins.optimizers.{name}")
            except ImportError:
                pass
        if not name or name not in OPTIMIZER_REGISTRY:
            raise ValueError(f"training.optimizer.name={name!r} is not a registered optimizer. Known: "
                             f"{', '.join(sorted(OPTIMIZER_REGISTRY)) or 'none'} (built in: muon, ademamix, adan, "
                             "lion, galore; list your own module under plugins.optimizers)")
        build = OPTIMIZER_REGISTRY[name]
        result = build(model, train_cfg)
        logger.info(f"Optimizer: {name} (plugin, {build.__module__})")
        return result[1] if isinstance(result, tuple) and len(result) == 2 else result

    raise ValueError(f"training.optimizer.backend={backend!r}: use default, torch or plugin")


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg) -> LRScheduler:
    """Linear warmup → cosine decay."""
    warmup = LinearLR(
        optimizer,
        start_factor=1e-3,
        end_factor=1.0,
        total_iters=max(1, train_cfg.warmup_steps),
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(1, train_cfg.max_steps - train_cfg.warmup_steps),
    )
    return SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[train_cfg.warmup_steps],
    )
