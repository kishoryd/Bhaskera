"""
bhaskera.distributed.moe_routing
================================
Keep MoE routing identical between a checkpointed layer's forward and its
recomputation.

Why: with decoder-layer activation checkpointing, the backward pass reruns
each MoE layer. HF's routed MoE blocks run only the experts that received
tokens, so the number and shapes of saved tensors depend on the top-k
routing. The recomputed router logits are not bitwise identical to the
original (bf16 GEMMs are not guaranteed reproducible across calls), and when
two experts are nearly tied the top-k choice flips; torch then aborts with
CheckpointError ("different number of tensors" / "different metadata"). This
killed Qwen3-30B-A3B on step 1 on 2 nodes.

Routing is a discrete, non-differentiable decision, so the recompute can
safely reuse the forward's choice: during the original forward each block
records its top-k expert indices; during recompute it pops them instead of
recomputing top-k. Routing *weights* are still recomputed from the current
logits (they are differentiable). Phases come from torch's checkpoint
context_fn hook, which runs the forward and the recompute under separate
context managers.
"""
from __future__ import annotations

import collections
import contextlib
import logging
import threading
import types

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

_EXPERT_ATTRS = ("experts", "local_experts", "routed_experts")
_state = threading.local()


@contextlib.contextmanager
def _phase(name: str, store: dict | None = None):
    prev, prev_store = getattr(_state, "phase", None), getattr(_state, "store", None)
    _state.phase, _state.store = name, store
    try:
        yield
    finally:
        _state.phase, _state.store = prev, prev_store


def recompute_contexts():
    """context_fn for torch checkpoint: (forward ctx, recompute ctx).

    torch calls this once per checkpointed call, so each call gets its own routing store
    shared by its forward and its recompute. That keeps routing correct when several calls
    are in flight before any backward (pipeline schedules run many micro-batch forwards
    first, and GPipe runs the backwards in reverse order): a store per block would let a
    later forward overwrite an earlier one's routing."""
    store: dict = {}
    return _phase("forward", store), _phase("recompute", store)


def select_experts(block: nn.Module, probs: torch.Tensor, top_k: int) -> torch.Tensor:
    """top-k expert indices for this block, reused verbatim on recompute."""
    phase = getattr(_state, "phase", None)
    store = getattr(_state, "store", None)
    cache = store.setdefault(id(block), collections.deque()) if store is not None else collections.deque()
    if phase == "recompute" and cache:
        return cache.popleft()
    # Detached: only the indices are needed (weights come from a gather that
    # carries the gradient). topk on the live tensor would save a tensor for
    # backward in the forward but not in the cached recompute -- the saved-
    # tensor counts would then differ, the very error this module prevents.
    _, selected = torch.topk(probs.detach(), top_k, dim=-1)
    if phase == "forward" and torch.is_grad_enabled():
        cache.append(selected)
    return selected


def native_experts(module) -> bool:
    """transformers 5 experts: one module holding every expert as stacked 3-D weights (gate_up_proj [E, 2I, H],
    down_proj [E, H, I]) and called as experts(x, top_k_index, top_k_weights). Bias-free, concatenated, untransposed
    layouts only (the layout of Qwen3-MoE, Mixtral, OLMoE, Qwen3-VL-MoE)."""
    if module is None or isinstance(module, nn.ModuleList):
        return False
    gu, d = getattr(module, "gate_up_proj", None), getattr(module, "down_proj", None)
    return (isinstance(gu, torch.Tensor) and isinstance(d, torch.Tensor) and gu.dim() == 3 and d.dim() == 3
            and gu.shape[0] == d.shape[0] >= 2
            and not getattr(module, "has_bias", False) and not getattr(module, "is_transposed", False)
            and getattr(module, "is_concatenated", True) and hasattr(module, "num_experts"))


def _v5_router(gate) -> bool:
    """transformers 5 router: a bare 2-D weight, its own top_k, returns (logits, scores, indices)."""
    w = getattr(gate, "_parameters", {}).get("weight") if gate is not None else None
    return (not isinstance(gate, nn.Linear) and isinstance(w, torch.Tensor) and w.dim() == 2
            and hasattr(gate, "top_k") and gate._parameters.get("bias") is None)


def routed_moe_blocks(model: nn.Module) -> tuple[list, list]:
    """(supported, unsupported) MoE blocks as (name, module, experts_attr)."""
    ok, other = [], []
    for name, module in model.named_modules():
        attr = next(
            (a for a in _EXPERT_ATTRS
             if (isinstance(module._modules.get(a), nn.ModuleList) and len(module._modules[a]))
             or native_experts(module._modules.get(a))),
            None,
        )
        if attr is None:
            continue
        gate = getattr(module, "gate", None)
        no_shared = not any(hasattr(module, s) for s in ("shared_expert", "shared_experts"))
        if native_experts(module._modules[attr]):
            supported = _v5_router(gate) and no_shared
        else:
            supported = isinstance(gate, nn.Linear) and hasattr(module, "top_k") and no_shared
        (ok if supported else other).append((name, module, attr))
    return ok, other


def _stable_forward_native(self, hidden_states: torch.Tensor):
    """transformers 5 SparseMoeBlock.forward (Qwen3-MoE, Mixtral, OLMoE, Qwen3-VL-MoE), top-k via select_experts.

    The router module is still called, so its output hooks (transformers' router_logits recorder, RouterCapture)
    see the logits; its own top-k is not used. The weights are the routing probabilities of the chosen experts,
    renormalised as the router does, in the dtype the router returns them in."""
    batch_size, seq_len, hidden_dim = hidden_states.shape
    jitter = float(getattr(self, "jitter_noise", 0.0) or 0.0)
    if self.training and jitter > 0:
        hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
            1.0 - jitter, 1.0 + jitter
        )
    x = hidden_states.view(-1, hidden_dim)
    gate = self.gate
    router_logits, scores, _ = gate(x)
    probs = F.softmax(router_logits, dim=-1, dtype=torch.float)
    selected = select_experts(self, probs, gate.top_k)
    weights = probs.gather(1, selected)
    if getattr(gate, "norm_topk_prob", getattr(self, "norm_topk_prob", True)):
        weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights.to(scores.dtype)
    if hasattr(self, "_bk_ep"):          # experts shared out over a group of GPUs (expert_parallel.py)
        from bhaskera.distributed.expert_parallel import expert_forward_ep
        out = expert_forward_ep(self, x, selected, weights)
    else:
        out = self._modules[self._bhaskera_experts_attr](x, selected, weights)
    return out.reshape(batch_size, seq_len, hidden_dim)


def _stable_forward(self, hidden_states: torch.Tensor):
    """HF Qwen3Moe/Mixtral SparseMoeBlock.forward, top-k via select_experts."""
    batch_size, seq_len, hidden_dim = hidden_states.shape
    jitter = float(getattr(self, "jitter_noise", 0.0) or 0.0)
    if self.training and jitter > 0:
        hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
            1.0 - jitter, 1.0 + jitter
        )
    x = hidden_states.view(-1, hidden_dim)
    router_logits = self.gate(x)
    probs = F.softmax(router_logits, dim=1, dtype=torch.float)
    selected = select_experts(self, probs, self.top_k)
    weights = probs.gather(1, selected)
    if getattr(self, "norm_topk_prob", True):
        weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights.to(x.dtype)

    if hasattr(self, "_bk_ep"):          # experts shared out over a group of GPUs (expert_parallel.py)
        from bhaskera.distributed.expert_parallel import expert_forward_ep
        out = expert_forward_ep(self, x, selected, weights)
        return out.reshape(batch_size, seq_len, hidden_dim), router_logits

    if hasattr(self, "_bk_gate"):        # experts re-stored by moe_experts.stack_frozen_experts
        from bhaskera.distributed.moe_experts import expert_forward
        out = expert_forward(self, x, selected, weights)
        return out.reshape(batch_size, seq_len, hidden_dim), router_logits

    experts = self._modules[self._bhaskera_experts_attr]
    out = torch.zeros((batch_size * seq_len, hidden_dim), dtype=x.dtype, device=x.device)
    expert_mask = F.one_hot(selected, num_classes=len(experts)).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
        current = x[None, top_x].reshape(-1, hidden_dim)
        h = experts[expert_idx](current) * weights[top_x, idx, None]
        out.index_add_(0, top_x, h.to(x.dtype))
    return out.reshape(batch_size, seq_len, hidden_dim), router_logits


def make_routing_recompute_stable(model: nn.Module) -> int:
    """Patch supported MoE blocks in place; returns how many were patched."""
    ok, other = routed_moe_blocks(model)
    for _, block, attr in ok:
        block._bhaskera_experts_attr = attr
        fwd = _stable_forward_native if native_experts(block._modules.get(attr)) else _stable_forward
        block.forward = types.MethodType(fwd, block)
    if other:
        logger.warning(
            f"{len(other)} MoE block(s) (e.g. {other[0][0]!r}) have a routing layout "
            "this module does not reproduce (no router it knows, no `top_k`, or shared "
            "experts); their recompute may hit CheckpointError if top-k flips."
        )
    return len(ok)


def _eval_only_train(self, mode: bool = True):
    return nn.Module.train(self, False)


def keep_frozen_routers_in_eval(model: nn.Module) -> int:
    """Keep each MoE block's router in eval mode when none of its weights train (LoRA, QLoRA).

    Some custom-code routers are inference code and refuse training mode (Sarvam-105B's gate has
    `assert not self.training`). A frozen router computes the same routing in either mode; only
    aux-loss branches look at the flag, and those need a trainable router anyway. Returns how many."""
    from bhaskera.introspect import _looks_like_router
    n = 0
    for _, block, _ in sum(routed_moe_blocks(model), []):
        for leaf, child in block.named_children():
            if not _looks_like_router(leaf.lower()) or getattr(child, "_bk_eval_only", False):
                continue
            params = list(child.parameters())
            if not params or any(p.requires_grad for p in params):
                continue
            child.train = types.MethodType(_eval_only_train, child)
            child._bk_eval_only = True
            child.train(False)
            n += 1
    if n:
        logger.info(f"MoE: {n} frozen router(s) kept in eval mode")
    return n
