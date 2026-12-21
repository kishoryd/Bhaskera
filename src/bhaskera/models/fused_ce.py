"""
bhaskera.models.fused_ce
========================
Linear + cross-entropy in one pass for models Liger does not patch (multimodal models, where Liger is off by default,
model types Liger does not know, or model.use_liger_kernel: false).

A causal LM's forward builds logits = lm_head(h), a [tokens, vocab] tensor that the loss then upcasts to fp32: at
4,096 tokens and a 152k vocabulary that is 2.5 GB, plus as much again for its gradient. Here the output embedding
(found with get_output_embeddings()) becomes a subclass whose forward, only while the training loop has armed it with
labels, returns the mean cross-entropy computed chunk by chunk. The gradient of each chunk is worked out in the same
pass, so nothing is recomputed in backward: the same matrix products as before, without the full logits. Validation
and generation see a plain nn.Linear.

Design after upstream Bhaskera's models/fused_ce.py; the loss here is an autograd Function instead of checkpointed
chunks, so it costs no extra step time.
"""
from __future__ import annotations

import contextlib
import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Config attributes that change logits between lm_head and the loss: returning the loss from lm_head would skip them.
_LOGIT_POSTPROCESS_ATTRS = ("final_logit_softcapping", "logit_scale", "logits_scaling", "output_multiplier_scale")
_CHUNK_ELEMENTS = 1 << 28        # fp32 logits of one chunk: 1 GiB at most


class _LinearCE(torch.autograd.Function):
    """Mean cross-entropy of h @ w.T (+ b) against y (-100 ignored); gradients computed during forward."""

    @staticmethod
    def forward(ctx, h, w, b, y):
        n, vocab = h.shape[0], w.shape[0]
        chunk = max(128, min(8192, _CHUNK_ELEMENTS // max(vocab, 1)))
        valid = y != -100
        count = valid.sum().clamp(min=1)
        total = torch.zeros((), dtype=torch.float32, device=h.device)
        grad_h = torch.empty_like(h)
        grad_w = torch.zeros(w.shape, dtype=torch.float32, device=w.device) if w.requires_grad else None
        grad_b = torch.zeros(vocab, dtype=torch.float32, device=w.device) if b is not None and b.requires_grad else None
        for s in range(0, n, chunk):
            hc, yc, vc = h[s:s + chunk], y[s:s + chunk], valid[s:s + chunk]
            logits = (hc @ w.t()).float()
            if b is not None:
                logits += b.float()
            lse = torch.logsumexp(logits, dim=-1)
            safe = yc.clamp(min=0)
            target = logits.gather(1, safe[:, None]).squeeze(1)
            total += ((lse - target) * vc).sum()
            # d(sum of CE)/d logits = softmax - onehot, on real targets only
            logits.sub_(lse[:, None]).exp_()
            logits.scatter_add_(1, safe[:, None], -torch.ones_like(target)[:, None])
            logits.mul_(vc[:, None])
            g = logits.to(h.dtype)
            grad_h[s:s + chunk] = g @ w
            if grad_w is not None:
                grad_w.add_((g.t() @ hc).float())
            if grad_b is not None:
                grad_b += logits.sum(0)
            del logits, g
        ctx.save_for_backward(grad_h, count)
        ctx.grad_w, ctx.grad_b = grad_w, grad_b
        ctx.w_dtype = w.dtype
        return total / count

    @staticmethod
    def backward(ctx, grad_out):
        grad_h, count = ctx.saved_tensors
        scale = grad_out / count
        gw = (ctx.grad_w * scale).to(ctx.w_dtype) if ctx.grad_w is not None else None
        gb = (ctx.grad_b * scale).to(ctx.w_dtype) if ctx.grad_b is not None else None
        return grad_h * scale.to(grad_h.dtype), gw, gb, None


def linear_ce(h: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    return _LinearCE.apply(h, w, b, y)


class _FusedCEHead(nn.Linear):
    """nn.Linear whose forward returns the mean cross-entropy while labels are armed."""

    _bhaskera_labels: Optional[torch.Tensor] = None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        labels = self._bhaskera_labels
        if labels is None:
            return super().forward(hidden)
        # the causal shift of transformers' ForCausalLMLoss: position t predicts t + 1
        h = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
        y = labels[..., 1:].reshape(-1).to(h.device)
        if h.is_cuda and torch.is_autocast_enabled():
            get = getattr(torch, "get_autocast_dtype", None)
            h = h.to(get("cuda") if get else torch.get_autocast_gpu_dtype())
        w = self.weight if self.weight.dtype == h.dtype else self.weight.to(h.dtype)
        return linear_ce(h, w, self.bias, y)


def _unwrap(model: nn.Module) -> nn.Module:
    return getattr(model, "module", model)          # DDP keeps the model under .module


def find_head(model: nn.Module) -> Optional[nn.Module]:
    getter = getattr(_unwrap(model), "get_output_embeddings", None)
    try:
        return getter() if callable(getter) else None
    except Exception:
        return None


def fused_ce_blocker(model: nn.Module, cfg) -> Optional[str]:
    """Why the fused head cannot be used on this model, or None."""
    if not getattr(cfg.model, "fused_linear_ce", True):
        return "model.fused_linear_ce is false"
    head = find_head(model)
    if type(head) is not nn.Linear:
        return f"the output embedding is {type(head).__name__ if head is not None else None}, not a plain nn.Linear"
    config = getattr(_unwrap(model), "config", None)
    for cfg_obj in (config, getattr(config, "text_config", None)):
        for attr in _LOGIT_POSTPROCESS_ATTRS:
            v = getattr(cfg_obj, attr, None)
            if v not in (None, 0, 1, 1.0, False):
                return f"config.{attr}={v} changes the logits"
    return None


def maybe_enable_fused_ce(model: nn.Module, cfg) -> bool:
    reason = fused_ce_blocker(model, cfg)
    if reason is not None:
        if getattr(cfg.model, "fused_linear_ce", True):
            logger.info(f"Fused linear + cross-entropy not used: {reason}")
        return False
    find_head(model).__class__ = _FusedCEHead
    logger.info("Fused linear + cross-entropy on the LM head (no [tokens, vocab] logits in training)")
    return True


def armed_heads(model: nn.Module) -> list:
    """The fused heads to arm. Empty when the head was wrapped by something that expects logits back (LoRA on the
    head): then the model computes its loss the usual way."""
    head = find_head(model)
    if head is None:
        return []
    if isinstance(head, _FusedCEHead):
        return [head]
    if type(head).__name__ == "ModulesToSaveWrapper":     # PEFT modules_to_save: copies of the head, one active
        return [m for m in head.modules() if isinstance(m, _FusedCEHead)]
    return []


@contextlib.contextmanager
def labels_for(heads: list, labels: torch.Tensor):
    """Arm the fused heads with labels for one forward."""
    for h in heads:
        h._bhaskera_labels = labels
    try:
        yield
    finally:
        for h in heads:
            h._bhaskera_labels = None
