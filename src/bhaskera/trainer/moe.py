"""
bhaskera.trainer.moe
====================
MoE auxiliary loss extraction, load balancing, and expert utilisation
metrics.

Design — fully architecture-agnostic:
  All routing decisions are driven by the ModelProfile populated by
  introspect.py (num_experts, num_shared_experts, experts_per_token).
  No model name or class name is ever checked here.

  The one non-trivial inference is router logit shape.  Different
  architectures emit different tensors in out.router_logits:

    Shape (T, E_total)  — full-vocabulary logits (Mixtral, Qwen2MoE, …)
                          T = tokens, E_total = num_experts (routed only,
                          shared experts have their own paths and are not
                          included in router logits)

    Shape (T, k)        — top-k selected scores only (e.g. Param2)
                          k = experts_per_token

    Shape (T, 1)        — scalar gate (rare; binary MoE)

  Additionally some models wrap each per-layer entry as a tuple
  (logits, indices) instead of a bare tensor.

  _normalize_router_logits() unwraps tuples.
  _infer_logit_kind()        classifies the shape using profile fields.
  _load_balancing_loss_from_logits() picks the right loss formula.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch

from bhaskera.introspect import ModelProfile

logger = logging.getLogger(__name__)


# Internal constants — readable labels for logit shape kinds

_KIND_FULL  = "full"   # (T, num_experts)  — softmax over all experts
_KIND_TOPK  = "topk"   # (T, k)            — scores for selected experts only
_KIND_GATE  = "gate"   # (T, 1)            — scalar gate weight


def _normalize_router_logits(router_logits) -> list[torch.Tensor]:
    """
    Return a flat list of Tensors from whatever router_logits contains.

    Handles:
      - tuple/list of Tensors           (standard HF: one tensor per layer)
      - tuple/list of (Tensor, Tensor)  (some models return (logits, indices))
      - a single bare Tensor            (single-layer or already-stacked)
    """
    if isinstance(router_logits, torch.Tensor):
        # Already a single tensor — wrap so callers can always iterate
        return [router_logits]

    out: list[torch.Tensor] = []
    for item in router_logits:
        if isinstance(item, torch.Tensor):
            out.append(item)
        elif isinstance(item, (tuple, list)) and len(item) > 0:
            # (logits_tensor, indices_tensor) — take logits (first element)
            if isinstance(item[0], torch.Tensor):
                out.append(item[0])
            # else: unrecognised structure, skip silently
    return out


def _infer_logit_kind(logits: torch.Tensor, profile: ModelProfile) -> str:
    """
    Classify a single per-layer router logit tensor by its last dimension.

    Uses only profile fields (num_experts, num_shared_experts,
    experts_per_token) — no model-name checks.

    Priority:
      1. If last dim == 1                         → _KIND_GATE
      2. If last dim == num_experts (routed only) → _KIND_FULL
      3. If last dim == num_experts + num_shared  → _KIND_FULL
         (some architectures include shared in the gate)
      4. If last dim == experts_per_token         → _KIND_TOPK
      5. Fallback heuristic: small last dim
         (≤ max(experts_per_token * 2, 8))        → _KIND_TOPK
      6. Otherwise                                → _KIND_FULL
         (assume full-vocab; loss func will handle it)
    """
    n = logits.shape[-1]

    if n == 1:
        return _KIND_GATE

    total_routed = profile.num_experts                              # e.g. 64
    total_with_shared = total_routed + profile.num_shared_experts   # e.g. 66
    k = profile.experts_per_token                                   # e.g. 6

    if total_routed > 0 and n == total_routed:
        return _KIND_FULL
    if total_with_shared > 0 and n == total_with_shared:
        return _KIND_FULL
    if k > 0 and n == k:
        return _KIND_TOPK

    # Heuristic for architectures whose profile.experts_per_token was not
    # reliably detected (defaults to 2 in introspect.py).  A small last dim
    # that is clearly not the full expert count → treat as top-k.
    topk_threshold = max(k * 2, 8)
    if total_routed > 0 and n < total_routed and n <= topk_threshold:
        return _KIND_TOPK

    return _KIND_FULL  # safe default for unknown architectures


# Aux loss extraction (public entry point)

def extract_aux_loss(out, profile: ModelProfile) -> Optional[torch.Tensor]:
    """
    Pull the auxiliary loss out of the model output.

    Tries well-known attribute names first (so models that compute the loss
    themselves are zero-overhead), then falls back to computing it from
    router logits.  Returns None for dense models.
    """
    if not profile.is_moe:
        return None

    for attr in ("aux_loss", "router_aux_loss", "moe_loss", "load_balancing_loss"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val

    router_logits = getattr(out, "router_logits", None)
    if router_logits is not None:
        return _load_balancing_loss_from_logits(router_logits, profile)

    return None


# Loss computation

def _balance_term_full(logits: torch.Tensor, profile: ModelProfile) -> torch.Tensor:
    """One layer whose router scores every expert: softmax, then token fractions from a hard top-k mask."""
    probs = torch.softmax(logits, dim=-1)           # (T, E)
    n_experts = logits.shape[-1]
    k = min(profile.experts_per_token or 1, n_experts)
    top_idx = probs.topk(k, dim=-1).indices         # (T, k)
    mask = torch.zeros_like(probs)
    mask.scatter_(1, top_idx, 1.0)                  # (T, E)
    fraction = mask.mean(dim=0)                     # (E,) no grad
    probability = probs.mean(dim=0)                 # (E,) grad
    return (fraction * probability).sum() * n_experts


def _balance_term_topk(logits: torch.Tensor) -> torch.Tensor:
    """One layer whose router only emits scores for the k experts already chosen.

    Every column is one chosen expert, so the dispatch fraction is the same (1/k) for all columns.
    The probability term still carries the gradient.
    """
    probs = torch.softmax(logits, dim=-1)           # (T, k)
    n_cols = logits.shape[-1]                       # == k
    fraction = torch.full((n_cols,), 1.0 / n_cols, dtype=probs.dtype, device=probs.device)
    probability = probs.mean(dim=0)                 # (k,) grad
    return (fraction * probability).sum() * n_cols


def _load_balancing_loss_from_logits(
    router_logits,
    profile: ModelProfile,
) -> Optional[torch.Tensor]:
    """
    Switch-Transformer-style load-balancing loss, averaged across layers.

    For each layer:
        loss_layer = N * sum_i( f_i * P_i )
    where
        f_i = fraction of tokens dispatched to expert i  (no grad)
        P_i = mean routing probability for expert i      (grad)
        N   = number of experts considered in this layer

    Works for all three logit shapes (_KIND_FULL / _KIND_TOPK / _KIND_GATE)
    without any model-name checks — shape classification is driven entirely
    by the ModelProfile.
    """
    normalized = _normalize_router_logits(router_logits)
    if not normalized:
        return None

    try:
        per_layer: list[torch.Tensor] = []
        for logits in normalized:
            kind = _infer_logit_kind(logits, profile)
            if kind == _KIND_GATE:
                continue  # one expert per token: nothing to balance across experts
            if kind == _KIND_FULL:
                per_layer.append(_balance_term_full(logits, profile))
            elif kind == _KIND_TOPK:
                per_layer.append(_balance_term_topk(logits))
        if not per_layer:
            return None
        return torch.stack(per_layer).mean()
    except Exception as e:
        logger.warning(f"Failed to compute load-balancing loss: {e}")
        return None


# Expert utilisation metrics (for W&B / MLflow logging)

def _layer_expert_load(logits: torch.Tensor, kind: str, profile: ModelProfile) -> torch.Tensor:
    """How many tokens each expert (or chosen column) received in one layer, shape (E,)."""
    probs = torch.softmax(logits.float(), dim=-1)       # (T, E or k)
    n_cols = logits.shape[-1]
    k = min(profile.experts_per_token or 1, n_cols)
    if kind == _KIND_FULL:
        top_idx = probs.topk(k, dim=-1).indices
        mask = torch.zeros_like(probs)
        mask.scatter_(1, top_idx, 1.0)
        return mask.sum(dim=0)
    # top-k scores: every token activates all k columns equally, so each column's count is T
    return torch.ones(n_cols, dtype=probs.dtype, device=probs.device) * probs.shape[0]


def _fill_load_summary(layer_loads: list, metrics: dict) -> None:
    """Add max, min, spread and max/min ratio of how evenly the experts were used, averaged over layers."""
    average_load = torch.stack(layer_loads).mean(dim=0)
    total = average_load.sum()
    if total <= 0:
        return
    share = average_load / total
    metrics["expert/load_max"] = share.max().item()
    metrics["expert/load_min"] = share.min().item()
    metrics["expert/load_std"] = share.std().item()
    smallest = share.min().item()
    if smallest > 0:
        metrics["expert/imbalance_ratio"] = share.max().item() / smallest


def compute_expert_utilization(out, profile: ModelProfile) -> dict:
    """
    Compute per-expert load metrics from router logits.

    Returns a dict of scalars ready to pass to a logger:
        expert/load_max, expert/load_min, expert/load_std,
        expert/imbalance_ratio  (max/min, omitted when min == 0)

    Architecture-agnostic: uses _normalize_router_logits and
    _infer_logit_kind so it works for any model in ModelProfile.
    """
    metrics: dict = {}
    router_logits = getattr(out, "router_logits", None)
    if router_logits is None:
        return metrics
    try:
        layer_loads = []
        for logits in _normalize_router_logits(router_logits):
            kind = _infer_logit_kind(logits, profile)
            if kind != _KIND_GATE:
                layer_loads.append(_layer_expert_load(logits, kind, profile))
        if layer_loads:
            _fill_load_summary(layer_loads, metrics)
    except Exception as e:
        logger.debug(f"Expert utilisation computation failed: {e}")  # keep whatever was filled in before the error
    return metrics


# Router z-loss and HF's built-in aux term

def router_z_loss(logits: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Router z-loss of ONE layer (ST-MoE): mean over tokens of logsumexp(router logits)^2.
    Keeps router logits small so the softmax stays well conditioned; `mask` (1 = real token)
    leaves padding out."""
    z = torch.logsumexp(logits.float(), dim=-1).pow(2)
    if mask is None:
        return z.mean()
    m = mask.reshape(-1).float()
    return (z * m).sum() / m.sum().clamp(min=1.0)


def router_z_loss_from_output(out, profile: ModelProfile) -> Optional[torch.Tensor]:
    """Mean over MoE layers of router_z_loss, from out.router_logits (full-logit layers only)."""
    rl = getattr(out, "router_logits", None)
    if rl is None or not profile.is_moe:
        return None
    layers = [t for t in _normalize_router_logits(rl)
              if t is not None and t.dim() >= 2 and _infer_logit_kind(t, profile) == _KIND_FULL]
    if not layers:
        return None
    return sum(router_z_loss(t.reshape(-1, t.shape[-1])) for t in layers) / len(layers)


def disable_builtin_aux_loss(model) -> int:
    """HF MoE CausalLMs add router_aux_loss_coef * aux_loss into out.loss whenever
    output_router_logits=True. ExaAI adds moe.aux_loss_weight * aux itself, so leaving
    HF's term in would count the aux loss twice and make the logged loss not pure
    cross-entropy. HF reads the coefficient from the module (copied from the config at
    build time), so it is zeroed on every module that has it. Returns how many."""
    n = 0
    for m in model.modules():
        if isinstance(getattr(m, "router_aux_loss_coef", None), (int, float)) and m.router_aux_loss_coef:
            m.router_aux_loss_coef = 0.0
            n += 1
    return n


# Router capture through forward hooks
#
# Asking the model for output_router_logits makes transformers build its own aux loss inside forward (it crashes
# for some models, e.g. OLMoE on ranks other than 0 with an attention mask) and only works for models that know the
# flag. A forward hook on each router sees the same logits for any model whose MoE block calls its router module,
# including the stacked-experts forward. The hooks record only while armed (the training forward), so the
# activation-checkpoint recompute in backward adds nothing.

_WRAPPER_PARTS = ("_fsdp_wrapped_module", "_checkpoint_wrapped_module", "_orig_mod", "base_model", "module")


def _plain_name(name: str) -> str:
    """A module name with wrapper segments (FSDP, checkpointing, PEFT, DDP) left out."""
    return ".".join(p for p in name.split(".") if p and p not in _WRAPPER_PARTS)


class RouterCapture:
    """Records each router's output during one forward. Install once; arm around the training forward."""

    def __init__(self, model, profile: ModelProfile):
        self.profile = profile
        self.armed = False
        self.records: list = []          # per router call: (logits or None, indices or None, weights or None)
        self.handles = []
        self.usable = True               # set False when a forward recorded nothing usable
        wanted = [_plain_name(n) for n in (profile.router_module_names or [])]
        if not profile.is_moe or not wanted:
            return
        for name, module in model.named_modules():
            plain = _plain_name(name)
            if plain and any(plain == w or plain.endswith("." + w) for w in wanted):
                self.handles.append(module.register_forward_hook(self._hook))

    @property
    def active(self) -> bool:
        return bool(self.handles) and self.usable

    def _hook(self, module, args, output):
        if not self.armed:
            return
        logits = indices = weights = None
        tensors = [output] if isinstance(output, torch.Tensor) else \
            [t for t in output if isinstance(t, torch.Tensor)] if isinstance(output, (tuple, list)) else []
        e = self.profile.num_experts
        for t in tensors:
            if t.dtype in (torch.int32, torch.int64):
                indices = t if indices is None else indices
            elif t.dim() >= 2 and t.is_floating_point():
                if e and t.shape[-1] == e and logits is None:
                    logits = t
                elif weights is None:
                    weights = t
        self.records.append((logits, indices, weights))

    def start(self) -> None:
        self.records = []
        self.armed = True

    def stop(self) -> None:
        self.armed = False

    def full_logits(self) -> list:
        return [r[0].reshape(-1, r[0].shape[-1]) for r in self.records if r[0] is not None]

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []


def _token_mask(mask: Optional[torch.Tensor], n_tokens: int, device) -> Optional[torch.Tensor]:
    """The attention mask as a flat float vector, when it matches the router's token count."""
    if mask is None:
        return None
    m = mask.reshape(-1).to(device=device, dtype=torch.float32)
    return m if m.numel() == n_tokens else None


def global_balance_loss(layers: list, num_experts: int, top_k: int,
                        mask: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """transformers' load_balancing_loss_func: token fractions and mean probabilities taken over every layer's
    tokens together, then E x sum(f * p). Padding (mask 0) is left out."""
    if not layers:
        return None
    logits = torch.cat([l.to(layers[0].device) for l in layers], dim=0)        # (L*T, E)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    k = max(1, min(top_k or 1, logits.shape[-1]))
    chosen = torch.zeros_like(probs).scatter_(1, probs.topk(k, dim=-1).indices, 1.0)   # (L*T, E), sums to k
    m = _token_mask(mask, layers[0].shape[0], probs.device)
    if m is None:
        f, p = chosen.mean(dim=0), probs.mean(dim=0)
    else:
        m = m.repeat(len(layers)).unsqueeze(1)
        denom = m.sum().clamp(min=1.0)
        f, p = (chosen * m).sum(dim=0) / denom, (probs * m).sum(dim=0) / denom
    return (f * p).sum() * num_experts


def indices_balance_loss(records: list, num_experts: int,
                         mask: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """Routers that hand back only the chosen experts and their weights: f from the indices, p from the weights
    scattered back to all experts. Averaged over layers. Needs the weights to carry the gradient."""
    terms = []
    for _, idx, w in records:
        if idx is None or w is None or not num_experts or idx.shape != w.shape:
            continue
        idx, w = idx.reshape(-1, idx.shape[-1]).long(), w.reshape(-1, w.shape[-1]).float()
        chosen = torch.zeros(idx.shape[0], num_experts, device=w.device).scatter_(1, idx, 1.0)
        spread = torch.zeros(idx.shape[0], num_experts, device=w.device, dtype=w.dtype).scatter(1, idx, w)
        spread = spread / spread.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        m = _token_mask(mask, idx.shape[0], w.device)
        if m is None:
            f, p = chosen.mean(dim=0), spread.mean(dim=0)
        else:
            denom = m.sum().clamp(min=1.0)
            f, p = (chosen * m[:, None]).sum(0) / denom, (spread * m[:, None]).sum(0) / denom
        terms.append((f * p).sum() * num_experts)
    return torch.stack(terms).mean() if terms else None


def captured_aux_loss(capture: RouterCapture, profile: ModelProfile,
                      mask: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """The balance loss from the captured routers: the transformers formula when the routers give full logits,
    otherwise the indices formula."""
    layers = capture.full_logits()
    if layers:
        return global_balance_loss(layers, profile.num_experts or layers[0].shape[-1], profile.experts_per_token, mask)
    return indices_balance_loss(capture.records, profile.num_experts, mask)


def captured_z_loss(capture: RouterCapture, mask: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    layers = capture.full_logits()
    if not layers:
        return None
    return sum(router_z_loss(t, _token_mask(mask, t.shape[0], t.device)) for t in layers) / len(layers)
