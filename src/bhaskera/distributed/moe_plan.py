"""
bhaskera.distributed.moe_plan
=============================
Stacked experts for MoE blocks whose routing moe_routing does not know: custom-code models such as BharatGen
Param2, where the gate is its own module returning (top-k ids, top-k weights, logits) and shared experts are added
to the routed output.

The idea comes from upstream Bhaskera's moe_fused.py. Rather than reading the block's code, a plan is found by
trying it: a copy of one block of each class gets fixed random weights, and each candidate (how the router's output
is turned into top-k ids and weights, and how shared experts are added) is run against the copy's own forward. The
first candidate within 3e-2 relative difference wins. The block's output structure (hidden states plus any router
tensors) is recorded the same way, so the decoder layer still gets what it expects.

The experts are then stored with moe_experts.stack_frozen_experts, the same storage the Qwen/Mixtral path uses, so
FSDP2's sharded load and the per-expert wrapping work unchanged. Every rank probes a random copy with the same seed,
so ranks built on the meta device reach the same plan as rank 0. Where real weights are present, the plan is also
checked against the real block before anything changes.
"""
from __future__ import annotations

import copy
import logging
import types
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from bhaskera.introspect import _looks_like_router

logger = logging.getLogger(__name__)

_PROBE_TOKENS = 64
_REL_TOL = 3e-2


@dataclass
class Plan:
    experts_attr: str
    router_attr: str
    num_experts: int
    top_k: int
    router_kind: str = "logits"            # "logits" | "tuple"
    score_fn: str = "softmax"              # logits only
    renorm: bool = False
    scale: float = 1.0
    tuple_idx_pos: int = -1                # tuple only
    tuple_w_pos: int = -1
    shared_attrs: list = field(default_factory=list)
    shared_gate_attr: Optional[str] = None
    shared_mode: str = "none"              # "none" | "add" | "sigmoid_gate"
    template: Any = None                   # None: the block returns a bare tensor
    template_leaves: dict = field(default_factory=dict)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def _flatten(obj, path=()):
    if isinstance(obj, (tuple, list)):
        for i, o in enumerate(obj):
            yield from _flatten(o, path + (i,))
    else:
        yield path, obj


def _make_template(obj, path=()):
    if isinstance(obj, (tuple, list)):
        return ("__seq__", type(obj), [_make_template(o, path + (i,)) for i, o in enumerate(obj)])
    return path


def _rebuild(template, leaves: dict):
    if isinstance(template, tuple) and template and template[0] == "__seq__":
        _, kind, items = template
        built = [_rebuild(t, leaves) for t in items]
        return tuple(built) if kind is tuple else list(built)
    return leaves[template]


def _route(block: nn.Module, plan: Plan, x2d: torch.Tensor):
    """(top-k ids [T, k], top-k weights [T, k], router outputs as a tuple)."""
    router = getattr(block, plan.router_attr)
    if plan.router_kind == "tuple":
        # The router picks its own experts (grouped top-k, score bias, ...). It is deterministic, so the
        # activation-checkpoint recompute picks the same ones.
        outs = router(x2d)
        w = outs[plan.tuple_w_pos]
        if plan.scale != 1.0:
            w = w * plan.scale
        return outs[plan.tuple_idx_pos], w, tuple(outs)
    from .moe_routing import select_experts
    logits = router(x2d)
    scores = (torch.softmax(logits, dim=-1, dtype=torch.float) if plan.score_fn == "softmax"
              else torch.sigmoid(logits.float()))
    idx = select_experts(block, scores, plan.top_k)       # pinned between forward and recompute
    w = scores.gather(1, idx)
    if plan.renorm:
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    if plan.scale != 1.0:
        w = w * plan.scale
    return idx, w, (logits,)


def _shared_out(block: nn.Module, plan: Plan, x2d: torch.Tensor):
    if plan.shared_mode == "none":
        return None
    s = None
    for a in plan.shared_attrs:
        o = getattr(block, a)(x2d)
        s = o if s is None else s + o
    if plan.shared_mode == "sigmoid_gate":
        s = torch.sigmoid(getattr(block, plan.shared_gate_attr)(x2d)) * s
    return s


def _emit(plan: Plan, y2d: torch.Tensor, router_outs: tuple, in_shape):
    if plan.template is None:
        return y2d.view(in_shape)
    lead = tuple(in_shape[:-1])
    leaves = {}
    for path, spec in plan.template_leaves.items():
        if spec[0] == "hidden":
            leaves[path] = y2d.view(in_shape) if spec[1] == "nd" else y2d
        elif spec[0] == "router":
            t = router_outs[spec[1]]
            leaves[path] = t.view(*lead, -1) if spec[2] == "nd" else t.reshape(-1, t.shape[-1])
        else:
            leaves[path] = spec[1]
    return _rebuild(plan.template, leaves)


def planned_forward(self, hidden_states, *args, **kwargs):
    """Forward of a block whose experts were stacked under a Plan."""
    from .moe_experts import expert_forward
    plan: Plan = self._bk_plan
    shape = hidden_states.shape
    x2d = hidden_states.reshape(-1, shape[-1])
    idx, w, routs = _route(self, plan, x2d)
    y = expert_forward(self, x2d, idx, w)
    s = _shared_out(self, plan, x2d)
    if s is not None:
        y = y + s.to(y.dtype)
    return _emit(plan, y, routs, shape)


def _loop_experts(x2d, idx, w, experts) -> torch.Tensor:
    """Plain per-expert reference combine, used only while probing."""
    y = torch.zeros_like(x2d, dtype=torch.float32)
    for e in range(len(experts)):
        tok, slot = torch.where(idx == e)
        if tok.numel():
            y.index_add_(0, tok, experts[e](x2d[tok]).float() * w[tok, slot, None].float())
    return y.to(x2d.dtype)


def _random_twin(block: nn.Module, dev: torch.device) -> nn.Module:
    """A copy of the block on `dev` with fixed random weights (works for meta-built blocks too)."""
    twin = copy.deepcopy(block).to_empty(device=dev)
    g = torch.Generator(device="cpu").manual_seed(1234)
    with torch.no_grad():
        for t in list(twin.parameters()) + [b for b in twin.buffers() if b.is_floating_point()]:
            t.copy_(torch.randn(t.shape, generator=g) * 0.05)
    return twin.eval()


def _attach_template(plan: Plan, ref, hidden_path, router_outs, in_shape) -> bool:
    leaves: dict = {}
    for path, leaf in _flatten(ref):
        if path == hidden_path:
            leaves[path] = ("hidden", "flat" if leaf.dim() == 2 else "nd")
            continue
        if not isinstance(leaf, torch.Tensor):
            leaves[path] = ("const", leaf)
            continue
        match = next((j for j, r in enumerate(router_outs)
                      if isinstance(r, torch.Tensor) and r.numel() == leaf.numel() and r.dtype == leaf.dtype
                      and torch.equal(r.reshape(-1), leaf.reshape(-1))), None)
        if match is None:
            return False
        leaves[path] = ("router", match, "nd" if leaf.dim() == len(in_shape) else "flat")
    plan.template = _make_template(ref) if isinstance(ref, (tuple, list)) else None
    plan.template_leaves = leaves
    return True


@torch.no_grad()
def build_plan(block: nn.Module, experts_attr: str, dev: torch.device) -> tuple[Optional[Plan], str]:
    """Find how the block routes and combines, by trying candidates on a random copy of it."""
    from .moe_experts import _layout
    experts = block._modules.get(experts_attr)
    if not isinstance(experts, nn.ModuleList) or not len(experts):
        return None, "experts are not a ModuleList"
    if _layout(experts[0]) is None or any(type(e) is not type(experts[0]) for e in experts):
        return None, "expert MLP layout not recognised"
    named = [(n, m) for n, m in block.named_children() if n != experts_attr and any(True for _ in m.parameters())]
    router_attr = next((n for n, _ in named if _looks_like_router(n.lower())), None)
    if router_attr is None:
        return None, "no router next to the experts"
    w = getattr(getattr(block, router_attr), "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2:
        return None, "router has no 2-D weight"
    hidden, E = w.shape[1], len(experts)
    others = [n for n, _ in named if n != router_attr]
    shared_gate = next((n for n in others if isinstance(getattr(block, n), nn.Linear)
                        and getattr(block, n).out_features == 1), None)
    shared_attrs = [n for n in others if n != shared_gate]

    twin = _random_twin(block, dev)
    dtype = next(twin.parameters()).dtype
    g = torch.Generator(device="cpu").manual_seed(4321)
    x3d = torch.randn(1, _PROBE_TOKENS, hidden, generator=g).to(dev, dtype)
    x2d = x3d.view(-1, hidden)
    ref = twin(x3d)
    hidden_path = next((p for p, leaf in _flatten(ref)
                        if isinstance(leaf, torch.Tensor) and leaf.is_floating_point()
                        and leaf.shape[-1] == hidden and leaf.numel() == x2d.numel()), None)
    if hidden_path is None:
        return None, "block output has no hidden-state tensor"
    ref_y = dict(_flatten(ref))[hidden_path].reshape(x2d.shape)
    r_out = getattr(twin, router_attr)(x2d)

    k = int(getattr(block, "top_k", 0) or getattr(block, "num_experts_per_tok", 0)
            or getattr(getattr(block, router_attr), "top_k", 0) or 2)
    scales = [1.0]
    for src in (block, getattr(block, router_attr), getattr(block, "config", None)):
        for an in (dir(src) if src is not None else []):
            if "scal" in an.lower() and not an.startswith("_"):
                v = getattr(src, an, None)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 and float(v) not in scales:
                    scales.append(float(v))
    cands = []
    if isinstance(r_out, torch.Tensor):
        if r_out.shape[-1] != E:
            return None, f"router output has {r_out.shape[-1]} columns, not {E}"
        cands = [dict(router_kind="logits", score_fn=sf, renorm=rn, scale=sc)
                 for sf in ("softmax", "sigmoid") for rn in (True, False) for sc in scales]
    elif isinstance(r_out, (tuple, list)):
        T = x2d.shape[0]
        ids = [i for i, t in enumerate(r_out) if isinstance(t, torch.Tensor) and not t.is_floating_point()
               and t.dim() == 2 and t.shape[0] == T]
        ws = [i for i, t in enumerate(r_out) if isinstance(t, torch.Tensor) and t.is_floating_point()
              and t.dim() == 2 and t.shape[0] == T and t.shape[1] != E]
        if len(ids) != 1 or len(ws) != 1:
            return None, "router tuple has no single (top-k ids, top-k weights) pair"
        k = r_out[ids[0]].shape[1]
        cands = [dict(router_kind="tuple", tuple_idx_pos=ids[0], tuple_w_pos=ws[0], scale=sc) for sc in scales]
    else:
        return None, f"router returns {type(r_out).__name__}"
    shared_modes = (["sigmoid_gate", "add"] if shared_gate else ["add"]) if shared_attrs else ["none"]

    tw_experts = twin._modules[experts_attr]
    for rc in cands:
        for sm in shared_modes:
            plan = Plan(experts_attr=experts_attr, router_attr=router_attr, num_experts=E, top_k=k,
                        shared_attrs=shared_attrs, shared_gate_attr=shared_gate, shared_mode=sm, **rc)
            idx, wts, routs = _route(twin, plan, x2d)
            y = _loop_experts(x2d, idx, wts, tw_experts)
            s = _shared_out(twin, plan, x2d)
            if s is not None:
                y = y + s.to(y.dtype)
            if _rel_err(y, ref_y) >= _REL_TOL:
                continue
            if not _attach_template(plan, ref, hidden_path, routs, x3d.shape):
                return None, "block output has tensors that do not come from the router"
            return plan, "ok"
    return None, "no routing / shared-expert candidate reproduced the block"


def plan_blocks(blocks: list, dev: torch.device) -> list:
    """[(name, block, attr)] -> [(name, block, attr, plan)] for the blocks a plan was found for (one probe per class)."""
    by_cls: dict = {}
    out = []
    for name, block, attr in blocks:
        key = (type(block), attr)
        if key not in by_cls:
            by_cls[key] = build_plan(block, attr, dev)
            plan, why = by_cls[key]
            if plan is None:
                logger.info(f"MoE: {type(block).__name__} keeps its own expert loop ({why})")
            else:
                logger.info(f"MoE: {type(block).__name__} routing found: {plan.router_kind}"
                            f"{'' if plan.router_kind == 'tuple' else ' ' + plan.score_fn}, top-{plan.top_k}, "
                            f"shared experts {plan.shared_mode}")
        plan = by_cls[key][0]
        if plan is not None:
            out.append((name, block, attr, copy.copy(plan)))
    return out


@torch.no_grad()
def check_real(block: nn.Module, attr: str, plan: Plan, dev: torch.device) -> Optional[float]:
    """Relative difference between the real block and its planned, stacked twin (None on the meta device)."""
    from .moe_experts import stack_frozen_experts
    p = next(block.parameters(), None)
    if p is None or p.device.type == "meta":
        return None
    ref = copy.deepcopy(block).to(dev).eval()
    twin = copy.deepcopy(block).to(dev).eval()
    if not stack_frozen_experts(twin, attr, "loop", as_params=True):
        return None
    twin._bk_plan = plan
    twin.forward = types.MethodType(planned_forward, twin)
    hidden = getattr(block, plan.router_attr).weight.shape[1]
    g = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn(1, _PROBE_TOKENS, hidden, generator=g) * 0.5).to(device=dev, dtype=p.dtype)
    a, b = ref(x), twin(x)
    a = a[0] if isinstance(a, (tuple, list)) else a
    b = b[0] if isinstance(b, (tuple, list)) else b
    return _rel_err(b, a)


def install(block: nn.Module, plan: Plan) -> None:
    block._bk_plan = plan
    block.forward = types.MethodType(planned_forward, block)
