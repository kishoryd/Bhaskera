"""
bhaskera.distributed.moe_experts
================================
Fast compute for frozen MoE experts (strategy: pipeline).

Why: HF's sparse MoE blocks loop over experts in Python and call torch.where per expert.
Each call has a data-dependent output size, so the host waits for the GPU once per expert:
128 waits per layer per micro-batch on Qwen3-MoE, paid again in the activation-checkpoint
recompute and in backward, on GEMMs of a few hundred rows. The layer ends up bound by
launches and host syncs, not FLOPs (Qwen3-30B-A3B ran at 4.7% MFU under the pipeline).

With LoRA the experts are frozen, so they need no weight gradients and may be re-stored in
any layout. stack_frozen_experts() moves each block's expert weights into three stacked
tensors [E, out, in] (same memory; the per-expert Linears are freed) and expert_forward()
computes all experts with one host sync per layer:

  sort the (token, expert) pairs by expert, then either
  - "loop": one GEMM chain per expert on its contiguous slice (exact rows, E launches), or
  - "bmm":  scatter into an [E, capacity, H] buffer and run three batched GEMMs
            (3 launches, but pads every expert to the busiest one's token count).
  "auto" uses bmm while the padding costs at most `max_pad` x the useful rows.

Routing still comes from moe_routing.select_experts, so the forward/recompute pinning is kept.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

# (gate, up, down) projection names inside one expert MLP
_LAYOUTS = (("gate_proj", "up_proj", "down_proj"),   # Qwen2/3-MoE, DeepSeek-style
            ("w1", "w3", "w2"))                       # Mixtral


def _layout(expert: nn.Module):
    for names in _LAYOUTS:
        mods = [getattr(expert, n, None) for n in names]
        if all(isinstance(m, nn.Linear) and m.bias is None for m in mods) and hasattr(expert, "act_fn"):
            return names
    return None


def stack_frozen_experts(block: nn.Module, attr: str, mode: str = "auto", max_pad: float = 1.5,
                         as_params: bool = False, lazy: bool = False) -> bool:
    """Re-store block.<attr> (a ModuleList of expert MLPs) as stacked frozen tensors.
    Returns False (and leaves the block untouched) for a layout it does not know.

    as_params: keep them as frozen parameters instead of buffers, so FSDP2 shards them like the rest of the layer
    (buffers would leave a full copy on every GPU) and DDP does not broadcast them every forward.
    lazy: leave the stacked tensors empty (no host RAM is used until written). Only for FSDP2 with the sharded load,
    which fills each rank's experts straight from the checkpoint files (distributed/fsdp.py)."""
    experts = block._modules.get(attr)
    if not isinstance(experts, nn.ModuleList) or not len(experts):
        return False
    names = _layout(experts[0])
    if names is None or any(_layout(e) != names for e in experts):
        return False
    if any(p.requires_grad for p in experts.parameters()):
        return False                       # LoRA on experts (lora.include_experts): keep modules
    src = {}
    for key, n in zip(("_bk_gate", "_bk_up", "_bk_down"), names):
        w0 = getattr(experts[0], n).weight
        if lazy:
            w = torch.empty((len(experts),) + tuple(w0.shape), dtype=w0.dtype, device=w0.device)
        else:
            w = torch.stack([getattr(e, n).weight.detach() for e in experts])
        src[key] = (attr, n)
        for e in experts:                  # free each expert's copy as soon as it is stacked
            getattr(e, n).weight = None
        if as_params:
            block.register_parameter(key, nn.Parameter(w, requires_grad=False))
        else:
            block.register_buffer(key, w, persistent=False)
    block._bk_src, block._bk_lazy = src, bool(lazy)    # where each stacked tensor lives in the checkpoint
    block._bk_act = experts[0].act_fn
    block._bk_mode, block._bk_max_pad = mode, float(max_pad)
    del block._modules[attr]
    block._bk_num_experts = block._bk_gate.shape[0]
    return True


def expert_forward(block: nn.Module, x: torch.Tensor, selected: torch.Tensor,
                   weights: torch.Tensor) -> torch.Tensor:
    """x [T, H], selected [T, k] expert ids, weights [T, k] routing weights -> [T, H]."""
    g, u, d, act = block._bk_gate, block._bk_up, block._bk_down, block._bk_act
    E, k = g.shape[0], selected.shape[1]
    flat = selected.reshape(-1)
    order = flat.argsort(stable=True)
    src = order // k                                   # token of each sorted pair
    counts = torch.bincount(flat, minlength=E)
    n = flat.numel()
    mode = block._bk_mode
    if mode != "loop":
        cap = int(counts.max())                        # the one host sync (bmm)
        if mode == "auto" and cap * E > block._bk_max_pad * n:
            mode = "loop"
    if mode == "loop":
        sizes = counts.tolist()                        # the one host sync (loop)
        outs = [F.linear(act(F.linear(c, g[e])) * F.linear(c, u[e]), d[e])
                for e, c in enumerate(x[src].split(sizes)) if sizes[e]]
        ys = torch.cat(outs)
    else:
        starts = torch.cumsum(counts, 0) - counts
        sel_sorted = flat[order]
        slot = sel_sorted * cap + (torch.arange(n, device=x.device) - starts[sel_sorted])
        buf = x.new_zeros(E * cap, x.shape[1]).index_copy(0, slot, x[src]).view(E, cap, -1)
        h = torch.bmm(act(torch.bmm(buf, g.transpose(1, 2))) * torch.bmm(buf, u.transpose(1, 2)),
                      d.transpose(1, 2))
        ys = h.reshape(E * cap, -1)[slot]
    ys = ys * weights.reshape(-1)[order, None].to(ys.dtype)
    return torch.zeros_like(x).index_add_(0, src, ys.to(x.dtype))


def stack_experts_for_training(model: nn.Module, cfg, profile, rank: int = 0, meta: bool = False,
                               lazy: bool = False) -> int:
    """DDP / FSDP2 / HSDP: store the frozen experts of every supported MoE block stacked (moe.expert_backend: auto),
    so a layer runs its experts with one host sync instead of one per expert. Only frozen experts (LoRA without
    lora.include_experts); trainable experts, 4-bit experts and layouts it does not know keep the model's own loop.

    The first block of each class is checked before anything changes: a copy is stacked and must give the same output
    as the original on random tokens. A mismatch stops the run (every rank must stack the same blocks, and ranks built
    on the meta device cannot check), naming moe.expert_backend: native as the way round it."""
    import copy
    from .moe_routing import make_routing_recompute_stable, routed_moe_blocks
    backend = str(getattr(getattr(cfg, "moe", None), "expert_backend", "auto") or "auto").lower()
    if backend not in ("auto", "native"):
        raise ValueError(f"moe.expert_backend={backend!r}: use auto or native")
    if backend == "native" or not getattr(profile, "is_moe", False):
        return 0
    if str(getattr(cfg.model, "quantization", "none") or "none").lower() != "none":
        return 0                                      # QLoRA: leave the experts as bitsandbytes loaded them
    if not cfg.lora.enabled or getattr(cfg.lora, "include_experts", False):
        return 0                                      # trainable experts keep their modules
    from .moe_routing import native_experts
    native = [(n, b, a) for n, b, a in routed_moe_blocks(model)[0] if native_experts(b._modules[a])]
    if native:
        # transformers 5 already stores the experts stacked and runs them with one grouped GEMM (or one host sync on
        # older torch). Only the routing is pinned between forward and recompute; the experts stay as they are.
        make_routing_recompute_stable(model)
        if rank == 0:
            logger.info(f"MoE: {len(native)} blocks use the model's stacked experts "
                        f"(experts_implementation={getattr(getattr(model, 'config', None), '_experts_implementation', None)})")
        return len(native)
    ok, other = routed_moe_blocks(model)
    frozen = lambda bl: [(n, b, a) for n, b, a in bl
                         if isinstance(b._modules[a], nn.ModuleList)
                         and not any(p.requires_grad for p in b._modules[a].parameters())]
    blocks = frozen(ok)
    planned = []
    if frozen(other):
        # Custom-code blocks (BharatGen Param2: its own gate module, shared experts): find their routing by probing
        # a random copy (moe_plan.py), the same on every rank.
        from . import moe_plan
        dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        planned = moe_plan.plan_blocks(frozen(other), dev)
    if not blocks and not planned:
        return 0
    if blocks:
        make_routing_recompute_stable(model)          # the block forward that calls expert_forward
    if planned and not meta:
        from . import moe_plan
        checked_p: set = set()
        for name, block, attr, plan in planned:
            if type(block) in checked_p:
                continue
            checked_p.add(type(block))
            err = moe_plan.check_real(block, attr, plan, dev)
            if err is not None and err > 3e-2:
                raise RuntimeError(f"stacked experts do not reproduce {type(block).__name__} ({name}): relative "
                                   f"difference {err:.3g}. Set moe.expert_backend: native in the recipe to use the "
                                   "model's own expert loop.")
            if err is not None and rank == 0:
                logger.info(f"stacked experts checked against {type(block).__name__}: relative difference {err:.2e}")
    checked: set = set()
    if not meta:
        for name, block, attr in blocks:
            if type(block) in checked:
                continue
            checked.add(type(block))
            err = _check_stacked(block, attr, copy)
            if err is None:
                continue
            if err > 3e-2:
                raise RuntimeError(f"stacked experts do not reproduce {type(block).__name__} ({name}): relative "
                                   f"difference {err:.3g}. Set moe.expert_backend: native in the recipe to use the "
                                   "model's own expert loop.")
            if rank == 0:
                logger.info(f"stacked experts checked against {type(block).__name__}: relative difference {err:.2e}")
    before = sum(p.numel() for _, b, a in blocks for p in b._modules[a].parameters())
    before += sum(p.numel() for _, b, a, _ in planned for p in b._modules[a].parameters())
    n = sum(stack_frozen_experts(b, a, "auto", as_params=True, lazy=lazy) for _, b, a in blocks)
    n_planned = 0
    for _, b, a, plan in planned:
        if stack_frozen_experts(b, a, "auto", as_params=True, lazy=lazy):
            from .moe_plan import install
            install(b, plan)
            n_planned += 1
    total = len(blocks) + len(planned)
    n += n_planned
    profile.stacked_expert_numel = before if n == total else 0   # for the FLOPs estimate (MFU)
    if n and getattr(profile, "expert_modules", None):    # FSDP and checkpointing wrap per expert from this list
        live = {id(m) for m in model.modules()}
        profile.expert_modules = [m for m in profile.expert_modules if id(m) in live]
    if rank == 0:
        logger.info(f"MoE: frozen experts stored stacked in {n}/{total} blocks"
                    f"{f' ({n_planned} through a probed routing plan)' if n_planned else ''} (moe.expert_backend: auto)")
    return n


@torch.no_grad()
def _check_stacked(block: nn.Module, attr: str, copy) -> "float | None":
    """Relative difference between the block and a stacked copy of it on 64 random tokens (None if it cannot run)."""
    p = next(block.parameters(), None)
    if p is None or p.device.type == "meta":
        return None
    # On the GPU when there is one: the model may still be on the CPU (FSDP builds it there), and kernels patched in
    # (Liger) only run on the GPU. Two copies of one block, so the model itself is not moved or changed.
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else p.device
    ref = copy.deepcopy(block).to(dev)
    twin = copy.deepcopy(block).to(dev)
    if not stack_frozen_experts(twin, attr, "loop", as_params=True):
        return None
    hidden = block.gate.in_features
    g = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn(1, 64, hidden, generator=g) * 0.5).to(device=dev, dtype=p.dtype)
    ref.eval(); twin.eval()
    a, b = ref(x), twin(x)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    a, b = a.float(), b.float()
    return float((a - b).norm() / a.norm().clamp_min(1e-12))
