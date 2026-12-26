"""
bhaskera.distributed.expert_parallel
====================================
Expert parallelism for frozen MoE experts (LoRA / QLoRA training with strategy: ddp).

Every GPU of a group of ``ep`` ranks keeps only ``E / ep`` of a layer's experts, so the experts
(almost all of a mixture-of-experts model) take ``1/ep`` of the memory on each GPU. A token is
sent to the GPU that holds the expert the router chose, computed there, and sent back:

  route (every rank, on its own tokens)  ->  all-to-all of the (token, expert) rows  ->
  local experts on the rows that arrived  ->  all-to-all back  ->  weight by the routing score, add up

The two all-to-alls are autograd functions, so the gradient of the loss reaches the router and
the LoRA adapters of the attention layers upstream exactly as without parallelism; the experts
themselves are frozen and need no gradient. Ranks of a group hold different data (this is data
parallelism with the experts shared out), so DDP still averages the adapter gradients over all
ranks.

Built on moe_experts.py: ``stack_frozen_experts`` first stores a block's experts as three stacked
tensors; ``shard_experts`` then keeps this rank's slice and drops the rest, one block at a time, so
a model never needs more than one layer's full experts in memory at once (do this on the CPU,
before the model is moved to the GPU).

Needs: experts frozen (no LoRA on experts), ``E`` divisible by ``ep``, a standard routed block
(see moe_routing.routed_moe_blocks). Not combined with the pipeline strategy (which has its own way
of fitting a big model) or with FSDP.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from .moe_experts import expert_forward, stack_frozen_experts
from bhaskera.models.compat import grouped_mm_bf16_only

grouped_mm_bf16_only()          # torch < 2.9 on Hopper: transformers' grouped GEMM takes bf16 only

logger = logging.getLogger(__name__)


@dataclass
class EPGroup:
    group: object            # a torch.distributed process group (or None for a single-process group of size 1)
    size: int
    rank: int                # rank inside the group


def make_ep_group(ep_size: int, world_size: Optional[int] = None, rank: Optional[int] = None) -> EPGroup:
    """Groups of ``ep_size`` consecutive ranks (a node's GPUs when ep_size divides the GPUs per node). Every rank calls this."""
    world = world_size if world_size is not None else (dist.get_world_size() if dist.is_initialized() else 1)
    me = rank if rank is not None else (dist.get_rank() if dist.is_initialized() else 0)
    if ep_size < 1 or world % ep_size:
        raise ValueError(f"expert_parallel={ep_size} must divide the {world} GPUs of the job")
    if ep_size == 1 or not dist.is_initialized():
        return EPGroup(None, 1, 0)
    mine = None
    for start in range(0, world, ep_size):                 # every rank creates every group, in the same order (a collective call)
        ranks = list(range(start, start + ep_size))
        g = dist.new_group(ranks)
        if me in ranks:
            mine = EPGroup(g, ep_size, me - start)
    return mine


def _shard_native(block: nn.Module, ep: EPGroup) -> int:
    """transformers 5 stacked experts: keep this rank's slice of every 3-D expert weight (frozen)."""
    experts = block._modules[block._bhaskera_experts_attr]
    total = int(experts.num_experts)
    if total % ep.size:
        raise ValueError(f"{total} experts cannot be shared out evenly over {ep.size} GPUs")
    local = total // ep.size
    lo, hi = ep.rank * local, (ep.rank + 1) * local
    sliced = {}
    for key, p in list(experts._parameters.items()):
        if p is not None and p.dim() >= 1 and p.shape[0] == total:
            experts._parameters[key] = nn.Parameter(p.detach()[lo:hi].clone(), requires_grad=False)
            sliced[key] = (lo, total)
    experts._bk_sliced = sliced                    # which experts this rank kept: the streamed load reads only those
    experts.num_experts = local
    block._bk_ep = ep
    block._bk_total_experts = total
    block._bk_num_experts = local
    return local


def shard_experts(block: nn.Module, ep: EPGroup) -> int:
    """Keep this rank's slice of a stacked block's experts. Returns the number of local experts."""
    from .moe_routing import native_experts
    if native_experts(block._modules.get(getattr(block, "_bhaskera_experts_attr", ""), None)):
        return _shard_native(block, ep)
    if not hasattr(block, "_bk_gate"):
        raise ValueError("shard_experts needs experts stored by stack_frozen_experts")
    total = block._bk_gate.shape[0]
    if total % ep.size:
        raise ValueError(f"{total} experts cannot be shared out evenly over {ep.size} GPUs")
    local = total // ep.size
    lo, hi = ep.rank * local, (ep.rank + 1) * local
    for key in ("_bk_gate", "_bk_up", "_bk_down"):
        setattr(block, key, getattr(block, key)[lo:hi].clone())        # clone: free the full tensor
    block._bk_sliced = {key: (lo, total) for key in ("_bk_gate", "_bk_up", "_bk_down")}
    block._bk_ep = ep
    block._bk_total_experts = total
    block._bk_num_experts = local
    return local


def apply_expert_parallel(model: nn.Module, ep: EPGroup, mode: str = "auto") -> int:
    """Stack the frozen experts of every supported MoE block and share them out over the group. Returns the number of blocks changed."""
    from .moe_routing import native_experts, routed_moe_blocks
    if ep.size == 1:
        return 0
    blocks = routed_moe_blocks(model)[0]
    if not blocks:
        raise ValueError("expert_parallel: this model has no routed MoE block the framework supports")
    from .moe_routing import make_routing_recompute_stable
    make_routing_recompute_stable(model)           # the routing forward that calls expert_forward_ep (before the experts modules are replaced)
    done = 0
    for _name, block, attr in blocks:
        experts = block._modules.get(attr)
        if experts is not None:                    # the base model is frozen; stacking needs to know the experts take no gradient
            for p in experts.parameters():
                p.requires_grad_(False)
        if hasattr(block, "_bk_gate") or native_experts(experts):
            pass                                   # already stacked (by stack_frozen_experts, or transformers 5)
        elif not stack_frozen_experts(block, attr, mode):
            raise ValueError("expert_parallel needs frozen experts in a layout it knows (gate/up/down projections): "
                             "turn off lora.include_experts, or use another strategy for this model")
        shard_experts(block, ep)
        done += 1
    return done


def _full_shape_views(model: nn.Module) -> tuple[list, dict, list]:
    """Every tensor still to be loaded, as (name, tensor) with expert slices shown at their full size (a meta
    tensor with E rows); name -> first expert this rank holds; and the saved buffers that already have a value
    (from the model's __init__), which are read from the checkpoint too when it has them. Tied tensors are listed once."""
    named, first, seen, optional = [], {}, set(), []
    for mname, mod in model.named_modules():
        sliced = getattr(mod, "_bk_sliced", {})
        for store in (mod._parameters, mod._buffers):
            for key, t in store.items():
                if t is None or id(t) in seen:
                    continue
                seen.add(id(t))
                name = f"{mname}.{key}" if mname else key
                if key in sliced:
                    lo, total = sliced[key]
                    named.append((name, torch.empty((total,) + tuple(t.shape[1:]), dtype=t.dtype, device="meta")))
                    first[name] = lo
                elif t.is_meta:
                    named.append((name, t))
                elif store is mod._buffers and key not in getattr(mod, "_non_persistent_buffers_set", set()):
                    optional.append((name, t))
    return named, first, optional


def missing_from_checkpoint(model: nn.Module, ckpt_dir: str) -> list[str]:
    """Names of the empty tensors that the checkpoint files cannot fill (an empty list: the streamed load can be used)."""
    from .fsdp import _sharded_load_plan, _stacked_sources
    named, _, _ = _full_shape_views(model)
    plan = _sharded_load_plan(named, ckpt_dir, _stacked_sources(model))
    return [n for n, _ in named if n not in plan]


def fill_from_checkpoint(model: nn.Module, ckpt_dir: str, device: torch.device) -> int:
    """Expert parallelism for models bigger than a node's memory: the model was built empty (meta device) and its
    experts already shared out, so give every empty tensor storage on this rank's GPU and read it straight from the
    safetensors files, this rank's experts only. Nothing larger than one checkpoint tensor passes through host RAM
    (the old way loaded the whole bf16 model on the CPU in every rank: 470 GB for Qwen3-235B, twice per node).
    Returns the number of tensors read."""
    from .fsdp import _read_rows, _read_shard_from_checkpoint, _read_stacked_shard, _sharded_load_plan, _stacked_sources
    named, first, optional = _full_shape_views(model)
    plan = _sharded_load_plan(named + optional, ckpt_dir, _stacked_sources(model))
    left = [n for n, _ in named if n not in plan]
    named += [(n, t) for n, t in optional if n in plan]
    if left:
        raise RuntimeError(f"expert parallelism: {len(left)} tensors are not in the checkpoint files in a known layout, "
                           f"e.g. {left[:3]}. Set BHASKERA_EP_STREAMED_LOAD=0 to load the whole model on the CPU instead.")
    new: dict[int, torch.Tensor] = {}               # old tensor -> its replacement on the GPU (keeps tied weights tied)
    for mod in model.modules():
        for store, is_param in ((mod._parameters, True), (mod._buffers, False)):
            for key, t in list(store.items()):
                if t is None:
                    continue
                if id(t) not in new:
                    if t.is_meta:
                        data = torch.empty(t.shape, dtype=t.dtype, device=device)
                    else:
                        data = t.detach().to(device)        # buffers made in __init__ (RoPE inv_freq) and the like
                    new[id(t)] = nn.Parameter(data, requires_grad=t.requires_grad) if is_param else data
                store[key] = new[id(t)]
    live = dict(model.named_parameters(remove_duplicate=False))
    live.update(dict(model.named_buffers(remove_duplicate=False)))
    open_files: dict = {}
    try:
        for name, _view in named:
            src, dst = plan[name], live[name]
            if name in first and isinstance(src, list):          # one checkpoint tensor (or pair) per expert
                lo = first[name]
                _read_stacked_shard(dst, open_files, src[lo:lo + dst.shape[0]], device)
            elif name in first:                                    # all experts in one stacked checkpoint tensor
                lo = first[name]
                with torch.no_grad():
                    block = _read_rows(src[0], src[1], lo, lo + dst.shape[0])
                    if len(src) > 2:                               # stored [E, in, out] (Qwen3-VL-MoE): swap back
                        block = block.transpose(1, 2)
                    dst.copy_(block.to(device=device, dtype=dst.dtype))
            elif isinstance(src, list):
                _read_shard_from_checkpoint(dst, open_files, src, None, device)
            else:
                _read_shard_from_checkpoint(dst, open_files, src[0], src[1], device, transposed=len(src) > 2)
    finally:
        open_files.clear()
    return len(named)


def _all_to_all(x: torch.Tensor, out_splits: list[int], in_splits: list[int], group) -> torch.Tensor:
    """all_to_all_single that carries the gradient (the backward is the reverse exchange)."""
    from torch.distributed import _functional_collectives as fc
    return fc.all_to_all_single_autograd(x, out_splits, in_splits, group)


def expert_forward_ep(block: nn.Module, x: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """x [T, H], selected [T, k] global expert ids, weights [T, k] -> [T, H]; the experts of the block are spread over block._bk_ep."""
    ep: EPGroup = block._bk_ep
    local = block._bk_num_experts
    k = selected.shape[1]
    flat = selected.reshape(-1)
    owner = torch.div(flat, local, rounding_mode="floor")
    order = owner.argsort(stable=True)
    src = order // k                                              # token of each pair, in send order
    send = torch.bincount(owner, minlength=ep.size)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=ep.group)            # how many rows every rank sends me
    send_l, recv_l = send.tolist(), recv.tolist()                 # the host sync of this layer
    rows = _all_to_all(x[src], recv_l, send_l, ep.group)          # the token rows for my experts
    local_ids = (flat[order] - owner[order] * local).to(torch.int64)
    ids = torch.empty(sum(recv_l), dtype=torch.int64, device=x.device)
    dist.all_to_all_single(ids, local_ids, output_split_sizes=recv_l, input_split_sizes=send_l, group=ep.group)
    if rows.shape[0]:
        ones = torch.ones(rows.shape[0], 1, dtype=rows.dtype, device=rows.device)
        if hasattr(block, "_bk_gate"):
            out = expert_forward(block, rows, ids[:, None], ones)
        else:                                                     # transformers 5 experts module, local slice
            out = block._modules[block._bhaskera_experts_attr](rows, ids[:, None], ones)
    else:
        out = rows
    back = _all_to_all(out, send_l, recv_l, ep.group)             # each row returns to the rank that sent it
    back = back * weights.reshape(-1)[order, None].to(back.dtype)
    return torch.zeros_like(x).index_add_(0, src, back.to(x.dtype))
