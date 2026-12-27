"""
bhaskera.distributed.context_parallel
=====================================
Context (sequence) parallelism for strategy: ddp or fsdp: one sequence is cut into ``cp`` pieces over a group of GPUs,
and attention runs as ring attention across the group, so sequences ``cp`` times longer fit in memory.

Built on torch.distributed.tensor.experimental.context_parallel (PyTorch >= 2.6, needs attn_implementation: sdpa).
Ranks of a group must see the same sequences, but the data loader gives every rank its own rows. So the group takes
turns: each member's batch is sent to the others (a broadcast of two small integer tensors) and the whole group
works on it with the sequence cut into pieces. A rank therefore does ``cp`` forward/backward passes per own batch,
each on 1/cp of the tokens: the same tokens per rank and step as without parallelism, with ``cp`` times less memory
for activations and logits. DDP's average over all ranks then gives the mean over all batches, as before.

The loss is computed here, not by the model: HF shifts labels inside a sequence, which is wrong at the cut. Labels are
shifted on the whole sequence first, every rank sums the cross-entropy of its pieces and divides by the number of
tokens of the whole batch, so that the pieces' gradients add up to the gradient of the batch loss.

Mixture-of-experts models: the router balance loss needs the share of tokens each expert got over the WHOLE sequence, but a
rank sees only its piece. The expert counts are summed over the group first (they carry no gradient), and every rank adds the
probability part of its own tokens, so the parts again add up to the loss of the whole batch (see balance_loss_part). The router
z-loss is a mean over tokens, so each rank adds its own tokens over the group's token count (z_loss_part).

Limits: no padding mask in attention (the attention is causal and padding is on the right, so it never reaches a real token),
no sequence packing, no multimodal inputs, no pipeline strategy, bf16/fp16/fp32 on GPUs with an SDPA kernel
for ring attention. Works with DDP (also QLoRA), FSDP2, HSDP and expert parallelism: they see each piece as an ordinary batch.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class CPGroup:
    mesh: object             # 1-D DeviceMesh of this rank's group
    group: object            # its process group
    size: int
    rank: int                # rank inside the group
    ranks: list              # global ranks of the group, in order


_cache: dict = {}


def make_cp_group(cp_size: int, device_type: str = "cuda") -> CPGroup:
    """Groups of ``cp_size`` consecutive ranks. Every rank calls this (it creates the process groups); the result is kept for the process."""
    if cp_size in _cache:
        return _cache[cp_size]
    from torch.distributed.device_mesh import init_device_mesh
    world, me = dist.get_world_size(), dist.get_rank()
    if cp_size < 1 or world % cp_size:
        raise ValueError(f"context_parallel={cp_size} must divide the {world} GPUs of the job")
    mesh = init_device_mesh(device_type, (world // cp_size, cp_size), mesh_dim_names=("dp", "cp"))
    sub = mesh["cp"]
    start = (me // cp_size) * cp_size
    _cache[cp_size] = CPGroup(sub, sub.get_group(), cp_size, me - start, list(range(start, start + cp_size)))
    return _cache[cp_size]


def validate(cfg, profile=None) -> None:
    """Refuse combinations the context-parallel path does not handle, before any GPU time is spent."""
    d = cfg.training.distributed
    cp = int(getattr(d, "context_parallel", 1) or 1)
    if cp <= 1:
        return
    if os.environ.get("BHASKERA_EXPERIMENTAL") != "1":
        raise ValueError("context_parallel is experimental (checked on small models only, not at real sizes, with evaluation, or for speed): set BHASKERA_EXPERIMENTAL=1 in the job to use it")
    if d.strategy.lower() not in ("ddp", "fsdp"):
        raise ValueError("context_parallel works with strategy: ddp or fsdp (FSDP2 and HSDP), not pipeline")
    if str(getattr(cfg.model, "attn_impl", "") or "").lower() != "sdpa":
        raise ValueError("context_parallel needs model.attn_impl: sdpa (ring attention is built on PyTorch's SDPA)")
    if getattr(cfg.data, "runtime_packing", False):
        raise ValueError("context_parallel cannot be combined with data.runtime_packing yet")
    if profile is not None and getattr(profile, "is_multimodal", False):
        raise ValueError("context_parallel is for text models for now (not multimodal models)")
    if getattr(cfg.data, "seq_len", 0):
        check_sequence(int(cfg.data.seq_len), cp)


@dataclass
class MoEBalance:
    """What forward_loss needs for the router balance loss of a mixture-of-experts model."""
    capture: object                     # trainer.moe.RouterCapture: records the routers' logits during the forward
    num_experts: int
    top_k: int
    weight: float                       # moe.aux_loss_weight
    mask: Optional[torch.Tensor] = None # [b, s] attention mask of the whole batch (1 = real token), or None
    z_weight: float = 0.0               # moe.router_z_loss_weight (0 = off)
    part: Optional[torch.Tensor] = None                  # set by forward_loss: this rank's part of the balance loss
    z_part: Optional[torch.Tensor] = None                # set by forward_loss: this rank's part of the z-loss (None when off)
    last_logits: list = field(default_factory=list)      # set by forward_loss: the routers' logits (for expert statistics)


def _piece(t: torch.Tensor, cp: CPGroup) -> torch.Tensor:
    """This member's contiguous piece of a [b, s] tensor."""
    sl = t.shape[1] // cp.size
    return t[:, cp.rank * sl:(cp.rank + 1) * sl]


def balance_loss_part(layers: list, num_experts: int, top_k: int, mask: Optional[torch.Tensor], cp: CPGroup) -> torch.Tensor:
    """This member's part of the router balance loss E x sum_e f_e x p_e (transformers' load_balancing_loss_func, every layer's
    tokens together). f_e, the share of picks that went to expert e, has no gradient: it is summed over the group so every member
    uses the whole sequence's value. p_e, the mean router probability, is a sum over tokens: each member adds its own tokens,
    divided by the token count of the whole sequence. Summed over the group the parts give exactly the loss of the whole batch."""
    logits = torch.cat([layer.reshape(-1, layer.shape[-1]).to(layers[0].device) for layer in layers], dim=0)   # (L*T, E)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    k = max(1, min(top_k or 1, logits.shape[-1]))
    chosen = torch.zeros_like(probs).scatter_(1, probs.topk(k, dim=-1).indices, 1.0)
    weights = torch.ones(probs.shape[0], 1, device=probs.device)
    if mask is not None:
        weights = _piece(mask, cp).reshape(-1).to(probs.device, torch.float32).repeat(len(layers)).unsqueeze(1)
    counts = torch.cat([(chosen * weights).sum(dim=0), weights.sum().reshape(1)]).detach()
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=cp.group)
    tokens = counts[-1].clamp(min=1.0)
    share = counts[:-1] / tokens                                     # f_e over the whole sequence
    mean_prob_part = (probs * weights).sum(dim=0) / tokens            # this member's part of p_e
    return (share * mean_prob_part).sum() * num_experts


def z_loss_part(layers: list, mask: Optional[torch.Tensor], cp: CPGroup) -> torch.Tensor:
    """This member's part of the router z-loss: per layer the mean over the WHOLE sequence's tokens of logsumexp(logits)^2,
    averaged over layers (trainer.moe.router_z_loss). Each member sums its own tokens and divides by the group's token count."""
    weights = None
    if mask is not None:
        weights = _piece(mask, cp).reshape(-1).to(layers[0].device, torch.float32)
    local_tokens = layers[0].reshape(-1, layers[0].shape[-1]).shape[0]
    count = weights.sum().reshape(1) if weights is not None else torch.tensor([float(local_tokens)], device=layers[0].device)
    dist.all_reduce(count, op=dist.ReduceOp.SUM, group=cp.group)
    total = None
    for layer in layers:
        z = torch.logsumexp(layer.reshape(-1, layer.shape[-1]).float(), dim=-1).pow(2)
        z_sum = (z * weights).sum() if weights is not None else z.sum()
        total = z_sum if total is None else total + z_sum
    return total / (count[0].clamp(min=1.0) * len(layers))


def share_mask(batch: dict, cp: CPGroup, src: int, device) -> Optional[torch.Tensor]:
    """The attention mask of group member ``src``'s batch, on every member (None if the batches carry no mask)."""
    has = torch.tensor([1 if batch.get("attention_mask") is not None else 0], device=device)
    dist.all_reduce(has, op=dist.ReduceOp.MIN, group=cp.group)
    if not int(has.item()):
        return None
    mask = batch["attention_mask"].to(device=device, dtype=torch.long).contiguous() if cp.rank == src else None
    shape = torch.tensor(list(mask.shape) if mask is not None else [0, 0], device=device, dtype=torch.int64)
    dist.broadcast(shape, src=cp.ranks[src], group=cp.group)
    if mask is None:
        mask = torch.empty(tuple(int(v) for v in shape.tolist()), dtype=torch.long, device=device)
    dist.broadcast(mask, src=cp.ranks[src], group=cp.group)
    return mask


def _loss_with_balance(model, target, valid, cp: CPGroup, moe: Optional[MoEBalance], **inputs) -> tuple:
    """(next-token loss part, the part to train on): _model_loss, plus the weighted balance-loss and z-loss parts when ``moe``
    is given (kept in moe.part and moe.z_part for the log)."""
    if moe is None:
        part = _model_loss(model, target, valid, **inputs)
        return part, part
    moe.capture.start()
    try:
        part = _model_loss(model, target, valid, **inputs)
    finally:
        moe.capture.stop()
    layers = moe.capture.full_logits()
    moe.capture.records = []
    moe.last_logits = [layer.detach() for layer in layers]
    if not layers:
        raise RuntimeError("context_parallel: the MoE router hooks recorded no router logits, so the balance loss cannot be "
                           "computed; check the model's router modules (bhaskera-diag shows router_modules)")
    moe.part = balance_loss_part(layers, moe.num_experts, moe.top_k, moe.mask, cp)
    total = part + moe.weight * moe.part
    if moe.z_weight > 0:
        moe.z_part = z_loss_part(layers, moe.mask, cp)
        total = total + moe.z_weight * moe.z_part
    return part, total


def shifted_labels(labels: torch.Tensor) -> torch.Tensor:
    """labels[t+1] at position t, -100 at the end: the target of each position, computed on the whole sequence."""
    out = torch.full_like(labels, -100)
    out[:, :-1] = labels[:, 1:]
    return out


def share_batch(batch: dict, cp: CPGroup, src: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The input_ids and labels of group member ``src``, on every member (a broadcast inside the group)."""
    ids = batch["input_ids"] if cp.rank == src else None
    lab = batch["labels"] if cp.rank == src else None
    shape = torch.tensor(list(ids.shape) if ids is not None else [0, 0], device=device, dtype=torch.int64)
    dist.broadcast(shape, src=cp.ranks[src], group=cp.group)
    b, s = (int(v) for v in shape.tolist())
    if ids is None:
        ids = torch.empty((b, s), dtype=torch.long, device=device)
        lab = torch.empty((b, s), dtype=torch.long, device=device)
    dist.broadcast(ids.contiguous(), src=cp.ranks[src], group=cp.group)
    dist.broadcast(lab.contiguous(), src=cp.ranks[src], group=cp.group)
    return ids, lab


def check_sequence(seq_len: int, cp_size: int) -> None:
    if seq_len % cp_size:
        raise ValueError(f"context_parallel={cp_size} needs a sequence length divisible by {cp_size}; data.seq_len is {seq_len}")


def _sdpa_module():
    import importlib
    try:
        return importlib.import_module("transformers.integrations.sdpa_attention")
    except ImportError:
        return type("NoSdpaModule", (), {})


def _no_mask():
    """Make Hugging Face's sdpa mask builder return no mask; returns the function that puts the original back."""
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as table, AttentionMaskInterface
        original = table["sdpa"]
    except Exception:
        return lambda: None                                    # another transformers version: nothing to change (the forward will say if a mask is passed)
    AttentionMaskInterface.register("sdpa", lambda *args, **kwargs: None)
    return lambda: AttentionMaskInterface.register("sdpa", original)


class _GatherSeq(torch.autograd.Function):
    """All-gather the pieces of a tensor along its sequence dim (dim 2 of [b, heads, seq, dim]); the backward sums the gradients of every
    member's use of the gathered tensor and hands each member the part that belongs to its own piece (a reduce-scatter)."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        n = dist.get_world_size(group)
        xs = x.movedim(2, 0).contiguous()                          # [seq, b, heads, dim]: the pieces then lie one after the other in memory
        out = torch.empty((n * xs.shape[0],) + xs.shape[1:], dtype=xs.dtype, device=xs.device)
        dist.all_gather_into_tensor(out, xs, group=group)
        return out.movedim(0, 2)

    @staticmethod
    def backward(ctx, g):
        n = dist.get_world_size(ctx.group)
        gs = g.movedim(2, 0).contiguous()
        out = torch.empty((gs.shape[0] // n,) + gs.shape[1:], dtype=gs.dtype, device=gs.device)
        dist.reduce_scatter_tensor(out, gs, op=dist.ReduceOp.SUM, group=ctx.group)
        return out.movedim(0, 2), None


def _allgather_attention(cp: CPGroup):
    """An attention function for Hugging Face (same signature as its sdpa one) that works on one piece of the sequence: the queries are this
    member's, the keys and values of all pieces are gathered, and each query sees the keys at or before its own global position (a causal
    mask with an offset). Used instead of ring attention: it needs no special SDPA kernel and works with any PyTorch that has SDPA."""
    sdpa_mod = _sdpa_module()
    repeat_kv = sdpa_mod.repeat_kv

    def fn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        if hasattr(module, "num_key_value_groups"):
            key = repeat_kv(key, module.num_key_value_groups)
            value = repeat_kv(value, module.num_key_value_groups)
        sl = query.shape[2]
        upto = (cp.rank + 1) * sl                                   # keys after this piece's last position are never visible
        k = _GatherSeq.apply(key.contiguous(), cp.group)[:, :, :upto]
        v = _GatherSeq.apply(value.contiguous(), cp.group)[:, :, :upto]
        rows = torch.arange(sl, device=query.device).unsqueeze(1) + cp.rank * sl
        cols = torch.arange(upto, device=query.device).unsqueeze(0)
        allowed = cols <= rows                                       # [sl, upto]
        out = F.scaled_dot_product_attention(query, k, v, attn_mask=allowed, dropout_p=dropout if module.training else 0.0, scale=scaling)
        return out.transpose(1, 2).contiguous(), None

    return fn


def _use_allgather_attention(cp: CPGroup):
    """Put the all-gather attention in place of Hugging Face's sdpa one; returns the function that puts the original back."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    AttentionInterface.register("sdpa", _allgather_attention(cp))
    return lambda: AttentionInterface.register("sdpa", original)


def cp_impl(local_len: int = 0) -> str:
    """"ring" (PyTorch's ring attention: least memory) or "allgather" (every member gathers the keys/values: works for any piece length and dtype,
    holds the full keys/values per layer). BHASKERA_CP_IMPL chooses; by default ring, except for pieces under 32 tokens, where torch 2.6's ring
    attention fails with the memory-efficient kernel (a bug in its log-sum-exp merge), so the all-gather one is used."""
    chosen = os.environ.get("BHASKERA_CP_IMPL", "").lower()
    if chosen in ("ring", "allgather"):
        return chosen
    return "ring" if local_len >= 32 else "allgather"


LOSS_CHUNK = 4096        # tokens of logits made at a time by the chunked loss


def _output_layer(model):
    """The model's output layer (lm_head) under DDP / PEFT wrappers, and the module that holds it, or (None, None)."""
    m = getattr(model, "module", model)
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    head = m.get_output_embeddings() if hasattr(m, "get_output_embeddings") else None
    if head is None or not hasattr(m, "lm_head") or m.lm_head is not head:
        return None, None
    return head, m


def _model_loss(model, target: torch.Tensor, valid: torch.Tensor, **inputs) -> torch.Tensor:
    """Summed next-token loss / valid of one forward pass, without making the logits of the whole piece at once.

    A 32k-token piece of a 150k-word vocabulary is 18.5 GiB of fp32 logits, more than context parallelism saves. When the output layer is
    frozen (LoRA, the usual case for long sequences), the model returns its hidden states (the output layer is swapped for an identity for the
    call) and the loss is made LOSS_CHUNK tokens at a time, each chunk's logits rebuilt in the backward pass. A trained output layer keeps the
    plain path, so that DDP still averages its gradient."""
    head, holder = _output_layer(model)
    if head is None or any(p.requires_grad for p in head.parameters()):
        logits = model(**inputs).logits
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100, reduction="sum") / valid
    from torch.utils.checkpoint import checkpoint
    holder.lm_head = torch.nn.Identity()
    try:
        hidden = model(**inputs).logits
    finally:
        holder.lm_head = head
    h = hidden.reshape(-1, hidden.shape[-1])
    t = target.reshape(-1)

    def piece(hc, tc):
        return F.cross_entropy(head(hc).float(), tc, ignore_index=-100, reduction="sum")
    total = None
    for i in range(0, h.shape[0], LOSS_CHUNK):
        part = checkpoint(piece, h[i:i + LOSS_CHUNK], t[i:i + LOSS_CHUNK], use_reentrant=False)
        total = part if total is None else total + part
    return total / valid


def forward_loss(model, input_ids: torch.Tensor, labels: torch.Tensor, cp: CPGroup, scale: float = 1.0,
                 backward: bool = True, moe: Optional[MoEBalance] = None) -> torch.Tensor:
    """Run one batch with its sequence cut over the group. Returns this rank's part of the loss (summed over the group it is the batch's
    mean loss), already multiplied by ``scale``; with ``backward`` the gradient has been computed too (inside the context, as ring
    attention's backward needs). With ``moe`` the router balance loss is trained too and its part is left in moe.part."""
    b, s = input_ids.shape
    check_sequence(s, cp.size)
    target = shifted_labels(labels)
    valid = (target != -100).sum().clamp(min=1)
    if cp_impl(s // cp.size) == "allgather":
        return _forward_loss_allgather(model, input_ids, target, valid, cp, scale, backward, moe)
    from torch.distributed.tensor.experimental import _attention as cp_attention, context_parallel
    # Each piece gets its own rotary positions. Ring attention takes no mask and is causal, so the sdpa mask builder
    # returns none while the pieces run (see _no_mask).
    positions = torch.arange(s, device=input_ids.device).unsqueeze(0).expand(b, s).contiguous()
    ids = input_ids.contiguous()
    # Contiguous pieces, not PyTorch's load-balanced head-and-tail pieces: with those a rank's position_ids are not increasing, which makes
    # Hugging Face take the row for packed sequences and build an attention mask, which ring attention does not accept.
    balanced = getattr(cp_attention._cp_options, "enable_load_balance", True)
    cp_attention._cp_options.enable_load_balance = False
    # Hugging Face hands grouped-query attention to SDPA with enable_gqa=True when there is no mask; ring attention does not take that argument
    # (its key/value pieces then no longer match the query), so keep the older way: the key/value heads are repeated before the call.
    sdpa_mod = _sdpa_module()
    gqa = getattr(sdpa_mod, "use_gqa_in_sdpa", None)
    if gqa is not None:
        sdpa_mod.use_gqa_in_sdpa = lambda *a, **k: False
    restore_mask = _no_mask()
    try:
        with context_parallel(cp.mesh, buffers=[ids, positions, target], buffer_seq_dims=[1, 1, 1]):
            part, total = _loss_with_balance(model, target, valid, cp, moe, input_ids=ids, position_ids=positions, use_cache=False)
            if backward:
                (total * scale).backward()
    finally:
        cp_attention._cp_options.enable_load_balance = balanced
        if gqa is not None:
            sdpa_mod.use_gqa_in_sdpa = gqa
        restore_mask()
    return part.detach()


def _forward_loss_allgather(model, input_ids, target, valid, cp: CPGroup, scale: float, backward: bool,
                            moe: Optional[MoEBalance] = None) -> torch.Tensor:
    """forward_loss with the all-gather attention: this member takes its contiguous piece of the sequence and runs the model on it."""
    b, s = input_ids.shape
    sl = s // cp.size
    lo, hi = cp.rank * sl, (cp.rank + 1) * sl
    ids = input_ids[:, lo:hi].contiguous()
    tgt = target[:, lo:hi].contiguous()
    positions = torch.arange(lo, hi, device=input_ids.device).unsqueeze(0).expand(b, sl).contiguous()
    restore_mask = _no_mask()
    restore_attn = _use_allgather_attention(cp)
    try:
        part, total = _loss_with_balance(model, tgt, valid, cp, moe, input_ids=ids, position_ids=positions, use_cache=False)
        if backward:
            (total * scale).backward()
    finally:
        restore_attn()
        restore_mask()
    return part.detach()


def eval_loss(model, batch: dict, cp: CPGroup, device) -> float:
    """Mean loss of every member's batch in turn (no gradients); the same value on every member."""
    total, n = 0.0, 0
    for turn in range(cp.size):
        ids, lab = share_batch(batch, cp, turn, device)
        with torch.no_grad():
            total += float(reduce_part(forward_loss(model, ids, lab, cp, backward=False), cp))
        n += 1
    return total / max(n, 1)


def reduce_part(part: torch.Tensor, cp: CPGroup) -> torch.Tensor:
    """The batch's mean loss, from every member's part."""
    total = part.clone()
    dist.all_reduce(total, op=dist.ReduceOp.SUM, group=cp.group)
    return total
