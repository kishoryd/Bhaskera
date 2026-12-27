"""
bhaskera.distributed.fsdp
=========================
FSDP2 (torch.distributed._composable.fsdp.fully_shard) wrap + mixed precision.

Design notes:
  * We call fully_shard three times (experts → layers → root) so that the
    MoE forward only all-gathers the activated experts, not the full set.
  * MixedPrecisionPolicy is the SINGLE source of mixed-precision truth.
    The training loop no longer wraps forward in torch.autocast.
  * "auto" dtype resolution reads from the ModelProfile produced by
    introspect.py, so no layer-name hardcoding is required.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from bhaskera.introspect import ModelProfile
from .activation_ckpt import apply_activation_checkpointing, apply_encoder_checkpointing

logger = logging.getLogger(__name__)

# Rank-0 weight broadcast bucket: caps the extra GPU memory and the number of collectives.
_BROADCAST_BUCKET_BYTES = 256 * 1024 * 1024

_DTYPE_MAP = {
    "float32":  torch.float32,
    "float16":  torch.float16,
    "bfloat16": torch.bfloat16,
}


def shard_encoder_blocks(model: nn.Module, profile: ModelProfile, fully_shard, **shard_kwargs) -> int:
    """fully_shard every encoder block (vision, audio towers) of a multimodal model.
    Returns the number of blocks wrapped. Must run before the root is wrapped."""
    from bhaskera.models.multimodal import encoder_block_classes

    classes = tuple(encoder_block_classes(profile.encoders))
    if not classes:
        logger.warning("Multimodal model but no encoder blocks were found; encoders stay in the root unit")
        return 0
    blocks = [m for m in model.modules() if isinstance(m, classes)]   # list first: fully_shard rewrites classes
    for block in blocks:
        fully_shard(block, reshard_after_forward=True, **shard_kwargs)
    logger.info("FSDP2: per-block sharding applied to encoders: " + ", ".join(
        f"{e.modality} {len(e.blocks)} x {e.block_cls.__name__}" for e in profile.encoders if e.block_cls))
    return len(blocks)


def _reshard_group_size(fsdp_cfg, mesh, world_size: int) -> int:
    """The size of the rank block a layer's backward all-gather runs in; 0 means all ranks (full resharding).

    A setting that cannot work (not a divisor of the world size, or with HYBRID_SHARD) is reported and dropped.
    """
    group = int(getattr(fsdp_cfg, "reshard_after_forward_group", 0) or 0)
    if group and not (1 < group < world_size and world_size % group == 0):
        logger.warning(
            f"fsdp.reshard_after_forward_group={group} must divide world size "
            f"{world_size} and lie strictly between 1 and it; using full resharding"
        )
        return 0
    if group and mesh is not None:
        logger.warning(
            "fsdp.reshard_after_forward_group has no effect with HYBRID_SHARD "
            "(the shard group is already the small group); ignoring it"
        )
        return 0
    return group


def touch_skipped_experts(model: nn.Module) -> int:
    """For MoE blocks whose experts are trainable modules: add 0 x one element of every expert weight to the block's
    output, so an expert that got no tokens on this rank still has a (zero) gradient. FSDP2 reduce-scatters a
    layer's gradients as one buffer built from the parameters that have one; without this the buffer differs
    between ranks. Runs inside the layer's forward, where the weights are gathered. Returns the blocks changed."""
    from .moe_routing import _EXPERT_ATTRS
    n = 0
    for module in model.modules():
        attr = next((a for a in _EXPERT_ATTRS if isinstance(module._modules.get(a), nn.ModuleList)), None)
        if attr is None or getattr(module, "_bk_touch", False):
            continue
        if not any(p.requires_grad for p in module._modules[attr].parameters()):
            continue

        def hook(mod, args, output, attr=attr):
            # read the parameters now: FSDP2 swaps in new (gathered) parameter objects for the forward
            params = [p for p in mod._modules[attr].parameters() if p.requires_grad]
            if not params:
                return output
            zero = sum(p.reshape(-1)[:1].sum() for p in params) * 0.0
            if isinstance(output, torch.Tensor):
                return output + zero.to(output.dtype)
            if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
                return (output[0] + zero.to(output[0].dtype),) + output[1:]
            return output

        module.register_forward_hook(hook)
        module._bk_touch = True
        n += 1
    return n


def wrap_fsdp2(
    model: nn.Module,
    cfg,
    local_rank: int,
    profile: ModelProfile,
) -> nn.Module:
    try:
        from torch.distributed._composable.fsdp import (
            fully_shard, MixedPrecisionPolicy, CPUOffloadPolicy, OffloadPolicy,
        )
    except ImportError as e:
        raise ImportError(
            "FSDP2 requires PyTorch >= 2.4. "
            "Either upgrade PyTorch or set training.distributed.strategy: ddp."
        ) from e

    fsdp_cfg = cfg.training.distributed.fsdp
    mp_policy = _build_mp_policy(fsdp_cfg, profile, MixedPrecisionPolicy)
    decoder_cls = _resolve_decoder_cls(model, fsdp_cfg, profile)

    # Rank 0's real weights, taken before sharding so the names match. Same tensors, no extra host RAM;
    # the other ranks built on the meta device.
    rank = dist.get_rank()
    _pretrained_state_dict = rank0_tensors(model, rank)

    # None for FULL_SHARD (the default 1D mesh over all ranks); a 2D (replicate, shard) mesh for HYBRID_SHARD.
    # Every fully_shard() call below gets the same mesh, since units cannot mix meshes.
    mesh = _build_device_mesh(fsdp_cfg)

    # cpu_offload moves sharded params, grads and optimizer state to host RAM between uses: slower steps, a lower
    # GPU memory floor. It applies to every unit.
    offload_policy = CPUOffloadPolicy() if fsdp_cfg.cpu_offload else OffloadPolicy()

    # Experts run by the model's own loop skip experts with no tokens, so ranks can skip different collectives.
    # Keep them inside their decoder layer's unit, and give skipped trainable experts a zero gradient.
    if profile.is_moe and profile.expert_modules:
        if fsdp_cfg.shard_experts_individually:
            logger.info(f"FSDP2: {len(profile.expert_modules)} expert modules run the model's own loop; they are "
                        "sharded with their decoder layer, not one unit per expert (a skipped expert would stall "
                        "the other ranks)")
        n = touch_skipped_experts(model)
        if n:
            logger.info(f"FSDP2: trainable experts in {n} MoE blocks always get a gradient (zero when skipped)")

    # One unit per decoder layer. After forward a layer keeps: True, a 1/world shard; K, a 1/K shard
    # (backward gathers within K ranks); False, the whole layer (used for the last keep_gathered_layers).
    world_size = dist.get_world_size()
    group = _reshard_group_size(fsdp_cfg, mesh, world_size)
    keep_last = max(0, int(getattr(fsdp_cfg, "keep_gathered_layers", 0) or 0))
    if decoder_cls is None:
        logger.warning(
            "No decoder layer class found — applying fully_shard to root only. "
            "Memory use will be suboptimal."
        )
    else:
        layers = [m for m in model.modules() if isinstance(m, decoder_cls)]
        for i, module in enumerate(layers):
            if i >= len(layers) - keep_last:
                raf = False
            else:
                raf = group if group else True
            fully_shard(module, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy,
                        reshard_after_forward=raf)
        if group or keep_last:
            logger.info(
                f"FSDP2: backward all-gather over blocks of {group or world_size} ranks; "
                f"last {min(keep_last, len(layers))} layers kept gathered between forward and backward"
            )
        logger.info(
            f"FSDP2: per-layer sharding applied to {len(layers)} "
            f"{decoder_cls.__name__} layers"
        )
        _apply_prefetch_hints(layers, fsdp_cfg)

    # Multimodal models: each encoder block is its own unit, so a tower is never gathered whole.
    if profile.is_multimodal and getattr(fsdp_cfg, "shard_encoder_blocks", True):
        shard_encoder_blocks(model, profile, fully_shard,
                             mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)

    # Root: not resharded after forward by default, since backward needs it at once.
    fully_shard(
        model, mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy,
        reshard_after_forward=fsdp_cfg.root_reshard_after_forward,
    )

    # Activation checkpointing.
    if fsdp_cfg.activation_checkpointing:
        apply_activation_checkpointing(model, profile, decoder_cls)
        if profile.is_multimodal and getattr(fsdp_cfg, "checkpoint_encoders", False):
            apply_encoder_checkpointing(model, profile)

    # Fill every shard with rank 0's values. fully_shard keeps the module names, so they still match. Collective.
    _broadcast_pretrained_weights(
        model, _pretrained_state_dict, torch.device(f"cuda:{local_rank}"),
        ckpt_dir=sharded_load_dir(cfg),
    )

    logger.info(
        f"FSDP2 wrap complete | param_dtype={mp_policy.param_dtype} | "
        f"reduce_dtype={mp_policy.reduce_dtype} | moe={profile.is_moe} | "
        f"ac={fsdp_cfg.activation_checkpointing} | cpu_offload={fsdp_cfg.cpu_offload} | "
        f"mesh={'1D world (FULL_SHARD)' if mesh is None else tuple(mesh.shape)}"
    )
    return model


_CHECKPOINT_PREFIXES = ("thinker.",)
# model name -> checkpoint name, for checkpoints older than the model class (transformers 5 renames them at load time)
_CHECKPOINT_RENAMES = ((".mlp.", ".block_sparse_moe."),)     # Mixtral


def _in_checkpoint(key: str, weight_map: dict) -> Optional[str]:
    """The checkpoint's name for a model tensor name: as is, under a known prefix, or with a known renaming. None if absent."""
    if key in weight_map:
        return key
    names = [key] + [key.replace(a, b) for a, b in _CHECKPOINT_RENAMES if a in key]
    for k in names:
        for p in ("",) + _CHECKPOINT_PREFIXES:
            if p + k in weight_map:
                return p + k
    return None


def _check_same_tensors_on_all_ranks(named: list) -> None:
    """
    The weight broadcast assumes every rank holds the same tensors (names, shapes, dtypes)
    in the same order; rank 0 builds the model for real, the others on `meta`. If the two
    builds differ (seen: tied embeddings tied on one path only), the bucketed broadcasts
    fall out of step and every rank hangs until the NCCL timeout. Compare a digest first
    and fail at once with the difference.
    """
    import hashlib

    sig = [(n, tuple(t.shape), str(t.dtype)) for n, t in named]
    digest = hashlib.sha256(repr(sig).encode()).hexdigest()
    digests: list = [None] * dist.get_world_size()
    dist.all_gather_object(digests, (digest, len(sig)))
    if len({d for d, _ in digests}) == 1:
        return
    ref: list = [None]
    if dist.get_rank() == 0:
        ref[0] = sig
    dist.broadcast_object_list(ref, src=0)
    mine, theirs = set(sig), set(ref[0])
    raise RuntimeError(
        f"rank {dist.get_rank()} has {len(sig)} tensors, rank 0 has {len(ref[0])} "
        f"(per rank: {[n for _, n in digests]}). Only here: {sorted(mine - theirs)[:5]}; "
        f"only on rank 0: {sorted(theirs - mine)[:5]}. The meta-device build must match "
        "rank 0's real build (see models/loader.py)."
    )


def _checkpoint_key(name: str) -> str:
    """Model FQN -> safetensors key: drop the PEFT and activation-checkpoint wrappers."""
    if name.startswith("base_model.model."):
        name = name[len("base_model.model."):]
    for seg in (".base_layer.", "._checkpoint_wrapped_module.", "._fsdp_wrapped_module."):
        name = name.replace(seg, ".")
    return name


def rank0_tensors(model: nn.Module, rank: int) -> Optional[dict]:
    """Rank 0's tensors to broadcast, captured before sharding: its state_dict (same tensors, no copies).

    When rank 0 built on meta as well (models/loader.py, rank0_builds_on_meta) only its real tensors can be broadcast,
    and its buffers are kept too, non-persistent ones (RoPE inv_freq) included, because to_empty() in
    _broadcast_pretrained_weights() replaces the live ones.
    """
    if rank != 0:
        return None
    sd = model.state_dict()
    if not any(p.is_meta for p in model.parameters()):
        return sd
    sd = {k: v for k, v in sd.items() if not v.is_meta}
    for k, b in model.named_buffers():
        if not b.is_meta:
            sd.setdefault(k, b.detach())
    return sd


def sharded_load_dir(cfg) -> Optional[str]:
    """The checkpoint folder every rank reads its own shards from (fsdp.sharded_load), or None to broadcast from rank 0."""
    if not getattr(cfg.training.distributed.fsdp, "sharded_load", True):
        return None
    d = cfg.model.name
    if not d or not os.path.isdir(d):
        return None
    if not any(os.path.exists(os.path.join(d, f)) for f in ("model.safetensors.index.json", "model.safetensors")):
        return None
    return d


def _stacked_sources(model: nn.Module) -> dict:
    """Stacked expert tensors (distributed/moe_experts.py): param name -> (experts attr, projection, lazy)."""
    out = {}
    for mname, m in model.named_modules():
        src = getattr(m, "_bk_src", None)
        if src:
            for key, (attr, proj) in src.items():
                out[f"{mname}.{key}" if mname else key] = (attr, proj, bool(getattr(m, "_bk_lazy", False)))
    return out


def _sharded_load_plan(named: list, ckpt_dir: Optional[str], stacked: Optional[dict] = None) -> dict:
    """
    Map tensor FQN -> (safetensors file, key) for every tensor that can be read
    straight from the checkpoint with a matching shape. Every rank computes the
    same plan from the same files, so the remaining broadcasts stay in lockstep.
    Returns {} (all-broadcast, the old behaviour) whenever the checkpoint is not
    a local safetensors directory. Stacked experts map to a list of (file, key), one per expert, and stacked
    experts that the checkpoint stores with the last two axes swapped to (file, key, True).
    """
    stacked = stacked or {}
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return {}
    index = os.path.join(ckpt_dir, "model.safetensors.index.json")
    single = os.path.join(ckpt_dir, "model.safetensors")
    try:
        from safetensors import safe_open
        if os.path.exists(index):
            with open(index) as f:
                weight_map = json.load(f)["weight_map"]
        elif os.path.exists(single):
            with safe_open(single, framework="pt") as f:
                weight_map = {k: "model.safetensors" for k in f.keys()}
        else:
            return {}
        shapes: dict[str, tuple] = {}
        for fname in sorted(set(weight_map.values())):
            with safe_open(os.path.join(ckpt_dir, fname), framework="pt") as f:
                for k in f.keys():
                    shapes[k] = tuple(f.get_slice(k).get_shape())
    except Exception as e:  # noqa: BLE001 — same files on every rank, so same outcome
        logger.warning(f"sharded load disabled ({e}); falling back to rank-0 broadcast")
        return {}
    plan = {}
    for name, tensor in named:
        key = _checkpoint_key(name)
        # Omni checkpoints store the thinker (what ExaAI trains) under "thinker."; Mixtral's under older names
        key = _in_checkpoint(key, weight_map) or key
        if key in weight_map and shapes.get(key) == tuple(tensor.shape):
            plan[name] = (os.path.join(ckpt_dir, weight_map[key]), key)
        elif key in weight_map and _transposed_in_checkpoint(key, tensor, shapes):
            plan[name] = (os.path.join(ckpt_dir, weight_map[key]), key, True)
        elif name in stacked and tensor.dim() == 3:
            attr, proj, _ = stacked[name]
            base = key.rsplit(".", 1)[0]
            keys = []
            for e in range(tensor.shape[0]):
                k = f"{base}.{attr}.{e}.{proj}.weight"
                k = _in_checkpoint(k, weight_map) or k
                keys.append(k if k in weight_map and shapes.get(k) == tuple(tensor.shape[1:]) else None)
            if all(keys):
                plan[name] = [(os.path.join(ckpt_dir, weight_map[k]), k) for k in keys]
        elif tensor.dim() == 3 and key.rsplit(".", 1)[-1] in _NATIVE_EXPERT_PARTS:
            srcs = _native_expert_sources(key, tensor, weight_map, shapes, ckpt_dir)
            if srcs:
                plan[name] = srcs
    return plan


# transformers 5 stacked expert weight -> the per-expert checkpoint tensors it is made of (concatenated on dim 0),
# in each naming the checkpoints use: Qwen-MoE style, then Mixtral (w1 = gate, w3 = up, w2 = down)
_NATIVE_EXPERT_PARTS = {"gate_up_proj": (("gate_proj", "up_proj"), ("w1", "w3")), "down_proj": (("down_proj",), ("w2",))}
# Stacked experts that some checkpoints store with the last two axes swapped ([E, in, out], Qwen3-VL-MoE). transformers
# transposes them while loading (Transpose(1, 2) in its conversion mapping), only when the shapes differ; so does this.
_TRANSPOSED_EXPERTS = (".experts.gate_up_proj", ".experts.down_proj")


def _transposed_in_checkpoint(key: str, tensor: torch.Tensor, shapes: dict) -> bool:
    """Whether the checkpoint holds this stacked expert tensor with its last two axes swapped."""
    s = shapes.get(key)
    return (tensor.dim() == 3 and key.endswith(_TRANSPOSED_EXPERTS) and s is not None
            and s == (tensor.shape[0], tensor.shape[2], tensor.shape[1]))


def _read_rows(fname: str, key: str, lo: int, hi: int) -> torch.Tensor:
    """Rows lo:hi (dim 0) of one checkpoint tensor, as stored, read with plain file reads into host RAM.
    safetensors hands out slices as views of the memory-mapped file, and on a Lustre file system page faults on such a
    view read slowly (a few MB/s) or many times the block when copied in strides (18 GB read for a 192 MB block); one
    plain read of the block's byte range runs at the disk's speed."""
    from bhaskera.models.fast_load import read_rows
    return read_rows(fname, key, lo, hi)


def _native_expert_sources(key: str, tensor: torch.Tensor, weight_map: dict, shapes: dict, ckpt_dir: str):
    """Checkpoints keep one tensor per expert (experts.<e>.gate_proj.weight ...); transformers 5 stacks them at load
    time into experts.gate_up_proj [E, 2I, H] and experts.down_proj [E, H, I]. Returns, per expert, the (file, key)
    pairs whose concatenation is that expert's slice, or None when the checkpoint is laid out differently (the tensor
    then comes from rank 0, which loaded it through transformers)."""
    base, proj = key.rsplit(".", 1)
    for parts in _NATIVE_EXPERT_PARTS[proj]:
        out = []
        for e in range(tensor.shape[0]):
            keys = [_in_checkpoint(f"{base}.{e}.{part}.weight", weight_map) for part in parts]
            if None in keys:
                break
            rows = sum(shapes[k][0] for k in keys)
            if any(tuple(shapes[k][1:]) != tuple(tensor.shape[2:]) for k in keys) or rows != tensor.shape[1]:
                break
            out.append(tuple((os.path.join(ckpt_dir, weight_map[k]), k) for k in keys))
        else:
            return out
    return None


def _build_device_mesh(fsdp_cfg):
    """
    Resolve fsdp.sharding_strategy to the mesh fully_shard() should use.

    FSDP2 has no ShardingStrategy enum -- the strategy is the mesh. A 1D mesh
    is ZeRO-3 over every rank; a 2D (replicate, shard) mesh is HSDP: params
    are sharded along "shard" and replicated along "replicate", so per-layer
    all-gathers span only one shard group and the only cross-group collective
    is the gradient all-reduce. SHARD_GRAD_OP / NO_SHARD have no mesh form
    and stay no-ops (warned) as before.
    """
    import os

    strategy = (getattr(fsdp_cfg, "sharding_strategy", None) or "FULL_SHARD").upper()
    if strategy == "FULL_SHARD":
        return None
    if strategy != "HYBRID_SHARD":
        logger.warning(
            f"fsdp.sharding_strategy={strategy!r} has no FSDP2 equivalent and is "
            "ignored -- running FULL_SHARD. Supported: FULL_SHARD, HYBRID_SHARD."
        )
        return None

    world = dist.get_world_size()
    shard = int(getattr(fsdp_cfg, "hsdp_shard_size", 0) or 0)
    if shard <= 0:
        shard = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
    if shard <= 0 or world % shard != 0:
        raise ValueError(
            f"HYBRID_SHARD: hsdp_shard_size={shard} must be > 0 and divide "
            f"world_size={world}."
        )
    if shard == world:
        logger.warning(
            f"HYBRID_SHARD with shard size == world_size ({world}) is FULL_SHARD; "
            "using the default 1D mesh."
        )
        return None

    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh(
        "cuda", (world // shard, shard), mesh_dim_names=("replicate", "shard")
    )
    _log_shard_group_placement(mesh)
    return mesh


def _log_shard_group_placement(mesh) -> None:
    """
    Log how many nodes each shard group spans. HSDP's benefit depends on it:
    a group inside one node keeps weight all-gathers off the network
    entirely; a group spanning nodes still pays InfiniBand for them. Rank
    ordering comes from Ray Train, so this is checked rather than assumed.
    Collective -- every rank must call it.
    """
    import socket

    hosts: list = [None] * dist.get_world_size()
    dist.all_gather_object(hosts, socket.gethostname())
    if dist.get_rank() != 0:
        return
    spans = [
        len({hosts[r] for r in group})
        for group in mesh.mesh.tolist()  # rows = shard groups
    ]
    logger.info(
        f"HSDP mesh: {mesh.shape[0]} replica groups x {mesh.shape[1]} GPUs/shard group; "
        f"nodes spanned per shard group: min={min(spans)} max={max(spans)}"
    )


def _local_slices(tensor: torch.Tensor, full_shape) -> tuple:
    """For a sharded (DTensor) parameter: the slices of the full tensor this rank holds."""
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    shape, offset = compute_local_shape_and_global_offset(full_shape, tensor.device_mesh, tensor.placements)
    return tuple(slice(o, o + s) for s, o in zip(shape, offset))


def _flush_bucket(bucket: list, pg, bucket_bytes: int) -> None:
    """Broadcast the full tensors of one bucket from rank 0, then copy each rank's own slice into its parameter."""
    from torch.distributed.tensor import DTensor

    if not bucket:
        return
    dist._broadcast_coalesced(pg, [full for _, _, full in bucket], bucket_bytes, 0)
    # detach(): to_local() returns an autograd view that cannot be written in place.
    with torch.no_grad():
        for _, tensor, full in bucket:
            if isinstance(tensor, DTensor):
                tensor.to_local().detach().copy_(full[_local_slices(tensor, full.shape)])
            else:
                tensor.detach().copy_(full)
    bucket.clear()


def _local_part(tensor: torch.Tensor) -> tuple:
    """(slices of the full tensor this rank holds, the local tensor to write them into)."""
    from torch.distributed.tensor import DTensor

    if isinstance(tensor, DTensor):
        return _local_slices(tensor, tensor.shape), tensor.to_local().detach()
    return tuple(slice(None) for _ in tensor.shape), tensor.detach()


def _span(s: slice, n: int) -> tuple[int, int]:
    return (s.start or 0, n if s.stop is None else s.stop)


def _header(fname: str, headers: dict) -> tuple:
    h = headers.get(fname)
    if not isinstance(h, tuple):
        from bhaskera.models.fast_load import read_header
        h = headers[fname] = read_header(fname)
    return h


def _read_part(fname: str, key: str, slices: tuple, headers: dict) -> torch.Tensor:
    """Part of one checkpoint tensor: its rows slices[0], read with one plain read, then slices[1:] of them.
    No slices: the whole tensor."""
    from bhaskera.models.fast_load import read_rows, read_tensor
    h = _header(fname, headers)
    shape = h[1][key]["shape"]
    if not shape or not slices:
        return read_tensor(fname, key, h)
    lo, hi = _span(slices[0], shape[0])
    return read_rows(fname, key, lo, hi, h)[(slice(None),) + tuple(slices[1:])]


def _checkpoint_block(shape, entry, slices: tuple, headers: dict):
    """slices of one model tensor (full shape `shape`), read from the checkpoint into host RAM, as stored. entry is
    the tensor's plan entry: (file, key), (file, key, True) when the file holds it with its last two axes swapped, or
    for stacked experts a list with one (file, key) per expert, or per expert the parts concatenated on dim 0. For
    stacked experts the result is a list, one tensor per expert in slices[0]."""
    from bhaskera.models.fast_load import read_rows
    if isinstance(entry, list):
        e0, e1 = _span(slices[0], len(entry))
        out = []
        for src in entry[e0:e1]:
            if isinstance(src[0], tuple):
                out.append(torch.cat([_read_part(f, k, (), headers) for f, k in src], 0)[tuple(slices[1:])])
            else:
                out.append(_read_part(src[0], src[1], tuple(slices[1:]), headers))
        return out
    fname, key = entry[0], entry[1]
    if len(entry) > 2:                    # stored [E, in, out]: read the rows, then swap and take the rest
        lo, hi = _span(slices[0], shape[0])
        rows = read_rows(fname, key, lo, hi, _header(fname, headers))
        return rows.transpose(-1, -2)[(slice(None),) + tuple(slices[1:])]
    return _read_part(fname, key, tuple(slices), headers)


def _copy_block(dst: torch.Tensor, block) -> None:
    if block is None:
        return
    with torch.no_grad():
        if isinstance(block, list):
            for j, b in enumerate(block):
                dst[j].copy_(b)
        else:
            dst.copy_(block)


def _first_source(entry) -> tuple:
    src = entry[0] if isinstance(entry, list) else entry
    if isinstance(src[0], tuple):
        src = src[0]
    return src[0], src[1]


def _block_reader(items: list, headers: dict):
    """Read many (local tensor, full shape, plan entry, slices) pieces in background threads, several files at once.
    Iterate it for (local tensor, block); copy each block with _copy_block."""
    from bhaskera.models.fast_load import BlockReader
    jobs = []
    for dst, shape, entry, slices in items:
        if not dst.numel():
            continue
        fname, key = _first_source(entry)
        off = _header(fname, headers)[1][key]["data_offsets"][0]
        jobs.append((dst, fname, off, dst.numel() * dst.element_size(),
                     functools.partial(_checkpoint_block, tuple(shape), entry, tuple(slices), headers)))
    return BlockReader(jobs)


def _read_shard_from_checkpoint(tensor: torch.Tensor, open_files: dict, fname, key: Optional[str],
                                device: Optional[torch.device] = None, transposed: bool = False) -> None:
    """Read just this rank's slice of one tensor straight from the safetensors file into the parameter, with plain
    reads. fname is a list for stacked experts (one checkpoint tensor per expert). transposed: the file holds the
    tensor with its last two axes swapped; the matching block is read and swapped back. open_files caches headers."""
    entry = fname if isinstance(fname, list) else ((fname, key, True) if transposed else (fname, key))
    slices, dst = _local_part(tensor)
    if dst.numel():
        _copy_block(dst, _checkpoint_block(tensor.shape, entry, slices, open_files))


def _read_stacked_shard(tensor: torch.Tensor, open_files: dict, sources: list,
                        device: Optional[torch.device] = None) -> None:
    """Stacked experts [E, ...]: read this rank's slice of each expert it holds from that expert's own tensor."""
    _read_shard_from_checkpoint(tensor, open_files, sources, None, device)


def _full_tensor_for_broadcast(name: str, tensor: torch.Tensor, rank0_state: dict, rank: int, device: torch.device,
                               missing: list):
    """The full tensor this rank puts into a broadcast: rank 0's real value, an empty buffer on every other rank."""
    from torch.distributed.tensor import DTensor

    if rank != 0:
        return torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
    src = rank0_state.get(name)
    # Non-persistent buffers (rotary inv_freq) are not in state_dict(); rank 0's live value is the right one.
    if src is None and not isinstance(tensor, DTensor) and not tensor.is_meta:
        src = tensor
    if src is None:
        missing.append(name)
        return torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
    return src.detach().to(device=device, dtype=tensor.dtype, copy=True)


def _broadcast_pretrained_weights(
    model: nn.Module, rank0_state_dict: Optional[dict], device: torch.device,
    ckpt_dir: Optional[str] = None,
) -> None:
    """Fill every rank's sharded (DTensor) parameters with the pretrained values, with bounded GPU memory.

    Not torch.distributed.checkpoint's set_model_state_dict(..., broadcast_from_rank0=True): its peak GPU cost is the
    whole unsharded model on every rank, which ran Qwen3-30B-A3B (60 GB in bf16) out of memory on an 80 GB A100. Its
    local shard is a view that keeps the full tensor's storage alive until the whole loop ends. Here each full tensor is
    broadcast, the local shard is copied so it owns its storage, and the full tensor is dropped at once: peak GPU is
    this rank's shard plus the single largest tensor.

    Sharded load (fsdp.sharded_load, on by default): tensors found in the checkpoint's safetensors files are not
    broadcast. Every rank reads its own slice from disk, in parallel. Having rank 0 read the whole checkpoint and push
    it through one GPU took 600 s of wrap time for Llama-3.3-70B on 8 nodes. Only tensors without a checkpoint entry
    (LoRA adapters, non-persistent buffers such as RoPE inv_freq, tied weights) still come from rank 0.
    """
    rank = dist.get_rank()
    sd = rank0_state_dict if rank0_state_dict is not None else {}

    # to_empty() keeps FSDP's references to the shards; new parameters would leak the old ones.
    if any(p.is_meta for p in model.parameters()):
        model.to_empty(device=device, recurse=True)

    # Sorted by name: remote code can register tensors in a different order on rank 0, and the broadcasts pair them by position.
    named = sorted(list(model.named_parameters()) + list(model.named_buffers()), key=lambda kv: kv[0])
    _check_same_tensors_on_all_ranks(named)

    # One collective per tensor is unusable at MoE scale (Qwen3-30B-A3B: 18,867 tensors, 478 s of wrap time, nearly all
    # of it latency on tiny payloads), so tensors go in buckets: peak extra GPU memory is one bucket, not the model.
    bucket_bytes = _BROADCAST_BUCKET_BYTES
    pg = dist.distributed_c10d._get_default_group()

    missing: list[str] = []
    bucket: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    bucket_size = 0
    stacked = _stacked_sources(model)
    plan = _sharded_load_plan(named, ckpt_dir, stacked)
    empty = [n for n, (_, _, lazy) in stacked.items() if lazy and n not in plan]
    if empty:
        # Left empty on purpose at build time (moe_experts lazy stacking): nothing else could fill them.
        raise RuntimeError(f"{len(empty)} stacked expert tensors could not be read from {ckpt_dir}, e.g. {empty[:2]}. "
                           "Set moe.expert_backend: native in the recipe.")
    headers: dict = {}
    reader, t_read = None, time.time()
    if plan:
        # Every rank reads its own slices in background threads, several files at once, while the broadcasts run.
        items = []
        for name, tensor in named:
            if name in plan:
                slices, dst = _local_part(tensor)
                items.append((dst, tensor.shape, plan[name], slices))
        reader = _block_reader(items, headers)

    for name, tensor in named:
        if name in plan:
            continue
        full = _full_tensor_for_broadcast(name, tensor, sd, rank, device, missing)
        bucket.append((name, tensor, full))
        bucket_size += full.numel() * full.element_size()
        if bucket_size >= bucket_bytes:
            _flush_bucket(bucket, pg, bucket_bytes)
            bucket_size = 0

    _flush_bucket(bucket, pg, bucket_bytes)
    if reader is not None:
        for dst, block in reader:
            _copy_block(dst, block)

    if rank == 0 and plan:
        logger.info(
            f"FSDP2 sharded load: {len(plan)} of {len(named)} tensors read per rank "
            f"from {ckpt_dir} ({reader.summary() if reader else ''}, {time.time() - t_read:.1f} s with the broadcasts); "
            f"{len(named) - len(plan)} broadcast from rank 0"
        )
    if rank == 0 and missing:
        logger.warning(
            f"{len(missing)} model tensors had no entry in the pretrained "
            f"state dict and were left uninitialised, e.g. {missing[:5]}"
        )


def _apply_prefetch_hints(layers: list[nn.Module], fsdp_cfg) -> None:
    """
    Explicit forward/backward prefetch scheduling for a per-layer-wrapped
    transformer stack.

    Without this, FSDP2 falls back to implicit prefetch heuristics that
    often fail to overlap the next layer's all-gather with the current
    layer's compute in a plain per-layer wrap — every layer ends up
    blocking on its own gather instead. Each layer here is an FSDPModule
    (fully_shard() return value), which exposes set_modules_to_forward
    /backward_prefetch() directly.
    """
    if len(layers) < 2:
        return
    depth = max(1, int(getattr(fsdp_cfg, "prefetch_depth", 1) or 1))
    if fsdp_cfg.forward_prefetch:
        for i, layer in enumerate(layers[:-1]):
            layer.set_modules_to_forward_prefetch(layers[i + 1:i + 1 + depth])
    if fsdp_cfg.backward_prefetch:
        # Backward runs in reverse layer order, so each layer prefetches
        # the PREVIOUS layer(s)' params.
        for i, layer in enumerate(layers[1:], start=1):
            layer.set_modules_to_backward_prefetch(layers[max(0, i - depth):i][::-1])


def _build_mp_policy(fsdp_cfg, profile: ModelProfile, MixedPrecisionPolicy):
    if fsdp_cfg.param_dtype == "auto":
        param_dtype = profile.model_dtype
    else:
        param_dtype = _DTYPE_MAP.get(fsdp_cfg.param_dtype, torch.bfloat16)

    # reduce_dtype=float32 is safer for MoE because gradients are sparse
    # and low-precision reductions amplify routing noise.
    if fsdp_cfg.reduce_dtype == "auto":
        reduce_dtype = torch.float32 if profile.is_moe else param_dtype
    else:
        reduce_dtype = _DTYPE_MAP.get(fsdp_cfg.reduce_dtype, torch.bfloat16)

    if fsdp_cfg.buffer_dtype == "auto":
        output_dtype = param_dtype
    else:
        output_dtype = _DTYPE_MAP.get(fsdp_cfg.buffer_dtype, torch.bfloat16)

    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
    )


def _resolve_decoder_cls(model: nn.Module, fsdp_cfg, profile: ModelProfile) -> Optional[type]:
    """
    Priority:
        1. explicit names in fsdp_cfg.transformer_layer_cls (back-compat)
        2. auto-detected class from introspection profile
    """
    if fsdp_cfg.transformer_layer_cls:
        found = _find_layer_classes_by_name(model, fsdp_cfg.transformer_layer_cls)
        if found:
            return found[0]
        logger.warning(
            f"Manual transformer_layer_cls {fsdp_cfg.transformer_layer_cls} "
            "not found in model — falling back to auto-detection"
        )
    return profile.decoder_layer_cls


def _find_layer_classes_by_name(model: nn.Module, names: list[str]) -> list[type]:
    found: dict[str, type] = {}
    for module in model.modules():
        cls_name = module.__class__.__name__
        if cls_name in names and cls_name not in found:
            found[cls_name] = module.__class__
    missing = set(names) - set(found)
    if missing:
        logger.warning(f"FSDP2: layer classes not found in model: {missing}")
    return list(found.values())
