"""
bhaskera.trainer.loop
=====================
Pure training loop.


"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import pickle
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from bhaskera.introspect import ModelProfile
from bhaskera.utils import ThroughputTracker
from bhaskera.utils.system_stats import system_stats, cuda_memory_stats
from bhaskera.utils.node_stats import (flatten as flatten_node_reports, gather_node_reports,
                                       summary_line as node_summary_line)
from bhaskera.utils.nvtx_prof import capture_end, capture_window, nvtx_range
from bhaskera.utils.startup_timer import mark as startup_mark
from bhaskera.utils.peak_mem import peak_mem_gib

from .checkpointing import (build_resumed_scheduler, final_save_due, maybe_resume, requested_resume_step, save_and_prune,
                            step_save_due)
from .eval_metrics import token_accuracy_counts
from .eval_samples import capture_rows, load_tokenizer, render_rows
from bhaskera.utils.loggers.base import phase_span
from .moe import (compute_expert_utilization, disable_builtin_aux_loss, extract_aux_loss,
                  router_z_loss_from_output)
from .optim import build_optimizer
from .precision import resolve_autocast_dtype
from bhaskera.models.quantization import param_numel
from .step_timing import StepTimer

logger = logging.getLogger(__name__)


# FSDP2 + DDP gradient-sync helper

def _set_grad_sync(model: torch.nn.Module, enabled: bool) -> None:
    """
    Toggle gradient all-reduce for the wrapped model.

    Dispatches by wrapper type:

        FSDP2  → set_requires_gradient_sync(model, enabled)
                 Walks every sharded submodule regardless of any PEFT /
                 wrapper layers sitting on top.  set_requires_gradient_sync
                 bypasses wrapper __getattr__ chains and operates directly
                 on the FSDP2 submodule state.

        DDP    → model.require_backward_grad_sync = enabled
                 This is the underlying flag that DDP.no_sync() toggles.
                 Setting it directly avoids the no_sync() context-manager
                 dance (and works even when DDP is wrapping a PEFT model
                 that doesn't delegate the no_sync attribute).
                 SKIPPED when static_graph=True — DDP's static_graph mode
                 caches the reduction order on the first iteration and is
                 incompatible with mid-run sync toggling.

        Other  → no-op (single-GPU / CPU / mixed contexts).

    Call with enabled=False before every micro-step except the last,
    and enabled=True on the last micro-step so the all-reduce fires
    exactly once per optimizer step.
    """
    # ── FSDP2 path ──────────────────────────────────────────────────
    # set_requires_gradient_sync is a METHOD of FSDPModule, not a module-level
    # function: the old `from ... import set_requires_gradient_sync` raised
    # ImportError, which the except below swallowed, so FSDP reduce-scattered
    # gradients on every micro-step instead of once per optimizer step.
    try:
        from torch.distributed._composable.fsdp import FSDPModule
    except ImportError:
        # torch < 2.4 — FSDP2 unavailable, fall through to DDP / no-op.
        FSDPModule = None
    if FSDPModule is not None:
        # Every fully_shard()-ed module (root, decoder layers, experts), found
        # through any PEFT wrapper on top; recurse=False since each is visited.
        fsdp_modules = [m for m in model.modules() if isinstance(m, FSDPModule)]
        if fsdp_modules:
            for m in fsdp_modules:
                m.set_requires_gradient_sync(enabled, recurse=False)
            return

    # ── DDP path ────────────────────────────────────────────────────
    if isinstance(model, DDP):
        # static_graph=True bakes the reduction graph into DDP after the
        # first iteration; toggling require_backward_grad_sync after that
        # raises "Your training graph has changed in this iteration".
        if getattr(model, "_bhaskera_static_graph", False) or getattr(
            model, "static_graph", False
        ):
            return
        model.require_backward_grad_sync = enabled
        return

    # ── Non-distributed: nothing to do ──────────────────────────────


def _model_dim(model: torch.nn.Module, name: str) -> int:
    """num_hidden_layers / hidden_size from the HF config, through DDP/FSDP/PEFT wrappers."""
    m = model
    for _ in range(4):
        mc = getattr(m, "config", None)
        if mc is not None and getattr(mc, name, None):
            return int(getattr(mc, name))
        m = getattr(m, "module", None) or getattr(m, "base_model", None) or getattr(m, "model", None)
        if m is None:
            break
    return 0


def _uses_activation_checkpointing(cfg) -> bool:
    dist_cfg = cfg.training.distributed
    block = getattr(dist_cfg, str(dist_cfg.strategy).lower(), None)
    return bool(getattr(block, "activation_checkpointing", False))


def _multimodal_collator(cfg, device):
    """collate_fn for multimodal rows (data/multimodal.py), or None for text data."""
    from bhaskera.data.multimodal import MultimodalCollator, is_multimodal_data
    if not is_multimodal_data(cfg):
        return None
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
        str(getattr(cfg.model, "dtype", "bfloat16")), torch.bfloat16)
    return MultimodalCollator(cfg, device, media_dtype=dtype)


def _encoder_params(profile: ModelProfile) -> int:
    """Parameters of multimodal encoders (vision / audio towers)."""
    seen, n = set(), 0
    for enc in getattr(profile, "encoders", []) or []:
        for p in enc.tower.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                n += param_numel(p)
    return n


def _flops_params(model: torch.nn.Module, profile: ModelProfile, total_params: int) -> int:
    """
    Effective parameter count for ThroughputTracker's 6*N*D FLOPs estimate.

    For a dense model every parameter runs on every token, so N = total_params.
    For MoE that overstates FLOPs — and understates MFU — by roughly
    num_experts / (experts_per_token + num_shared_experts), since only a
    subset of routed experts (plus any always-on shared experts) actually
    execute per token. Observed on Qwen3-30B-A3B (128 experts, top-8): using
    total_params reports MFU ~10x too low, exactly the same class of error as
    the earlier /world_size double-division bug — a meter that silently
    reads wrong rather than raising, so it looks trustworthy until compared
    against a hand computation.

    profile.expert_modules (from introspect.py's _find_moe_components) is a
    flat list mixing routed *and* shared expert instances — the two aren't
    tracked separately at the module level — so both the active and total
    instance counts below include num_shared_experts on top of the routed
    figures, keeping numerator and denominator on the same basis.

    Falls back to total_params (the old, dense-shaped behaviour) whenever
    introspection couldn't determine the routing shape, rather than guessing
    a fraction from incomplete data.
    """
    # Multimodal: encoder towers run once per image / clip, not once per text token, so
    # they are left out of the per-token count (MFU then covers the language model only,
    # a slight under-estimate when the encoders are large).
    if getattr(profile, "is_multimodal", False):
        total_params = max(1, total_params - _encoder_params(profile))

    fused = getattr(profile, "fused_expert_modules", None) or []
    if profile.is_moe and fused and not profile.expert_modules:
        # Fused experts: every expert is a slice of one 3-D weight; top-k of them run per token.
        k, n = int(profile.experts_per_token), int(profile.num_experts)
        if k <= 0 or n <= 0:
            return total_params
        expert_params = sum(param_numel(p) for m in fused for p in m.parameters())
        return max(1, total_params - expert_params + expert_params * min(k, n) // n)

    if not profile.is_moe or not profile.expert_modules:
        return total_params

    num_experts   = int(profile.num_experts)       # routed experts/layer (config-derived)
    active_routed = int(profile.experts_per_token)  # top-k routed experts/token
    num_shared    = max(0, int(profile.num_shared_experts))

    if num_experts <= 0 or active_routed <= 0:
        return total_params

    active_routed = min(active_routed, num_experts)
    total_instances  = num_experts + num_shared
    active_instances = active_routed + num_shared

    expert_params = sum(param_numel(p) for m in profile.expert_modules for p in m.parameters())
    non_expert_params = total_params - expert_params
    if non_expert_params < 0:
        # expert_modules double-counted something (e.g. a module reachable
        # under two names) — don't propagate a bad estimate.
        return total_params

    return non_expert_params + expert_params * active_instances // total_instances


# Public entry point

def train(
    *,
    model: torch.nn.Module,
    dataset,
    cfg,
    profile: ModelProfile,
    rank: int,
    local_rank: int,
    tracker=None,
    world_size: int = 1,
    val_dataset=None,
    startup_watchdog=None,
) -> None:
    """
    Run the training loop.

    Args:
        model:       Distributed-wrapped model (FSDP2 or DDP).
        dataset:     Ray Dataset pre-tokenized by bhaskera.data.
        cfg:         ExaAI Config object.
        profile:     ModelProfile from introspection.
        rank:        Global rank of this worker.
        local_rank:  Local GPU index on this host.
        tracker:     Optional logger (MultiLogger from build_logger).
        world_size:  Total number of training ranks.
        val_dataset: Optional Ray Dataset shard for periodic eval /
                     MLPerf-style convergence early-stop (cfg.training.eval_steps,
                     target_eval_loss). None if data.val_tokenized_path isn't set.
    """
    device    = torch.device(f"cuda:{local_rank}")
    train_cfg = cfg.training
    ckpt_cfg  = cfg.checkpoint

    optimizer = build_optimizer(model, train_cfg)
    model.train()
    step = 0
    if ckpt_cfg.enabled:
        if startup_watchdog is not None:
            startup_watchdog.phase("resume checkpoint")
        step = maybe_resume(model, optimizer, ckpt_cfg.save_dir, requested_resume_step(ckpt_cfg))
        model.train()
    # built after the resume so the schedule continues from the resumed step (see build_resumed_scheduler)
    scheduler = build_resumed_scheduler(optimizer, train_cfg, step)
    best_ckpts: list[tuple[float, str]] = []
    grad_skip_count = 0  # consecutive non-finite-grad_norm steps; see max_grad_skip_steps

    # ── Throughput / MFU tracker ────────────────────────────────────
    metrics_cfg    = getattr(getattr(cfg, "monitoring", None), "metrics", None)
    throughput_on  = bool(getattr(metrics_cfg, "throughput", True)) if metrics_cfg else True
    peak_tflops    = float(getattr(metrics_cfg, "peak_tflops_per_gpu", 312.0)) if metrics_cfg else 312.0

    total_params     = sum(param_numel(p) for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_for_flops = _flops_params(model, profile, total_params) or trainable_params

    throughput = ThroughputTracker(
        params_for_flops=params_for_flops,
        world_size=max(1, int(world_size)),
        peak_flops_per_gpu=peak_tflops * 1e12,
        window=int(getattr(metrics_cfg, "throughput_window", 50)) if metrics_cfg else 50,
        warmup_steps=int(getattr(metrics_cfg, "throughput_warmup", 5)) if metrics_cfg else 5,
        trainable_params=trainable_params,
        num_layers=_model_dim(model, "num_hidden_layers"),
        hidden_size=_model_dim(model, "hidden_size"),
        recompute=_uses_activation_checkpointing(cfg),
    ) if throughput_on else None

    if tracker:
        tracker.log({
            "model/total_params":     float(total_params),
            "model/trainable_params": float(trainable_params),
            "model/active_params":    float(params_for_flops),
            "model/world_size":       float(world_size),
        }, step=0)

    start_step = step
    resume_skip = start_step * train_cfg.grad_accum if (start_step and getattr(ckpt_cfg, "resume_skip_data", True)) else 0
    for epoch in range(train_cfg.num_epochs):
        step, best_ckpts, stop_early, grad_skip_count = _run_epoch(
            model=model, dataset=dataset, val_dataset=val_dataset,
            optimizer=optimizer,
            scheduler=scheduler, cfg=cfg, profile=profile,
            rank=rank, local_rank=local_rank, device=device,
            epoch=epoch, step=step, tracker=tracker,
            best_ckpts=best_ckpts, throughput=throughput,
            world_size=world_size, grad_skip_count=grad_skip_count,
            startup_watchdog=startup_watchdog,
            skip_batches=resume_skip if epoch == 0 else 0,
        )
        if step >= train_cfg.max_steps or stop_early:
            break

    if final_save_due(ckpt_cfg, step, start_step):      # the end of the run, when it does not fall on a saved step
        with phase_span(tracker, "checkpoint", step=step, epoch=-1):
            best_ckpts = save_and_prune(model=model, optimizer=optimizer, step=step, avg_loss=0.0, ckpt_cfg=ckpt_cfg,
                                        rank=rank, best_ckpts=best_ckpts)

    _publish_adapter(model, cfg, tracker, rank, step)
    if tracker:
        tracker.finish()
    if rank == 0:
        logger.info("Training complete.")


# Validation (periodic eval + MLPerf-style convergence early-stop)

def _publish_adapter(model, cfg, tracker, rank: int, step: int) -> None:
    """When asked for in the recipe (logging.mlflow_log_adapter / mlflow_register_model): export the trained LoRA
    adapter in the standard PEFT format next to the checkpoints and attach it to the MLflow run. Every rank must
    call this (a sharded model is gathered first). A failure here never fails a finished training run."""
    log_cfg = cfg.logging
    if not (getattr(log_cfg, "mlflow_log_adapter", False) or getattr(log_cfg, "mlflow_register_model", None)):
        return
    try:
        from bhaskera.utils.adapter_export import export_adapter
        with phase_span(tracker, "adapter_export", step=step):
            out = export_adapter(model, os.path.join(cfg.checkpoint.save_dir, "adapter"), rank=rank,
                                 base_model=cfg.model.name, steps=step)
        if out is not None and tracker is not None:
            version = tracker.log_adapter(out, register_as=getattr(log_cfg, "mlflow_register_model", None),
                                          tags={"base_model": cfg.model.name, "steps": step})
            logger.info(f"adapter stored with the MLflow run" + (f", registered as version {version}" if version else ""))
    except Exception as e:
        logger.warning(f"adapter export failed (training itself finished): {e}")


def _run_eval(
    *, model, val_dataset, cfg, device, autocast_dtype, use_autocast,
    sample_sink: Optional[list] = None, sample_count: int = 0,
) -> tuple[Optional[float], Optional[float]]:
    """
    One full pass over this rank's local validation shard, no backward.

    Returns the cross-rank sample-weighted mean loss (identical value on
    every rank, via all_reduce) so every rank compares against
    target_eval_loss with the same number and either all stop or all
    continue — a per-rank-only decision would desync the collectives on
    the next training step. Returns None if no rank saw any eval batches
    (e.g. an empty val shard), rather than lying with a 0.0 loss that
    would trivially — and falsely — satisfy any early-stop target.

    Also returns next-token accuracy (None if the model returned no logits).
    training.eval_max_rows > 0 caps the rows evaluated (all ranks together).
    """
    train_cfg = cfg.training
    eval_bs   = train_cfg.eval_batch_size or train_cfg.batch_size

    was_training = model.training
    model.eval()

    mm_collate = _multimodal_collator(cfg, device)
    if mm_collate is not None:
        val_loader = val_dataset.iter_torch_batches(
            batch_size=eval_bs, drop_last=False, collate_fn=mm_collate,
        )
    else:
        val_loader = val_dataset.iter_torch_batches(
            batch_size=eval_bs,
            drop_last=False,
            dtypes={
                "input_ids":      torch.long,
                "attention_mask": torch.long,
                "labels":         torch.long,
            },
            device=device,
        )

    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    cap_rows = int(getattr(train_cfg, "eval_max_rows", 0) or 0)
    max_batches = -(-cap_rows // (world * eval_bs)) if cap_rows > 0 else None
    total_loss = 0.0
    n_batches  = 0
    correct = counted = 0
    has_logits = 1.0
    cp_size_eval = int(getattr(train_cfg.distributed, "context_parallel", 1) or 1)
    if cp_size_eval > 1:
        # Context parallelism: the sequence is cut over a group of ranks, which take turns on each member's batch, so every member must run the same
        # number of batches. Collect this rank's batches, agree on the smallest count in the group, and evaluate that many. Loss only (the logits are in pieces).
        from bhaskera.distributed import context_parallel as cpx
        cpg = cpx.make_cp_group(cp_size_eval)
        cached = []
        for batch in val_loader:
            cached.append({"input_ids": batch["input_ids"], "labels": batch["labels"]})
            if max_batches is not None and len(cached) >= max_batches:
                break
        count = torch.tensor([len(cached)], device=device, dtype=torch.int64)
        dist.all_reduce(count, op=dist.ReduceOp.MIN, group=cpg.group)
        autocast_cp = torch.autocast("cuda", dtype=autocast_dtype) if use_autocast else contextlib.nullcontext()
        with autocast_cp:
            for batch in cached[:int(count.item())]:
                total_loss += cpx.eval_loss(model, batch, cpg, device)
                n_batches += 1
        has_logits = 0.0
        val_loader = []
    with torch.no_grad():
        for batch in val_loader:
            if max_batches is not None and n_batches >= max_batches:
                break
            autocast_ctx = (
                torch.autocast("cuda", dtype=autocast_dtype)
                if use_autocast
                else contextlib.nullcontext()
            )
            with autocast_ctx:
                # Multimodal batches carry their media tensors (pixel_values, ...) too.
                fwd = batch if mm_collate is not None else {
                    k: batch[k] for k in ("input_ids", "attention_mask", "labels")}
                out = model(**fwd, use_cache=False)
            total_loss += out.loss.item()
            logits = getattr(out, "logits", None)
            if sample_sink is not None and len(sample_sink) < sample_count and logits is not None:
                sample_sink.extend(capture_rows(batch["input_ids"], batch["labels"], logits,
                                                sample_count - len(sample_sink)))
            n_batches  += 1
            if logits is None:
                has_logits = 0.0
            else:
                c, k = token_accuracy_counts(logits, batch["labels"])
                correct, counted = correct + c, counted + k

    if was_training:
        model.train()

    if dist.is_available() and dist.is_initialized():
        sums = torch.tensor(
            [total_loss, float(n_batches), float(correct), float(counted)],
            device=device, dtype=torch.float64,
        )
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        flag = torch.tensor([has_logits], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        total_loss_all, n_batches_all, correct_all, counted_all = sums.tolist()
        has_logits = flag.item()
    else:
        total_loss_all, n_batches_all = total_loss, float(n_batches)
        correct_all, counted_all = float(correct), float(counted)

    if n_batches_all == 0:
        return None, None
    acc = correct_all / counted_all if has_logits and counted_all > 0 else None
    return total_loss_all / n_batches_all, acc


def _log_oom_breakdown(snapshot: dict, dump_path: str) -> None:
    """TEMPORARY diagnostic (see BHASKERA_PROFILE_OOM above). Aggregates
    live allocated blocks by first non-torch-internal frame in their
    allocation call stack, largest first -- answers "what line of code is
    holding the memory", not just "how much is used"."""
    by_stack: dict = {}
    total_active = 0
    for seg in snapshot.get("segments", []):
        for blk in seg.get("blocks", []):
            if blk.get("state") != "active_allocated":
                continue
            size = blk.get("size", 0)
            total_active += size
            site = "unknown"
            for f in blk.get("frames", []):
                fname = f.get("filename", "")
                if any(k in fname for k in ("bhaskera", "transformers", "peft", "liger_kernel")):
                    site = f"{fname.split('/')[-1]}:{f.get('line', '?')} in {f.get('name', '?')}"
                    break
            by_stack.setdefault(site, [0, 0])
            by_stack[site][0] += size
            by_stack[site][1] += 1

    ranked = sorted(by_stack.items(), key=lambda kv: -kv[1][0])
    logger.error(f"OOM allocation breakdown (snapshot: {dump_path}, "
                 f"total active: {total_active/1e9:.2f}GB):")
    for site, (size, count) in ranked[:25]:
        logger.error(f"  {size/1e9:7.3f}GB  ({count:5d} allocs)  {site}")


# Single epoch

def _run_epoch(
    *, model, dataset, val_dataset, optimizer, scheduler, cfg, profile,
    rank, local_rank, device, epoch, step, tracker, best_ckpts,
    throughput: Optional[ThroughputTracker], world_size: int,
    grad_skip_count: int = 0,
    startup_watchdog=None,
    skip_batches: int = 0,
):
    train_cfg  = cfg.training
    ckpt_cfg   = cfg.checkpoint
    grad_accum = train_cfg.grad_accum

    strategy       = cfg.training.distributed.strategy.lower()
    autocast_dtype = resolve_autocast_dtype(cfg, profile)
    use_autocast   = (strategy == "ddp" and device.type == "cuda")

    moe_cfg         = getattr(cfg, "moe", None)
    aux_loss_weight = getattr(moe_cfg, "aux_loss_weight", 0.01) if moe_cfg else 0.01
    log_expert_util = (
        profile.is_moe and moe_cfg is not None
        and getattr(moe_cfg, "log_expert_utilization", True)
    )
    expert_log_every = getattr(moe_cfg, "log_every_n_steps", 10) if moe_cfg else 10
    z_loss_weight = float(getattr(moe_cfg, "router_z_loss_weight", 0.0) or 0.0) if moe_cfg else 0.0
    if profile.is_moe:
        n_coef = disable_builtin_aux_loss(model)
        if n_coef and rank == 0:
            logger.info(f"MoE: HF's built-in router_aux_loss_coef zeroed on {n_coef} module(s); "
                        f"the loss adds moe.aux_loss_weight={aux_loss_weight} x aux "
                        f"and moe.router_z_loss_weight={z_loss_weight} x z-loss")

    metrics_cfg = getattr(getattr(cfg, "monitoring", None), "metrics", None)
    sys_every   = int(getattr(metrics_cfg, "system_every_n_steps", 10)) if metrics_cfg else 10
    cuda_every  = int(getattr(metrics_cfg, "cuda_every_n_steps", 10))   if metrics_cfg else 10
    sys_on      = bool(getattr(metrics_cfg, "enabled", True))           if metrics_cfg else True
    node_every  = int(getattr(metrics_cfg, "node_stats_every_n_steps", 10)) if metrics_cfg else 10
    node_per_max = int(getattr(metrics_cfg, "node_stats_per_node_max", 16)) if metrics_cfg else 16

    if startup_watchdog is not None:
        startup_watchdog.phase("first batch + first step")

    # Packed rows (data/packing.py) carry per-example position_ids.
    packed = bool(getattr(cfg.data, "runtime_packing", False))

    cp = None                      # context parallelism: see distributed/context_parallel.py
    cp_size = int(getattr(cfg.training.distributed, "context_parallel", 1) or 1)
    if cp_size > 1:
        from bhaskera.distributed import context_parallel as cpx
        cpx.validate(cfg, profile)
        cp = cpx.make_cp_group(cp_size)

    # ── Data loader ─────────────────────────────────────────────────
    # fix #16: use prefetch_batches from config
    # fix loop: drop_last=True prevents shape mismatches in the last batch
    # fix loop: explicit dtypes — int64 is required for CUDA embedding lookup
    # Multimodal rows (data/multimodal.py): the collate_fn loads each batch's images /
    # video / audio in Ray's prefetch threads and returns GPU tensors, so dtypes/device
    # are not passed (Ray accepts either those or a collate_fn).
    mm_collate = _multimodal_collator(cfg, device)
    shuffle_kwargs = dict(
        local_shuffle_buffer_size=max(
            train_cfg.batch_size * cfg.data.local_shuffle_buffer_multiplier, 1000
        ),
        local_shuffle_seed=train_cfg.seed + rank,
    )
    if mm_collate is not None:
        loader = dataset.iter_torch_batches(
            batch_size=train_cfg.batch_size,
            prefetch_batches=max(1, int(getattr(cfg.data, "image_prefetch_batches", 2) or 2)),
            drop_last=True,
            collate_fn=mm_collate,
            **shuffle_kwargs,
        )
    else:
        loader = dataset.iter_torch_batches(
            batch_size=train_cfg.batch_size,
            prefetch_batches=cfg.data.prefetch_batches,   # fix #16
            drop_last=True,                               # fix loop: no shape mismatch
            dtypes={                                      # fix loop: int64 for embeddings
                "input_ids":      torch.long,
                "attention_mask": torch.long,
                "labels":         torch.long,
                **({"position_ids": torch.long} if packed else {}),
            },
            device=device,
            **shuffle_kwargs,
        )
    media_keys: list[str] = []

    epoch_loss     = 0.0
    epoch_aux_loss = 0.0
    epoch_steps    = 0

    # Loss EMA (for spike detection)
    loss_ema: Optional[float] = None
    loss_ema_alpha = 0.05

    # Tokens/samples per accum window — for throughput
    window_tokens  = 0
    window_samples = 0
    window_seq_len = 0

    optimizer.zero_grad(set_to_none=True)

    if throughput is not None:
        throughput.reset_step_clock()

    timer = StepTimer(
        enabled=sys_on and bool(getattr(metrics_cfg, "step_timing", True)),
        device=device, rank=rank, world_size=world_size,
        straggler_every_n_steps=int(getattr(metrics_cfg, "straggler_every_n_steps", 10))
        if metrics_cfg else 10,
    )

    # ── Training loop ───────────────────────────────────────────────
    # Gradient-sync invariant (non-negotiable):
    #   All-reduce must fire exactly ONCE per optimizer step — on the last
    #   micro-step of every accumulation window.  For FSDP2 we use
    #   set_requires_gradient_sync(); for DDP we toggle
    #   require_backward_grad_sync directly.  Both are routed through
    #   _set_grad_sync() above, which dispatches by wrapper type and
    #   safely falls back when neither applies (single-GPU, static_graph DDP).
    loader_iter = iter(loader)
    stop_early  = False
    if skip_batches > 0:        # resumed run: do not train again on the data the earlier steps already used
        skipped = 0
        while skipped < skip_batches and next(loader_iter, None) is not None:
            skipped += 1
        if rank == 0:
            logger.info(f"Resume: skipped {skipped} batches that earlier steps already trained on")

    while step < train_cfg.max_steps and not stop_early:
        capture_window(step)   # no-op unless BHASKERA_NSYS=1
        micro_losses:     list[torch.Tensor] = []
        micro_aux_losses: list[torch.Tensor] = []
        micro_z_losses: list[torch.Tensor] = []
        window_tokens  = 0
        window_samples = 0
        window_processed = 0
        timer.start_window()

        # ── Gradient accumulation loop ───────────────────────────────
        for micro_step in range(grad_accum):
            try:
                with timer.data_wait(), nvtx_range("data_wait"):
                    batch = next(loader_iter)
            except StopIteration:
                # Epoch exhausted mid-accumulation window — stop cleanly
                loader_iter = None  # type: ignore[assignment]
                break

            input_ids      = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels         = batch["labels"]

            try:
                window_tokens  += int(attention_mask.sum().item())
                window_processed += int(input_ids.numel())   # rows x seq_len, padding included
                window_samples += int(input_ids.size(0))
                window_seq_len  = int(input_ids.size(1))
            except Exception:
                pass

            is_last = (micro_step == grad_accum - 1)

            if cp is not None:
                # context parallelism: the group takes turns on each member's batch, the sequence cut over the group (distributed/context_parallel.py)
                from bhaskera.distributed import context_parallel as cpx
                for turn in range(cp.size):
                    ids_t, lab_t = cpx.share_batch(batch, cp, turn, device)
                    _set_grad_sync(model, enabled=is_last and turn == cp.size - 1)
                    autocast_cp = torch.autocast("cuda", dtype=autocast_dtype) if use_autocast else contextlib.nullcontext()
                    timer.compute_start()
                    with autocast_cp, nvtx_range("forward_backward_cp"):
                        part = cpx.forward_loss(model, ids_t, lab_t, cp, scale=1.0 / grad_accum)
                    timer.compute_end()
                    micro_losses.append(cpx.reduce_part(part, cp))
                continue

            # Gradient-sync toggle:
            #   False  → suppress all-reduce on this micro-step
            #   True   → allow all-reduce on the final micro-step
            # Dispatches to FSDP2's set_requires_gradient_sync,
            # DDP's require_backward_grad_sync, or no-op as appropriate.
            _set_grad_sync(model, enabled=is_last)

            autocast_ctx = (
                torch.autocast("cuda", dtype=autocast_dtype)
                if use_autocast
                else contextlib.nullcontext()
            )

            with autocast_ctx:
                if packed:
                    # Flatten to [1, B*S] and drop the mask: flash-attention only
                    # switches to per-example (varlen) attention from position_ids
                    # at batch size 1; otherwise packed examples attend to each
                    # other. attention_mask stays above for token counting only.
                    forward_kwargs = {
                        "input_ids": input_ids.reshape(1, -1),
                        "position_ids": batch["position_ids"].reshape(1, -1),
                        "labels": labels.reshape(1, -1),
                        "use_cache": False,
                    }
                else:
                    forward_kwargs = dict(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        use_cache=False,
                    )
                    if mm_collate is not None:
                        # pixel_values / image_grid_thw / pixel_values_videos / input_features ...
                        media_keys = [k for k in batch if k not in forward_kwargs]
                        forward_kwargs.update({k: batch[k] for k in media_keys})
                if profile.is_moe and profile.has_aux_loss:
                    forward_kwargs["output_router_logits"] = True

                # TEMPORARY diagnostic for the Qwen3-235B-A22B forward+backward
                # OOM (~78GB, invariant across world_size/expert-sharding/
                # seq_len -- see engineering report §7.3). Env-gated, no-op
                # unless BHASKERA_PROFILE_OOM=1; dumps an allocation-site
                # breakdown on OOM instead of just crashing. Safe to remove
                # once that issue is resolved.
                _profile_oom = os.environ.get("BHASKERA_PROFILE_OOM") == "1" and step == 0 and micro_step == 0
                if _profile_oom:
                    torch.cuda.memory._record_memory_history(max_entries=200_000)

                try:
                    timer.compute_start()
                    with nvtx_range("forward_loss"):
                        out       = model(**forward_kwargs)
                        main_loss = out.loss
                        aux_loss  = extract_aux_loss(out, profile)
                        z_loss    = (router_z_loss_from_output(out, profile)
                                     if z_loss_weight > 0 else None)

                        total_loss = main_loss
                        if aux_loss is not None:
                            total_loss = total_loss + aux_loss_weight * aux_loss
                        if z_loss is not None:
                            total_loss = total_loss + z_loss_weight * z_loss
                        total_loss = total_loss / grad_accum

                    with nvtx_range("backward"):   # DDP/FSDP gradient comms overlap here
                        total_loss.backward()
                    timer.compute_end()
                except torch.OutOfMemoryError:
                    if _profile_oom:
                        snap = torch.cuda.memory._snapshot()
                        path = f"/tmp/oom_snapshot_rank{dist.get_rank() if dist.is_initialized() else 0}.pickle"
                        with open(path, "wb") as f:
                            pickle.dump(snap, f)
                        _log_oom_breakdown(snap, path)
                    raise
                finally:
                    if _profile_oom:
                        torch.cuda.memory._record_memory_history(enabled=None)

            micro_losses.append(main_loss.detach())
            if aux_loss is not None:
                micro_aux_losses.append(aux_loss.detach())
            if z_loss is not None:
                micro_z_losses.append(z_loss.detach())

        # If loader exhausted mid-window, break the outer loop too
        if loader_iter is None:
            break

        # Ensure sync is re-enabled after the accumulation window in case
        # something above exited early (e.g. StopIteration on last micro-step).
        _set_grad_sync(model, enabled=True)

        # A full forward/backward window completed: startup is over even if
        # this step's grads turn out non-finite and the update is skipped.
        if startup_watchdog is not None:
            startup_watchdog.done()

        # ── Optimizer step ──────────────────────────────────────────
        # Use model.clip_grad_norm_ for FSDP2 if available (handles sharded grads).
        # DDP doesn't expose clip_grad_norm_; falls through to the manual clip.
        grad_clip = getattr(train_cfg, "grad_clip", None) or getattr(train_cfg, "max_grad_norm", 1.0)
        timer.optim_start()
        with nvtx_range("grad_clip"):
            if hasattr(model, "clip_grad_norm_"):
                grad_norm = model.clip_grad_norm_(grad_clip).item()
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    grad_clip,
                ).item()

        if not math.isfinite(grad_norm):
            grad_skip_count += 1
            max_skips = getattr(train_cfg, "max_grad_skip_steps", 100)
            logger.warning(
                f"[rank {rank}][epoch {epoch}][step {step}] "
                f"Non-finite grad_norm={grad_norm} — skipping optimizer step "
                f"({grad_skip_count}/{max_skips} consecutive skips)"
            )
            optimizer.zero_grad(set_to_none=True)
            if tracker:
                tracker.log({"train/non_finite_grad": 1.0}, step=step)
            if max_skips > 0 and grad_skip_count > max_skips:
                # Previously this field was parsed from config and never
                # consulted anywhere — a run could skip every single step
                # forever, burning the full node allocation while silently
                # training on nothing. max_grad_skip_steps now bounds how
                # many *consecutive* non-finite steps are tolerated before
                # surfacing loudly instead of quietly wasting the rest of
                # the wall-clock budget.
                raise RuntimeError(
                    f"[rank {rank}] {grad_skip_count} consecutive non-finite "
                    f"grad_norm steps, exceeding max_grad_skip_steps={max_skips}. "
                    "Training is not making progress — check for a bad LR, a "
                    "corrupt batch, or numerical instability before resuming."
                )
            continue
        grad_skip_count = 0  # any finite step resets the consecutive counter

        with nvtx_range("optimizer_step"):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        timer.optim_end()

        # ── Loss aggregation ────────────────────────────────────────
        with nvtx_range("loss_sync"):
            window_loss = torch.stack(micro_losses).mean().item()
            window_aux  = (
                torch.stack(micro_aux_losses).mean().item()
                if micro_aux_losses else 0.0
            )
        # After the .item() sync above; collective every straggler interval,
        # so every rank must call it.
        timing_metrics = timer.finish(step + 1)

        # Loss EMA + spike ratio
        if loss_ema is None:
            loss_ema = window_loss
        else:
            loss_ema = (1 - loss_ema_alpha) * loss_ema + loss_ema_alpha * window_loss
        loss_spike = (window_loss / loss_ema) if loss_ema > 0 else 1.0

        lr = scheduler.get_last_lr()[0]
        epoch_loss     += window_loss
        epoch_aux_loss += window_aux
        epoch_steps    += 1
        step           += 1
        startup_mark("first_step_done", rank)   # logs once, on the first completed step

        # ── Throughput ──────────────────────────────────────────────
        with nvtx_range("throughput_tracker"):
            throughput_metrics: dict[str, float] = {}
            if throughput is not None:
                throughput_metrics = throughput.step(
                    tokens_in_step=window_tokens,
                    samples_in_step=window_samples,
                    seq_len=window_seq_len,
                    processed_tokens_in_step=window_processed,
                )

        # ── Logging ────────────────────────────────────────────────
        with nvtx_range("metrics_logging"):
            mem_alloc, mem_res = peak_mem_gib(device)          # collective: every rank
            if rank == 0:
                msg = (
                    f"[epoch {epoch}][step {step}] loss={window_loss:.4f} "
                    f"lr={lr:.2e} grad_norm={grad_norm:.4f}"
                )
                if "throughput/tokens_per_sec" in throughput_metrics:
                    msg += f" tok/s={throughput_metrics['throughput/tokens_per_sec']:.0f}"
                if "throughput/mfu_pct" in throughput_metrics:
                    msg += f" MFU={throughput_metrics['throughput/mfu_pct']:.1f}%"
                if "throughput/hfu_pct" in throughput_metrics:
                    msg += f" HFU={throughput_metrics['throughput/hfu_pct']:.1f}%"
                if "throughput/padding_pct" in throughput_metrics:
                    msg += f" pad={throughput_metrics['throughput/padding_pct']:.0f}%"
                if "throughput/step_time_s" in throughput_metrics:
                    msg += f" step_s={throughput_metrics['throughput/step_time_s']:.2f}"
                if "throughput/mfu_step_pct" in throughput_metrics:
                    msg += f" MFU_step={throughput_metrics['throughput/mfu_step_pct']:.1f}%"
                msg += f" mem={mem_alloc:.1f}/{mem_res:.1f}GiB"
                if timing_metrics:
                    msg += (
                        f" | step={timing_metrics['time/step_s']:.2f}s"
                        f" data={timing_metrics['time/data_wait_s']:.2f}s"
                        f" fwd+bwd={timing_metrics['time/compute_s']:.2f}s"
                        f" opt={timing_metrics['time/optimizer_s']:.2f}s"
                    )
                    if "time/slowest_rank" in timing_metrics:
                        msg += (
                            f" slowest=r{int(timing_metrics['time/slowest_rank'])}"
                            f"({timing_metrics['time/step_max_s']:.2f}s"
                            f" vs med {timing_metrics['time/step_median_s']:.2f}s)"
                        )
                logger.info(msg)

                metrics: dict[str, float] = {
                    "loss":             window_loss,
                    "lr":               lr,
                    "grad_norm":        grad_norm,
                    "epoch":            float(epoch),
                    "loss_running_avg": loss_ema,
                    "loss_spike_ratio": loss_spike,
                }
                if profile.is_moe:
                    window_z = torch.stack(micro_z_losses).mean().item() if micro_z_losses else 0.0
                    metrics["aux_loss"]   = window_aux
                    metrics["z_loss"]     = window_z
                    metrics["total_loss"] = (window_loss + aux_loss_weight * window_aux
                                             + z_loss_weight * window_z)
                metrics.update(throughput_metrics)
                metrics.update(timing_metrics)

                if tracker:
                    if log_expert_util and step % expert_log_every == 0:
                        metrics.update(compute_expert_utilization(out, profile))
                    tracker.log(metrics, step=step)

        with nvtx_range("system_stats"):
            if tracker and sys_on and sys_every > 0 and step % sys_every == 0:
                sysm: dict[str, float] = {}
                sysm.update(system_stats(
                    gpu=bool(getattr(metrics_cfg, "gpu", True)) if metrics_cfg else True,
                    cpu=bool(getattr(metrics_cfg, "cpu", True)) if metrics_cfg else True,
                ))
                if cuda_every > 0 and step % cuda_every == 0:
                    if not metrics_cfg or getattr(metrics_cfg, "cuda_memory", True):
                        sysm.update(cuda_memory_stats(device))
                if sysm:
                    tracker.log(sysm, step=step)

        # GPU and host readings of every node, gathered to rank 0 (all ranks take part in the gather)
        with nvtx_range("node_stats"):
            if sys_on and node_every > 0 and step % node_every == 0:
                node_reports = gather_node_reports(
                    local_rank,
                    gpu=bool(getattr(metrics_cfg, "gpu", True)) if metrics_cfg else True,
                    cpu=bool(getattr(metrics_cfg, "cpu", True)) if metrics_cfg else True,
                )
                if node_reports and rank == 0:
                    node_metrics = flatten_node_reports(node_reports, node_per_max)
                    logger.info(node_summary_line(step, node_metrics))
                    if tracker:
                        tracker.log(node_metrics, step=step)

        # ── Periodic eval / MLPerf-style convergence early-stop ──────
        eval_steps = train_cfg.eval_steps
        if val_dataset is not None and eval_steps > 0 and step % eval_steps == 0:
            n_samples = int(getattr(cfg.logging, "mlflow_eval_samples", 0) or 0)
            sink: Optional[list] = [] if (rank == 0 and tracker and n_samples > 0) else None
            with phase_span(tracker, "evaluation", step=step, epoch=epoch) as span:
                eval_loss, eval_acc = _run_eval(
                    model=model, val_dataset=val_dataset, cfg=cfg,
                    device=device, autocast_dtype=autocast_dtype,
                    use_autocast=use_autocast, sample_sink=sink, sample_count=n_samples,
                )
                if eval_loss is not None:
                    span.set_outputs({"eval_loss": eval_loss, "eval_accuracy": eval_acc,
                                      "eval_perplexity": math.exp(min(eval_loss, 30.0))})
            if eval_loss is None:
                if rank == 0:
                    logger.warning(
                        f"[epoch {epoch}][step {step}] eval skipped: "
                        "no rank saw any validation batches"
                    )
            else:
                if rank == 0:
                    acc_txt = f" eval_acc={eval_acc:.4f}" if eval_acc is not None else ""
                    logger.info(f"[epoch {epoch}][step {step}] eval_loss={eval_loss:.4f}{acc_txt}")
                    if tracker:
                        tracker.log({"eval/loss": eval_loss, "eval/perplexity": math.exp(min(eval_loss, 30.0)),
                                     **({"eval/accuracy": eval_acc} if eval_acc is not None else {})},
                                    step=step)
                    if sink:
                        tokenizer = load_tokenizer(cfg)
                        if tokenizer is not None:
                            try:
                                tracker.log_eval_samples(render_rows(sink, tokenizer), step)
                            except Exception as e:
                                logger.warning(f"evaluation samples not stored: {e}")
                target = train_cfg.target_eval_loss
                if target is not None and eval_loss <= target:
                    stop_early = True
                    if rank == 0:
                        logger.info(
                            f"eval_loss {eval_loss:.4f} <= target_eval_loss {target} "
                            "— stopping early (convergence target reached)"
                        )

        if step_save_due(ckpt_cfg, step, train_cfg.max_steps) and not stop_early:
            with phase_span(tracker, "checkpoint", step=step, epoch=epoch):
                best_ckpts = save_and_prune(
                    model=model, optimizer=optimizer, step=step,
                    avg_loss=epoch_loss / max(1, epoch_steps), ckpt_cfg=ckpt_cfg,
                    rank=rank, best_ckpts=best_ckpts,
                )

    capture_end()   # close the Nsight Systems window if training ended early
    if epoch_steps == 0:
        return step, best_ckpts, stop_early, grad_skip_count

    avg_loss = epoch_loss / epoch_steps
    if rank == 0:
        epoch_msg     = f"[epoch {epoch}] avg_loss={avg_loss:.4f}"
        epoch_metrics = {"epoch_avg_loss": avg_loss, "epoch": epoch}
        if profile.is_moe:
            avg_aux = epoch_aux_loss / epoch_steps
            epoch_msg += f" avg_aux_loss={avg_aux:.4f}"
            epoch_metrics["epoch_avg_aux_loss"] = avg_aux
        logger.info(epoch_msg)
        if tracker:
            tracker.log(epoch_metrics, step=step)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if ckpt_cfg.enabled and (epoch + 1) % ckpt_cfg.save_interval == 0:
        with phase_span(tracker, "checkpoint", step=step, epoch=epoch):
            best_ckpts = save_and_prune(
                model=model, optimizer=optimizer, step=step,
                avg_loss=avg_loss, ckpt_cfg=ckpt_cfg,
                rank=rank, best_ckpts=best_ckpts,
            )

    return step, best_ckpts, stop_early, grad_skip_count
