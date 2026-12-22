"""
The training loop.

train() runs the epochs. One epoch is a series of optimizer steps, and each step is:

  1. run forward and backward on `grad_accum` batches (gradients add up),
  2. clip the gradients and take one optimizer step,
  3. log the loss, speed and memory,
  4. evaluate and save a checkpoint when they are due.

Every GPU (rank) runs this same code. Some lines are "collective": all ranks must reach them in the same order,
or the job hangs. Those lines are marked "every rank".
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import pickle
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from bhaskera.introspect import ModelProfile
from bhaskera.utils import ThroughputTracker, gpu_info
from bhaskera.utils.system_stats import system_stats, cuda_memory_stats
from bhaskera.utils.node_stats import (flatten as flatten_node_reports, gather_node_reports,
                                       summary_line as node_summary_line)
from bhaskera.utils.nvtx_prof import capture_end, capture_window, nvtx_range
from bhaskera.utils.startup_timer import mark as startup_mark
from bhaskera.utils.peak_mem import peak_mem_gib

from . import checkpointing as _ckpt
from .checkpointing import (build_resumed_scheduler, final_save_due, maybe_resume, requested_resume_step, save_and_prune,
                            step_save_due)
from .eval_metrics import token_accuracy_counts
from .eval_samples import capture_rows, load_tokenizer, render_rows
from bhaskera.utils.loggers.base import phase_span
from .moe import (RouterCapture, captured_aux_loss, captured_z_loss, compute_expert_utilization,
                  disable_builtin_aux_loss, extract_aux_loss, router_z_loss_from_output)
from .optim import build_optimizer
from .precision import resolve_autocast_dtype
from bhaskera.models.quantization import param_numel
from .step_timing import StepTimer

logger = logging.getLogger(__name__)

TOKEN_DTYPES = {"input_ids": torch.long, "attention_mask": torch.long, "labels": torch.long}   # int64: embeddings need it


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------

def _metric(metrics_cfg, name: str, default):
    """A value from the recipe's monitoring.metrics block, or the default when the block or the key is missing."""
    return getattr(metrics_cfg, name, default) if metrics_cfg else default


def _set_grad_sync(model: torch.nn.Module, enabled: bool) -> None:
    """Turn the gradient exchange between ranks on or off.

    With gradient accumulation, the ranks should exchange gradients once per optimizer step: on the last batch of
    the step, not on every batch. So this is called with enabled=False before the other batches.

    FSDP2: every sharded module has set_requires_gradient_sync() (found through any PEFT wrapper on top).
    DDP:   the require_backward_grad_sync flag, which DDP.no_sync() also uses. Not with static_graph=True,
           because DDP then fixes the exchange order after the first step and fails if it changes.
    Anything else (one GPU, CPU): nothing to do.
    """
    try:
        from torch.distributed._composable.fsdp import FSDPModule
    except ImportError:          # torch < 2.4 has no FSDP2
        FSDPModule = None
    if FSDPModule is not None:
        fsdp_modules = [m for m in model.modules() if isinstance(m, FSDPModule)]
        if fsdp_modules:
            for m in fsdp_modules:
                m.set_requires_gradient_sync(enabled, recurse=False)   # recurse=False: each module is in the list
            return
    if isinstance(model, DDP):
        if getattr(model, "_bhaskera_static_graph", False) or getattr(model, "static_graph", False):
            return
        model.require_backward_grad_sync = enabled


def _model_dim(model: torch.nn.Module, name: str) -> int:
    """num_hidden_layers or hidden_size from the Hugging Face config, looking through DDP/FSDP/PEFT wrappers."""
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
    """The function that turns multimodal rows into a batch (loads the images, video, audio), or None for text."""
    from bhaskera.data.multimodal import MultimodalCollator, is_multimodal_data
    if not is_multimodal_data(cfg):
        return None
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
        str(getattr(cfg.model, "dtype", "bfloat16")), torch.bfloat16)
    return MultimodalCollator(cfg, device, media_dtype=dtype)


def _autocast(on: bool, dtype):
    """Mixed precision for DDP. FSDP2 handles precision itself, so there `on` is False."""
    return torch.autocast("cuda", dtype=dtype) if on else contextlib.nullcontext()


# ---------------------------------------------------------------------------------------------------------------------
# How many parameters count for the FLOPs (and so MFU) estimate
# ---------------------------------------------------------------------------------------------------------------------

def _encoder_params(profile: ModelProfile) -> int:
    """Parameters of the vision and audio encoders of a multimodal model."""
    seen, n = set(), 0
    for enc in getattr(profile, "encoders", []) or []:
        for p in enc.tower.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                n += param_numel(p)
    return n


def _flops_params(model: torch.nn.Module, profile: ModelProfile, total_params: int) -> int:
    """The parameter count N in the "6 x N x tokens" FLOPs estimate.

    Dense model: every parameter works on every token, so N is all parameters.
    MoE model: only the chosen experts work on a token (top-k of them, plus shared experts), so only that share of
    the expert weights counts. Counting all of them made MFU about 10x too low on Qwen3-30B-A3B.
    Multimodal model: the encoders run once per picture or clip, not per token, so they are left out.
    When the routing shape is unknown, all parameters count (better than a guess).
    """
    if getattr(profile, "is_multimodal", False):
        total_params = max(1, total_params - _encoder_params(profile))

    stacked = int(getattr(profile, "stacked_expert_numel", 0) or 0)
    if profile.is_moe and stacked:
        # experts stored stacked (moe_experts.stack_experts_for_training): only top-k of them work on each token
        k, n = int(profile.experts_per_token), int(profile.num_experts)
        if k > 0 and n > 0:
            return max(1, total_params - stacked + stacked * min(k, n) // n)

    fused = getattr(profile, "fused_expert_modules", None) or []
    if profile.is_moe and fused and not profile.expert_modules:
        # fused experts: all experts are slices of one 3-D weight
        k, n = int(profile.experts_per_token), int(profile.num_experts)
        if k <= 0 or n <= 0:
            return total_params
        expert_params = sum(param_numel(p) for m in fused for p in m.parameters())
        return max(1, total_params - expert_params + expert_params * min(k, n) // n)

    if not profile.is_moe or not profile.expert_modules:
        return total_params

    num_experts = int(profile.num_experts)              # routed experts per layer
    active_routed = int(profile.experts_per_token)      # routed experts each token uses
    num_shared = max(0, int(profile.num_shared_experts))
    if num_experts <= 0 or active_routed <= 0:
        return total_params

    # profile.expert_modules lists routed and shared experts together, so both counts include the shared ones
    total_instances = num_experts + num_shared
    active_instances = min(active_routed, num_experts) + num_shared
    expert_params = sum(param_numel(p) for m in profile.expert_modules for p in m.parameters())
    if expert_params > total_params:      # a module counted twice: don't trust the number
        return total_params
    return total_params - expert_params + expert_params * active_instances // total_instances


# ---------------------------------------------------------------------------------------------------------------------
# train(): the whole run
# ---------------------------------------------------------------------------------------------------------------------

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
    """Run the training.

    model        the model, already wrapped for DDP or FSDP2
    dataset      this rank's share of the tokenized Ray Dataset
    cfg          the recipe (bhaskera.config.Config)
    profile      what introspection found out about the model (MoE, multimodal, ...)
    rank         this worker's number among all workers; local_rank: its GPU on this node
    tracker      where metrics go (MLflow and others), or None
    val_dataset  this rank's share of the validation data, or None (then there is no evaluation)
    """
    device = torch.device(f"cuda:{local_rank}")
    train_cfg = cfg.training
    ckpt_cfg = cfg.checkpoint
    if rank == 0:
        gpu = gpu_info.detect()
        if gpu is not None:
            link = gpu_info.nvlink_between_gpus()
            logger.info("GPU: %s%s", gpu.summary(), "" if link is None else ", NVLink between them" if link else ", PCIe between them (no NVLink)")
            for problem in gpu_info.check_supported(gpu):
                logger.warning("GPU: %s", problem)

    optimizer = build_optimizer(model, train_cfg, cfg.plugins.optimizers)
    from bhaskera.distributed.moe_routing import keep_frozen_routers_in_eval
    keep_frozen_routers_in_eval(model)        # before model.train(): some routers refuse training mode
    model.train()
    step = 0
    if ckpt_cfg.enabled:
        if startup_watchdog is not None:
            startup_watchdog.phase("resume checkpoint")
        step = maybe_resume(model, optimizer, ckpt_cfg.save_dir, requested_resume_step(ckpt_cfg))
        model.train()
    scheduler = build_resumed_scheduler(optimizer, train_cfg, step)   # after the resume, so it continues from `step`

    total_params = sum(param_numel(p) for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_for_flops = _flops_params(model, profile, total_params) or trainable_params
    throughput = _make_throughput_tracker(model, cfg, world_size, params_for_flops, trainable_params)
    if tracker:
        tracker.log({"model/total_params": float(total_params), "model/trainable_params": float(trainable_params),
                     "model/active_params": float(params_for_flops), "model/world_size": float(world_size)}, step=0)

    start_step = step
    # a resumed run continues in the epoch it stopped in and skips the batches that epoch already trained on
    start_epoch, resume_skip = 0, 0
    _ckpt.RUN_SHAPE.update(world_size=int(world_size), micro_batch=int(train_cfg.batch_size), grad_accum=int(train_cfg.grad_accum))
    if start_step and getattr(ckpt_cfg, "resume_skip_data", True):
        cursor = _ckpt.read_cursor(ckpt_cfg.save_dir, start_step)
        if cursor is not None:
            start_epoch, _ = cursor
            resume_skip, shape_warn = _ckpt.resume_plan(_ckpt.read_meta(ckpt_cfg.save_dir, start_step), int(world_size),
                                                        int(train_cfg.batch_size), int(train_cfg.grad_accum),
                                                        torch.cuda.get_device_name(device) if torch.cuda.is_available() else "")
            for w in shape_warn:
                if rank == 0:
                    logger.warning(f"resume: {w}")
        else:                                     # a checkpoint from before the cursor was saved: the old estimate
            resume_skip = start_step * train_cfg.grad_accum
    best_ckpts: list[tuple[float, str]] = []
    grad_skip_count = 0
    for epoch in range(start_epoch, train_cfg.num_epochs):
        step, best_ckpts, stop_early, grad_skip_count = _run_epoch(
            model=model, dataset=dataset, val_dataset=val_dataset, optimizer=optimizer, scheduler=scheduler,
            cfg=cfg, profile=profile, rank=rank, local_rank=local_rank, device=device, epoch=epoch, step=step,
            tracker=tracker, best_ckpts=best_ckpts, throughput=throughput, world_size=world_size,
            grad_skip_count=grad_skip_count, startup_watchdog=startup_watchdog,
            skip_batches=resume_skip if epoch == start_epoch else 0,
        )
        if step >= train_cfg.max_steps or stop_early:
            break

    if final_save_due(ckpt_cfg, step, start_step):      # the last step, when it was not saved already
        with phase_span(tracker, "checkpoint", step=step, epoch=-1):
            best_ckpts = save_and_prune(model=model, optimizer=optimizer, step=step, avg_loss=0.0, ckpt_cfg=ckpt_cfg,
                                        rank=rank, best_ckpts=best_ckpts)

    _publish_adapter(model, cfg, tracker, rank, step)
    if tracker:
        tracker.finish()
    # Give cached GPU memory back before Ray shuts the process group down: NCCL needs a little for that, and a GPU
    # whose cache still holds the training peak failed it with "Cuda failure 'out of memory'" after a finished run.
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if rank == 0:
        logger.info("Training complete.")


def _make_throughput_tracker(model, cfg, world_size, params_for_flops, trainable_params) -> Optional[ThroughputTracker]:
    """Counts tokens per second and MFU (monitoring.metrics.throughput, on by default)."""
    m = getattr(getattr(cfg, "monitoring", None), "metrics", None)
    if not bool(_metric(m, "throughput", True)):
        return None
    return ThroughputTracker(
        params_for_flops=params_for_flops,
        world_size=max(1, int(world_size)),
        peak_flops_per_gpu=gpu_info.peak_flops(_metric(m, "peak_tflops_per_gpu", None)),
        window=int(_metric(m, "throughput_window", 50)),
        warmup_steps=int(_metric(m, "throughput_warmup", 5)),
        trainable_params=trainable_params,
        num_layers=_model_dim(model, "num_hidden_layers"),
        hidden_size=_model_dim(model, "hidden_size"),
        recompute=_uses_activation_checkpointing(cfg),
    )


def _publish_adapter(model, cfg, tracker, rank: int, step: int) -> None:
    """When the recipe asks for it (logging.mlflow_log_adapter or mlflow_register_model): save the trained LoRA
    adapter in the standard PEFT format next to the checkpoints and attach it to the MLflow run.
    Every rank must call this (a sharded model is gathered first). A failure here never fails a finished run."""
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
            logger.info("adapter stored with the MLflow run" + (f", registered as version {version}" if version else ""))
    except Exception as e:
        logger.warning(f"adapter export failed (training itself finished): {e}")


# ---------------------------------------------------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class _Settings:
    """Everything one epoch reads from the recipe, read once at the start."""
    grad_accum: int
    max_steps: int
    grad_clip: float
    max_grad_skips: int
    eval_steps: int
    target_eval_loss: Optional[float]
    eval_samples: int
    autocast: bool                  # DDP on a GPU: run forward and backward in mixed precision
    autocast_dtype: torch.dtype
    packed: bool                    # rows hold several examples (data/packing.py) and carry position_ids
    multimodal: bool                # rows carry images, video or audio next to the text
    aux_loss_weight: float          # MoE: weight of the router balance loss
    z_loss_weight: float            # MoE: weight of the router z-loss (0 = off)
    log_experts_every: int          # MoE: log expert use every N steps (0 = off)
    metrics_cfg: object
    stats_on: bool
    system_every: int
    cuda_every: int
    node_every: int
    node_max: int

    @classmethod
    def read(cls, cfg, profile, device) -> "_Settings":
        t, moe = cfg.training, getattr(cfg, "moe", None)
        m = getattr(getattr(cfg, "monitoring", None), "metrics", None)
        log_experts = profile.is_moe and moe is not None and getattr(moe, "log_expert_utilization", True)
        return cls(
            grad_accum=t.grad_accum,
            max_steps=t.max_steps,
            grad_clip=getattr(t, "grad_clip", None) or getattr(t, "max_grad_norm", 1.0),
            max_grad_skips=getattr(t, "max_grad_skip_steps", 100),
            eval_steps=t.eval_steps,
            target_eval_loss=t.target_eval_loss,
            eval_samples=int(getattr(cfg.logging, "mlflow_eval_samples", 0) or 0),
            autocast=(t.distributed.strategy.lower() == "ddp" and device.type == "cuda"),
            autocast_dtype=resolve_autocast_dtype(cfg, profile),
            packed=bool(getattr(cfg.data, "runtime_packing", False)),
            multimodal=_multimodal_collator(cfg, device) is not None,
            aux_loss_weight=getattr(moe, "aux_loss_weight", 0.01) if moe else 0.01,
            z_loss_weight=float(getattr(moe, "router_z_loss_weight", 0.0) or 0.0) if moe else 0.0,
            log_experts_every=(getattr(moe, "log_every_n_steps", 10) if moe else 10) if log_experts else 0,
            metrics_cfg=m,
            stats_on=bool(_metric(m, "enabled", True)),
            system_every=_for_short_runs(int(_metric(m, "system_every_n_steps", 10)), t.max_steps),
            cuda_every=_for_short_runs(int(_metric(m, "cuda_every_n_steps", 10)), t.max_steps),
            node_every=int(_metric(m, "node_stats_every_n_steps", 10)),
            node_max=int(_metric(m, "node_stats_per_node_max", 16)),
        )


def _for_short_runs(every: int, max_steps: int, points: int = 20) -> int:
    """A short run still draws a curve: read CPU and GPU often enough for about 20 points.

    Runs of 20 x every steps or more keep the interval they were given. The node gather is left alone,
    because it makes every rank wait.
    """
    if every <= 0 or not max_steps or max_steps <= 0:
        return every
    return max(1, min(every, int(max_steps) // points))


@dataclass
class _Window:
    """What one optimizer step's batches produced."""
    losses: list = field(default_factory=list)        # the plain loss of each batch
    aux_losses: list = field(default_factory=list)    # MoE balance loss of each batch
    z_losses: list = field(default_factory=list)      # MoE z-loss of each batch
    tokens: int = 0              # real tokens (padding left out)
    processed: int = 0           # all positions, padding included
    samples: int = 0
    seq_len: int = 0
    last_output: object = None   # the model output of the last batch (MoE expert statistics read it)
    loss_sum: object = None      # summed cross-entropy over this rank's target tokens (a tensor), for the logged loss
    micro: int = 0               # micro-batches this step read
    targets: int = 0             # target tokens of the whole step, over every micro-batch on every rank
    skipped: bool = False        # no rank had a single target token: nothing to learn from, the step is not taken

    def step_loss(self) -> float:
        """The step's loss: mean cross-entropy over every target token of all its micro-batches on all ranks."""
        if self.loss_sum is None or self.targets <= 0:
            return self.mean(self.losses)
        t = self.loss_sum.detach().float().reshape(1)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(t)
        return t.item() / self.targets

    @staticmethod
    def mean(values) -> float:
        return torch.stack(values).mean().item() if values else 0.0


def _run_epoch(
    *, model, dataset, val_dataset, optimizer, scheduler, cfg, profile,
    rank, local_rank, device, epoch, step, tracker, best_ckpts,
    throughput: Optional[ThroughputTracker], world_size: int,
    grad_skip_count: int = 0,
    startup_watchdog=None,
    skip_batches: int = 0,
):
    """Train until max_steps, the data runs out, or the evaluation loss reaches its target.
    Returns (step, best_ckpts, stop_early, grad_skip_count)."""
    s = _Settings.read(cfg, profile, device)
    if profile.is_moe:
        _turn_off_builtin_aux_loss(model, s, rank)
    if startup_watchdog is not None:
        startup_watchdog.phase("first batch + first step")
    cp = _context_parallel_group(cfg, profile)

    batches = iter(_train_batches(dataset, cfg, rank, device, s.packed))
    _ckpt.DATA_CURSOR.update(epoch=epoch, batches=max(0, skip_batches))
    if skip_batches > 0:
        _skip_batches(batches, skip_batches, rank)

    loss_sum = aux_sum = 0.0     # over this epoch's steps
    steps_done = 0
    loss_avg = None              # running average of the loss, to spot spikes
    optimizer.zero_grad(set_to_none=True)
    if throughput is not None:
        throughput.reset_step_clock()
    timer = StepTimer(enabled=s.stats_on and bool(_metric(s.metrics_cfg, "step_timing", True)), device=device,
                      rank=rank, world_size=world_size,
                      straggler_every_n_steps=int(_metric(s.metrics_cfg, "straggler_every_n_steps", 10)))

    stop_early = False
    while step < s.max_steps and not stop_early:
        capture_window(step)          # Nsight Systems capture; does nothing unless BHASKERA_NSYS=1
        timer.start_window()

        # 1. forward and backward on grad_accum batches
        window = _forward_backward(model, batches, s, cp, timer, profile, step, device)
        if window is None:            # the data ran out: every rank has finished this epoch
            _ckpt.DATA_CURSOR.update(epoch=epoch + 1, batches=0)
            break
        _ckpt.DATA_CURSOR["batches"] += window.micro
        if window.skipped:            # not one target token on any rank: no gradient, no step
            logger.warning(f"[rank {rank}][epoch {epoch}][step {step}] no target token in this step's batches on any rank; skipped")
            continue
        _set_grad_sync(model, enabled=True)
        if startup_watchdog is not None:
            startup_watchdog.done()   # one full forward and backward ran: start-up is over

        # 2. clip the gradients and take the optimizer step (skip it when the gradients are inf or nan)
        timer.optim_start()
        grad_norm = _clip_gradients(model, s.grad_clip)                     # every rank
        if not math.isfinite(grad_norm):
            grad_skip_count += 1
            _skip_bad_step(optimizer, tracker, s, rank, epoch, step, grad_norm, grad_skip_count)
            continue
        grad_skip_count = 0
        with nvtx_range("optimizer_step"):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        timer.optim_end()

        # 3. log
        with nvtx_range("loss_sync"):
            loss, aux = window.step_loss(), _Window.mean(window.aux_losses)
        timing = timer.finish(step + 1)                                     # every rank
        loss_avg = loss if loss_avg is None else 0.95 * loss_avg + 0.05 * loss
        loss_sum, aux_sum, steps_done, step = loss_sum + loss, aux_sum + aux, steps_done + 1, step + 1
        startup_mark("first_step_done", rank)
        with nvtx_range("throughput_tracker"):
            speed = throughput.step(tokens_in_step=window.tokens, samples_in_step=window.samples,
                                    seq_len=window.seq_len, processed_tokens_in_step=window.processed) if throughput else {}
        with nvtx_range("metrics_logging"):
            mem = peak_mem_gib(device)                                      # every rank
            if rank == 0:
                _log_step(tracker, s, profile, epoch, step, loss, aux, loss_avg, scheduler.get_last_lr()[0],
                          grad_norm, speed, timing, mem, window)
        with nvtx_range("system_stats"):
            _log_system_stats(tracker, s, step, device)
        with nvtx_range("node_stats"):
            _log_node_stats(tracker, s, step, rank, local_rank)              # every rank

        # 4. evaluate and save, when due
        if val_dataset is not None and s.eval_steps > 0 and step % s.eval_steps == 0:
            stop_early = _evaluate(model, val_dataset, cfg, s, tracker, rank, epoch, step, device)   # every rank
        if step_save_due(cfg.checkpoint, step, s.max_steps) and not stop_early:
            with phase_span(tracker, "checkpoint", step=step, epoch=epoch):
                best_ckpts = save_and_prune(model=model, optimizer=optimizer, step=step,
                                            avg_loss=loss_sum / max(1, steps_done), ckpt_cfg=cfg.checkpoint,
                                            rank=rank, best_ckpts=best_ckpts)

    capture_end()
    if steps_done == 0:
        return step, best_ckpts, stop_early, grad_skip_count
    best_ckpts = _end_epoch(model, optimizer, cfg, tracker, profile, rank, epoch, step, best_ckpts,
                            avg_loss=loss_sum / steps_done, avg_aux=aux_sum / steps_done)
    return step, best_ckpts, stop_early, grad_skip_count


def _turn_off_builtin_aux_loss(model, s: _Settings, rank: int) -> None:
    """Hugging Face MoE models add their own balance loss into out.loss. We add it ourselves (with our weight), so
    theirs is set to 0; otherwise it would count twice."""
    n = disable_builtin_aux_loss(model)
    if n and rank == 0:
        logger.info(f"MoE: HF's built-in router_aux_loss_coef zeroed on {n} module(s); "
                    f"the loss adds moe.aux_loss_weight={s.aux_loss_weight} x aux "
                    f"and moe.router_z_loss_weight={s.z_loss_weight} x z-loss")


def _context_parallel_group(cfg, profile):
    """Context parallelism splits each sequence over a group of ranks (distributed/context_parallel.py). None if off."""
    size = int(getattr(cfg.training.distributed, "context_parallel", 1) or 1)
    if size <= 1:
        return None
    from bhaskera.distributed import context_parallel as cpx
    cpx.validate(cfg, profile)
    return cpx.make_cp_group(size)


def _train_batches(dataset, cfg, rank, device, packed: bool):
    """The training batches of this rank, shuffled locally. drop_last=True, so every batch has the same shape.
    Multimodal data has its own collate function, which loads the media in Ray's prefetch threads."""
    t = cfg.training
    shuffle = dict(local_shuffle_buffer_size=max(t.batch_size * cfg.data.local_shuffle_buffer_multiplier, 1000),
                   local_shuffle_seed=t.seed + rank)
    collate = _multimodal_collator(cfg, device)
    if collate is not None:
        return dataset.iter_torch_batches(
            batch_size=t.batch_size, drop_last=True, collate_fn=collate,
            prefetch_batches=max(1, int(getattr(cfg.data, "image_prefetch_batches", 2) or 2)), **shuffle)
    dtypes = dict(TOKEN_DTYPES, **({"position_ids": torch.long} if packed else {}))
    return dataset.iter_torch_batches(batch_size=t.batch_size, drop_last=True, dtypes=dtypes, device=device,
                                      prefetch_batches=cfg.data.prefetch_batches, **shuffle)


def _skip_batches(batches, count: int, rank: int) -> None:
    """A resumed run: pass over the batches the earlier steps already trained on."""
    skipped = 0
    while skipped < count and next(batches, None) is not None:
        skipped += 1
    if rank == 0:
        logger.info(f"Resume: skipped {skipped} batches that earlier steps already trained on")


def _rank_reduce(value: int, device, op) -> int:
    """value combined over every rank (a no-op in a single process)."""
    if not (dist.is_available() and dist.is_initialized()):
        return int(value)
    t = torch.tensor([int(value)], device=device, dtype=torch.long)
    dist.all_reduce(t, op=op)
    return int(t.item())


def _target_count(batch, s: _Settings) -> int:
    """Tokens the loss is computed on: labels that are not -100, after the one-token shift of causal LM training
    (taken over the same layout the model sees, so packed rows count as one long row)."""
    labels = batch.get("labels") if hasattr(batch, "get") else None
    if labels is None:
        return int(batch["attention_mask"].sum().item())
    if s.packed:
        labels = labels.reshape(1, -1)
    return int((labels[..., 1:] != -100).sum().item())


def _forward_backward(model, batches, s: _Settings, cp, timer, profile, step, device) -> Optional[_Window]:
    """Run forward and backward on the next grad_accum batches. The gradients add up in the model.

    Each step minimises the mean cross-entropy over every target token of all its micro-batches on all ranks: every
    micro-batch contributes its summed loss (mean x its target tokens) x world size / the step's global target count,
    and DDP / FSDP then average over ranks. A micro-batch with few answer tokens no longer counts as much as one with
    many. The last, shorter group of an epoch is trained on; every rank takes the same number of micro-batches.
    Returns None when the data has run out on some rank."""
    window = _Window()
    mbs = []
    for _ in range(s.grad_accum):
        try:
            with timer.data_wait(), nvtx_range("data_wait"):
                mbs.append(next(batches))
        except StopIteration:
            break
    take = _rank_reduce(len(mbs), device, dist.ReduceOp.MIN if dist.is_available() else None)
    mbs = mbs[:take]
    if not mbs:
        return None
    window.micro = len(mbs)
    world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    counts = [_target_count(b, s) for b in mbs] if cp is None else [0] * len(mbs)
    if cp is None:
        window.targets = _rank_reduce(sum(counts), device, dist.ReduceOp.SUM if dist.is_available() else None)
        if window.targets == 0:
            window.skipped = True
            return window
    scale = world / window.targets if window.targets else 0.0
    for micro_step, (batch, n_tgt) in enumerate(zip(mbs, counts)):
        ids = batch["input_ids"]
        window.tokens += int(batch["attention_mask"].sum().item())
        window.processed += int(ids.numel())
        window.samples += int(ids.size(0))
        window.seq_len = int(ids.size(1))
        last = micro_step == len(mbs) - 1

        if cp is not None:
            _forward_backward_cp(model, batch, cp, s, timer, last, window, device)
            continue

        _set_grad_sync(model, enabled=last)        # exchange gradients only on the last batch of the step
        cap = _router_capture(model, profile)
        with _autocast(s.autocast, s.autocast_dtype):
            inputs = _model_inputs(batch, s, profile, router_logits=cap is None)
            oom_debug = os.environ.get("BHASKERA_PROFILE_OOM") == "1" and step == 0 and micro_step == 0
            if oom_debug:
                torch.cuda.memory._record_memory_history(max_entries=200_000)
            try:
                timer.compute_start()
                with nvtx_range("forward_loss"):
                    heads = _fused_heads(model, profile)
                    if cap is not None:
                        cap.start()
                    try:
                        if heads:          # the LM head returns the mean loss in place of logits (models/fused_ce.py)
                            from bhaskera.models.fused_ce import labels_for
                            labels = inputs.pop("labels")
                            with labels_for(heads, labels):
                                out = model(**inputs)
                            mean_loss = out.logits
                        else:
                            out = model(**inputs)
                            mean_loss = out.loss
                    finally:
                        if cap is not None:
                            cap.stop()
                    aux, z, routers = _moe_losses(out, cap, batch, s, profile)
                    # mean_loss is the mean over this micro-batch's targets; x n_tgt gives their sum. A micro-batch with
                    # no target still runs backward (DDP / FSDP need every rank in the exchange) with a zero loss.
                    ce_sum = mean_loss * n_tgt if n_tgt else mean_loss.nan_to_num(0.0) * 0.0
                    total = ce_sum * scale
                    if aux is not None:
                        total = total + s.aux_loss_weight * aux / len(mbs)
                    if z is not None:
                        total = total + s.z_loss_weight * z / len(mbs)
                with nvtx_range("backward"):          # DDP/FSDP exchange gradients while this runs
                    total.backward()
                timer.compute_end()
            except torch.OutOfMemoryError:
                if oom_debug:
                    _dump_oom_snapshot()
                raise
            finally:
                if oom_debug:
                    torch.cuda.memory._record_memory_history(enabled=None)

        window.losses.append(mean_loss.detach())
        window.loss_sum = ce_sum.detach() if window.loss_sum is None else window.loss_sum + ce_sum.detach()
        if aux is not None:
            window.aux_losses.append(aux.detach())
        if z is not None:
            window.z_losses.append(z.detach())
        window.last_output = routers if routers is not None else out
    return window


def _fused_heads(model, profile) -> list:
    """The fused loss heads to arm for this forward (empty: the model computes its loss itself)."""
    if not getattr(profile, "fused_ce", False):
        return []
    from bhaskera.models.fused_ce import armed_heads
    return armed_heads(model)


def _router_capture(model, profile) -> Optional[RouterCapture]:
    """The router hooks of this model (installed on first use), or None when the model gives no router modules to
    hook, or a forward showed the hooks see nothing usable; then output_router_logits is used as before."""
    if not profile.is_moe:
        return None
    cap = getattr(model, "_bhaskera_router_capture", None)
    if cap is None:
        cap = RouterCapture(model, profile)
        model._bhaskera_router_capture = cap
        logger.info(f"MoE: router hooks on {len(cap.handles)} module(s)"
                    + ("" if cap.handles else "; using output_router_logits"))
    return cap if cap.active else None


def _moe_losses(out, cap: Optional[RouterCapture], batch, s: _Settings, profile):
    """The balance loss, the z-loss (None when off) and, for the expert statistics, the routers' logits."""
    if not profile.is_moe:
        return None, None, None
    if cap is None:
        return extract_aux_loss(out, profile), (router_z_loss_from_output(out, profile) if s.z_loss_weight > 0
                                                else None), None
    mask = batch.get("attention_mask") if hasattr(batch, "get") else None
    aux = next((v for a in ("aux_loss", "router_aux_loss", "moe_loss", "load_balancing_loss")
                if isinstance(v := getattr(out, a, None), torch.Tensor)), None)
    if aux is None:
        aux = captured_aux_loss(cap, profile, mask)
    z = captured_z_loss(cap, mask) if s.z_loss_weight > 0 else None
    if aux is None and not cap.records:
        cap.usable = False
        logger.warning("MoE: the router hooks recorded nothing; using output_router_logits from the next batch on")
    routers = SimpleNamespace(router_logits=[t.detach() for t in cap.full_logits()])
    cap.records = []
    return aux, z, routers


def _model_inputs(batch, s: _Settings, profile, router_logits: bool = True) -> dict:
    """The keyword arguments for model(...)."""
    if s.packed:
        # One row of length batch x seq and no attention mask: flash-attention keeps the packed examples apart
        # (from position_ids) only at batch size 1.
        inputs = {"input_ids": batch["input_ids"].reshape(1, -1), "position_ids": batch["position_ids"].reshape(1, -1),
                  "labels": batch["labels"].reshape(1, -1), "use_cache": False}
    elif s.multimodal:
        # the text, plus the media tensors (pixel_values, image_grid_thw, input_features, ...)
        inputs = dict(batch, use_cache=False)
    else:
        inputs = {k: batch[k] for k in TOKEN_DTYPES}
        inputs["use_cache"] = False
    if router_logits and profile.is_moe and profile.has_aux_loss:
        inputs["output_router_logits"] = True
    return inputs


def _forward_backward_cp(model, batch, cp, s: _Settings, timer, last: bool, window: _Window, device) -> None:
    """Context parallelism: the group takes turns on each member's batch, each rank holding a piece of the sequence."""
    from bhaskera.distributed import context_parallel as cpx
    for turn in range(cp.size):
        ids, labels = cpx.share_batch(batch, cp, turn, device)
        _set_grad_sync(model, enabled=last and turn == cp.size - 1)
        timer.compute_start()
        with _autocast(s.autocast, s.autocast_dtype), nvtx_range("forward_backward_cp"):
            part = cpx.forward_loss(model, ids, labels, cp, scale=1.0 / s.grad_accum)
        timer.compute_end()
        window.losses.append(cpx.reduce_part(part, cp))


def _clip_gradients(model, max_norm: float) -> float:
    """Clip the gradients to max_norm and return their norm before clipping. FSDP2 models have their own
    clip_grad_norm_ (the gradients are sharded); DDP models use the plain torch one."""
    with nvtx_range("grad_clip"):
        if hasattr(model, "clip_grad_norm_"):
            return _full_norm(model.clip_grad_norm_(max_norm))
        return _full_norm(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm))


def _full_norm(norm) -> float:
    """The norm as one number. Under FSDP2 on torch <= 2.9 clip_grad_norm_ returns a DTensor whose local value is only
    this rank's part (about sqrt(world size) too small); the clipping itself used the full norm, the log did not."""
    if hasattr(norm, "full_tensor"):
        norm = norm.full_tensor()
    return float(norm.item())


def _skip_bad_step(optimizer, tracker, s: _Settings, rank, epoch, step, grad_norm, skips: int) -> None:
    """The gradients are inf or nan: throw them away instead of stepping. Stop the run after too many in a row
    (training.max_grad_skip_steps), so a broken run does not use up its whole allocation learning nothing."""
    logger.warning(f"[rank {rank}][epoch {epoch}][step {step}] Non-finite grad_norm={grad_norm} — skipping optimizer step "
                   f"({skips}/{s.max_grad_skips} consecutive skips)")
    optimizer.zero_grad(set_to_none=True)
    if tracker:
        tracker.log({"train/non_finite_grad": 1.0}, step=step)
    if s.max_grad_skips > 0 and skips > s.max_grad_skips:
        raise RuntimeError(
            f"[rank {rank}] {skips} consecutive non-finite grad_norm steps, exceeding max_grad_skip_steps={s.max_grad_skips}. "
            "Training is not making progress — check for a bad LR, a corrupt batch, or numerical instability before resuming.")


def _log_step(tracker, s: _Settings, profile, epoch, step, loss, aux, loss_avg, lr, grad_norm, speed, timing, mem,
              window: _Window) -> None:
    """One line in the job log and one set of metrics for the tracker (rank 0 only)."""
    line = f"[epoch {epoch}][step {step}] loss={loss:.4f} lr={lr:.2e} grad_norm={grad_norm:.4f}"
    if profile.is_moe:
        line += f" aux={aux:.4f}"
    for key, label, fmt in (("tokens_per_sec", "tok/s", ".0f"), ("mfu_pct", "MFU", ".1f"), ("hfu_pct", "HFU", ".1f"),
                            ("padding_pct", "pad", ".0f"), ("step_time_s", "step_s", ".2f"),
                            ("mfu_step_pct", "MFU_step", ".1f")):
        value = speed.get("throughput/" + key)
        if value is not None:
            unit = "%" if key.endswith("pct") else ""
            line += f" {label}={value:{fmt}}{unit}"
    line += f" mem={mem[0]:.1f}/{mem[1]:.1f}GiB"
    if timing:
        line += (f" | step={timing['time/step_s']:.2f}s data={timing['time/data_wait_s']:.2f}s"
                 f" fwd+bwd={timing['time/compute_s']:.2f}s opt={timing['time/optimizer_s']:.2f}s")
        if "time/slowest_rank" in timing:
            line += (f" slowest=r{int(timing['time/slowest_rank'])}({timing['time/step_max_s']:.2f}s"
                     f" vs med {timing['time/step_median_s']:.2f}s)")
    logger.info(line)

    metrics = {"loss": loss, "lr": lr, "grad_norm": grad_norm, "epoch": float(epoch),
               "loss_running_avg": loss_avg, "loss_spike_ratio": loss / loss_avg if loss_avg > 0 else 1.0}
    if profile.is_moe:
        z = _Window.mean(window.z_losses)
        metrics.update(aux_loss=aux, z_loss=z, total_loss=loss + s.aux_loss_weight * aux + s.z_loss_weight * z)
    metrics.update(speed)
    metrics.update(timing)
    if tracker:
        if s.log_experts_every and step % s.log_experts_every == 0:
            metrics.update(compute_expert_utilization(window.last_output, profile))
        tracker.log(metrics, step=step)


def _log_system_stats(tracker, s: _Settings, step: int, device) -> None:
    """CPU, GPU and CUDA memory readings of this node, every system_every_n_steps steps."""
    if not (tracker and s.stats_on and s.system_every > 0 and step % s.system_every == 0):
        return
    m = s.metrics_cfg
    stats = dict(system_stats(gpu=bool(_metric(m, "gpu", True)), cpu=bool(_metric(m, "cpu", True))))
    if s.cuda_every > 0 and step % s.cuda_every == 0 and _metric(m, "cuda_memory", True):
        stats.update(cuda_memory_stats(device))
    if stats:
        tracker.log(stats, step=step)


def _log_node_stats(tracker, s: _Settings, step: int, rank: int, local_rank: int) -> None:
    """GPU and host readings of every node, gathered to rank 0. Every rank takes part in the gather."""
    if not (s.stats_on and s.node_every > 0 and step % s.node_every == 0):
        return
    m = s.metrics_cfg
    reports = gather_node_reports(local_rank, gpu=bool(_metric(m, "gpu", True)), cpu=bool(_metric(m, "cpu", True)))
    if reports and rank == 0:
        metrics = flatten_node_reports(reports, s.node_max)
        logger.info(node_summary_line(step, metrics))
        if tracker:
            tracker.log(metrics, step=step)


def _evaluate(model, val_dataset, cfg, s: _Settings, tracker, rank, epoch, step, device) -> bool:
    """Evaluate on the validation data and log the result. Returns True when the loss reached target_eval_loss,
    which stops the run (all ranks get the same loss, so all stop together)."""
    sink = [] if (rank == 0 and tracker and s.eval_samples > 0) else None     # a few answers to show in MLflow
    with phase_span(tracker, "evaluation", step=step, epoch=epoch) as span:
        eval_loss, eval_acc = _run_eval(model=model, val_dataset=val_dataset, cfg=cfg, device=device,
                                        autocast_dtype=s.autocast_dtype, use_autocast=s.autocast,
                                        sample_sink=sink, sample_count=s.eval_samples)
        if eval_loss is not None:
            span.set_outputs({"eval_loss": eval_loss, "eval_accuracy": eval_acc,
                              "eval_perplexity": math.exp(min(eval_loss, 30.0))})
    if eval_loss is None:
        if rank == 0:
            logger.warning(f"[epoch {epoch}][step {step}] eval skipped: no rank saw any validation batches")
        return False
    if rank == 0:
        acc_txt = f" eval_acc={eval_acc:.4f}" if eval_acc is not None else ""
        logger.info(f"[epoch {epoch}][step {step}] eval_loss={eval_loss:.4f}{acc_txt}")
        from bhaskera.utils import timeline
        timeline.mark("eval", f"step {step}: eval loss {eval_loss:.4f}{acc_txt.replace(' eval_acc=', ', accuracy ')}")
        if tracker:
            tracker.log({"eval/loss": eval_loss, "eval/perplexity": math.exp(min(eval_loss, 30.0)),
                         **({"eval/accuracy": eval_acc} if eval_acc is not None else {})}, step=step)
        if sink:
            tokenizer = load_tokenizer(cfg)
            if tokenizer is not None:
                try:
                    tracker.log_eval_samples(render_rows(sink, tokenizer), step)
                except Exception as e:
                    logger.warning(f"evaluation samples not stored: {e}")
    target = s.target_eval_loss
    if target is None or eval_loss > target:
        return False
    if rank == 0:
        logger.info(f"eval_loss {eval_loss:.4f} <= target_eval_loss {target} — stopping early (convergence target reached)")
    return True


def _end_epoch(model, optimizer, cfg, tracker, profile, rank, epoch, step, best_ckpts, avg_loss, avg_aux):
    """Log the epoch's average loss, wait for all ranks, and save when checkpoint.save_interval says so."""
    if rank == 0:
        line = f"[epoch {epoch}] avg_loss={avg_loss:.4f}"
        metrics = {"epoch_avg_loss": avg_loss, "epoch": epoch}
        if profile.is_moe:
            line += f" avg_aux_loss={avg_aux:.4f}"
            metrics["epoch_avg_aux_loss"] = avg_aux
        logger.info(line)
        if tracker:
            tracker.log(metrics, step=step)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    ckpt_cfg = cfg.checkpoint
    if ckpt_cfg.enabled and (epoch + 1) % ckpt_cfg.save_interval == 0:
        with phase_span(tracker, "checkpoint", step=step, epoch=epoch):
            best_ckpts = save_and_prune(model=model, optimizer=optimizer, step=step, avg_loss=avg_loss,
                                        ckpt_cfg=ckpt_cfg, rank=rank, best_ckpts=best_ckpts)
    return best_ckpts


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------

def _run_eval(
    *, model, val_dataset, cfg, device, autocast_dtype, use_autocast,
    sample_sink: Optional[list] = None, sample_count: int = 0,
) -> tuple[Optional[float], Optional[float]]:
    """One pass over this rank's validation data, without backward. Returns (loss, next-token accuracy).

    The loss is averaged over all ranks, so every rank gets the same number and they all make the same decision
    about stopping early (a different decision per rank would hang the next step).
    Returns (None, None) when no rank saw any batch: a loss of 0.0 would wrongly meet any target.
    Accuracy is None when the model returns no logits. training.eval_max_rows > 0 limits the rows (all ranks together).
    """
    t = cfg.training
    batch_size = t.eval_batch_size or t.batch_size
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    cap_rows = int(getattr(t, "eval_max_rows", 0) or 0)
    max_batches = -(-cap_rows // (world * batch_size)) if cap_rows > 0 else None     # rounded up

    was_training = model.training
    model.eval()
    collate = _multimodal_collator(cfg, device)
    if collate is not None:
        batches = val_dataset.iter_torch_batches(batch_size=batch_size, drop_last=False, collate_fn=collate)
    else:
        batches = val_dataset.iter_torch_batches(batch_size=batch_size, drop_last=False, dtypes=TOKEN_DTYPES, device=device)

    cp_size = int(getattr(t.distributed, "context_parallel", 1) or 1)
    if cp_size > 1:
        total_loss, n_batches = _eval_loss_cp(model, batches, cp_size, max_batches, device, use_autocast, autocast_dtype)
        correct = counted = 0
        has_logits = 0.0          # with context parallelism each rank has only a piece of the logits
    else:
        total_loss, n_batches, correct, counted, has_logits = _eval_pass(
            model, batches, collate is not None, max_batches, use_autocast, autocast_dtype, sample_sink, sample_count)
    if was_training:
        model.train()

    if dist.is_available() and dist.is_initialized():                 # add up over all ranks
        sums = torch.tensor([total_loss, float(n_batches), float(correct), float(counted)], device=device,
                            dtype=torch.float64)
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        flag = torch.tensor([has_logits], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        total_loss, n_batches, correct, counted = sums.tolist()
        has_logits = flag.item()
    if n_batches == 0:
        return None, None
    acc = correct / counted if has_logits and counted > 0 else None
    return total_loss / n_batches, acc


def _eval_pass(model, batches, multimodal, max_batches, use_autocast, autocast_dtype, sample_sink, sample_count):
    """Loss and accuracy counts over the batches. Returns (loss sum, batches, correct, counted, has_logits)."""
    total_loss, n_batches, correct, counted, has_logits = 0.0, 0, 0, 0, 1.0
    with torch.no_grad():
        for batch in batches:
            if max_batches is not None and n_batches >= max_batches:
                break
            with _autocast(use_autocast, autocast_dtype):
                inputs = batch if multimodal else {k: batch[k] for k in TOKEN_DTYPES}
                out = model(**inputs, use_cache=False)
            total_loss += out.loss.item()
            n_batches += 1
            logits = getattr(out, "logits", None)
            if logits is None:
                has_logits = 0.0
                continue
            if sample_sink is not None and len(sample_sink) < sample_count:
                sample_sink.extend(capture_rows(batch["input_ids"], batch["labels"], logits, sample_count - len(sample_sink)))
            c, k = token_accuracy_counts(logits, batch["labels"])
            correct, counted = correct + c, counted + k
    return total_loss, n_batches, correct, counted, has_logits


def _eval_loss_cp(model, batches, cp_size, max_batches, device, use_autocast, autocast_dtype):
    """Evaluation loss with context parallelism. The group takes turns on each member's batch, so every member
    must run the same number of batches: collect this rank's, agree on the smallest count, evaluate that many."""
    from bhaskera.distributed import context_parallel as cpx
    group = cpx.make_cp_group(cp_size)
    cached = []
    for batch in batches:
        cached.append({"input_ids": batch["input_ids"], "labels": batch["labels"]})
        if max_batches is not None and len(cached) >= max_batches:
            break
    count = torch.tensor([len(cached)], device=device, dtype=torch.int64)
    dist.all_reduce(count, op=dist.ReduceOp.MIN, group=group.group)
    total_loss, n = 0.0, 0
    with _autocast(use_autocast, autocast_dtype):
        for batch in cached[:int(count.item())]:
            total_loss += cpx.eval_loss(model, batch, group, device)
            n += 1
    return total_loss, n


# ---------------------------------------------------------------------------------------------------------------------
# Out-of-memory diagnosis (BHASKERA_PROFILE_OOM=1): which lines of code hold the memory
# ---------------------------------------------------------------------------------------------------------------------

def _dump_oom_snapshot() -> None:
    snap = torch.cuda.memory._snapshot()
    path = f"/tmp/oom_snapshot_rank{dist.get_rank() if dist.is_initialized() else 0}.pickle"
    with open(path, "wb") as f:
        pickle.dump(snap, f)
    _log_oom_breakdown(snap, path)


def _log_oom_breakdown(snapshot: dict, dump_path: str) -> None:
    """Add up the live memory blocks by the first ExaAI / transformers / peft line that allocated them, largest first."""
    by_site: dict = {}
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
            entry = by_site.setdefault(site, [0, 0])
            entry[0] += size
            entry[1] += 1
    logger.error(f"OOM allocation breakdown (snapshot: {dump_path}, total active: {total_active/1e9:.2f}GB):")
    for site, (size, count) in sorted(by_site.items(), key=lambda kv: -kv[1][0])[:25]:
        logger.error(f"  {size/1e9:7.3f}GB  ({count:5d} allocs)  {site}")
