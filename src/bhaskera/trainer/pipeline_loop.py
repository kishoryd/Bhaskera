"""
bhaskera.trainer.pipeline_loop
==============================
Training loop for strategy: pipeline (see distributed/pipeline.py for the why).

One optimizer step:
  1. Every rank pulls one batch from its Ray Data shard (all ranks keep pulling in lockstep,
     so the shared stream never stalls on a consumer that stopped reading); only the first
     stage's batch is used, and it is broadcast to the rest of its pipeline.
  2. The batch is cut into `microbatches` micro-batches of training.batch_size rows; each is
     flattened to one [1, rows*S] row with its position ids, as the DDP/FSDP loop does with
     runtime packing, so FlashAttention keeps packed examples apart.
  3. The pipeline schedule (1F1B by default) runs forward/backward; the last stage computes
     a fused LM-head + cross-entropy loss per micro-batch, divided by the micro-batch count.
  4. LoRA grads are averaged across pipeline copies, clipped by the norm over all stages,
     then the optimizer and scheduler step.

Logs the same line and metric names as trainer/loop.py. Periodic eval (training.eval_steps,
forward-only through the pipeline on the validation shard), checkpoint save and resume are
supported, and MoE models (Qwen3-MoE/Mixtral-style blocks) get the per-layer load-balancing loss. Resume restores the LoRA weights, optimizer and
step, and replays the recipe's learning-rate schedule up to it; the data stream restarts (it is shuffled, as in the other strategies).

Data note: every rank reads its own shard but only the first stage's is trained on, so an
epoch covers 1/stages of the dataset; set max_steps rather than num_epochs.
"""
from __future__ import annotations

import logging
import math
import os
import re
import shutil
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

from bhaskera.utils import gpu_info
from bhaskera.utils.loggers.base import phase_span
from bhaskera.trainer.eval_metrics import token_accuracy_from_hidden
from bhaskera.distributed.checkpoint import _cleanup_old_checkpoints, _set_aside_later, list_checkpoints
from bhaskera.distributed.pipeline import _DTYPES, PipelineInfo, Stage, canonical_name
from bhaskera.utils.throughput import ThroughputTracker
from bhaskera.utils.peak_mem import peak_mem_gib
from bhaskera.utils.node_stats import (flatten as flatten_node_reports, gather_node_reports,
                                       summary_line as node_summary_line)

from .checkpointing import build_resumed_scheduler, requested_resume_step, step_save_due
from .optim import build_optimizer

logger = logging.getLogger(__name__)

_SCHEDULES = {"1f1b": Schedule1F1B, "gpipe": ScheduleGPipe}


def positions_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """[rows, S] attention mask -> position ids that restart wherever the mask changes.

    FlashAttention keeps tokens apart when position ids restart, so real tokens never attend
    to padding, whichever side the data is padded on (Mistral's tokenizer pads on the left).
    Padding becomes a sequence of its own; its labels are -100, so it adds no loss. An
    all-ones mask gives plain 0..S-1, as before.
    """
    idx = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    change = torch.ones_like(mask, dtype=torch.bool)
    change[:, 1:] = mask[:, 1:] != mask[:, :-1]
    start = torch.where(change, idx, torch.zeros_like(idx)).cummax(dim=1).values
    return (idx - start).contiguous()


def _make_loss(stage: Stage, microbatches: int):
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        flce = LigerFusedLinearCrossEntropyLoss()
    except Exception:          # noqa: BLE001 -- fall back to materialized logits
        flce = None

    def loss_fn(h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Same convention as HF ForCausalLMLoss on the flattened [1, rows*S] micro-batch:
        # position t predicts label t+1, the last position has no target.
        h = h.reshape(-1, h.shape[-1])
        y = labels.reshape(-1)
        y = torch.cat([y[1:], y.new_full((1,), -100)])
        if flce is not None:
            loss = flce(stage.lm_head.weight, h, y)
        else:
            loss = F.cross_entropy(stage.lm_head(h).float(), y, ignore_index=-100)
        return loss / microbatches
    return loss_fn


def _save_lora(stage: Stage, info: PipelineInfo, save_dir: str, step: int, rank: int,
               optimizer=None, scheduler=None, keep_last_n: int = 0) -> None:
    """Copy 0 of every stage writes its LoRA tensors (under unsplit-model names) and, when
    given, its optimizer/scheduler state; rank 0 writes the .complete sentinel last (same
    convention as the FSDP/DDP checkpoints). Copies hold identical weights and optimizer
    state (gradients are averaged), so copy 0 speaks for all. Then rank 0 removes all but the newest
    keep_last_n checkpoints (0 keeps all)."""
    out = os.path.join(save_dir, f"step_{step}")
    if info.copy == 0:
        os.makedirs(out, exist_ok=True)
        sd = {canonical_name(n, info.layer_ids): p.detach().float().cpu()
              for n, p in stage.named_parameters() if p.requires_grad}
        torch.save(sd, os.path.join(out, f"lora_stage{info.stage}.pt"))
        if optimizer is not None:
            torch.save({"optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "step": step},
                       os.path.join(out, f"opt_stage{info.stage}.pt"))
    dist.barrier()
    if rank == 0:
        open(os.path.join(out, ".complete"), "w").close()
        logger.info(f"saved LoRA weights for {info.stages} stages to {out}")
        _cleanup_old_checkpoints(save_dir, keep_last_n)


def _publish_adapter(stage: Stage, info: PipelineInfo, cfg, tracker, step: int, rank: int) -> None:
    """The trained adapter as one PEFT folder, stored with the MLflow run. Every rank calls it: the first copy of each stage writes its
    part, rank 0 joins them. A failure here never fails a finished run."""
    log_cfg = cfg.logging
    if not (getattr(log_cfg, "mlflow_log_adapter", False) or getattr(log_cfg, "mlflow_register_model", None)):
        return
    out = os.path.join(cfg.checkpoint.save_dir, "adapter")
    parts = os.path.join(out, ".parts")
    try:
        if info.copy == 0:
            os.makedirs(parts, exist_ok=True)
            torch.save({canonical_name(n, info.layer_ids): p.detach().float().cpu() for n, p in stage.named_parameters() if p.requires_grad},
                       os.path.join(parts, f"lora_stage{info.stage}.pt"))
    except Exception as e:
        logger.warning(f"[rank {rank}] adapter export failed (training itself finished): {e}")
    dist.barrier()
    if rank != 0:
        return
    try:
        from bhaskera.launcher import export
        lora = {"r": cfg.lora.r, "alpha": cfg.lora.alpha, "dropout": cfg.lora.dropout}
        state = export.read_pipeline_lora(parts, stages=info.stages)
        export.write_adapter(export.to_peft_keys(state), out, cfg.model.name, lora, step)
        shutil.rmtree(parts, ignore_errors=True)
        if tracker is not None:
            tracker.log_adapter(out, register_as=getattr(log_cfg, "mlflow_register_model", None), tags={"base_model": cfg.model.name, "steps": step})
            logger.info("adapter stored with the MLflow run")
    except Exception as e:
        logger.warning(f"adapter export failed (training itself finished): {e}")


def _latest_checkpoint(save_dir: str) -> tuple[int, str] | None:
    if not os.path.isdir(save_dir):
        return None
    best = None
    for d in os.listdir(save_dir):
        m = re.fullmatch(r"step_(\d+)", d)
        if m and os.path.exists(os.path.join(save_dir, d, ".complete")):
            if best is None or int(m.group(1)) > best[0]:
                best = (int(m.group(1)), os.path.join(save_dir, d))
    return best


def _checkpoint_at(save_dir: str, step: int) -> tuple[int, str]:
    have = list_checkpoints(save_dir)
    if step not in have:
        raise FileNotFoundError(f"no checkpoint at step {step} in {save_dir}; the checkpoints there are at steps "
                                f"{', '.join(map(str, have)) or '(none)'}")
    return step, os.path.join(save_dir, f"step_{step}")


def _resume(stage: Stage, info: PipelineInfo, optimizer, save_dir: str,
            rank: int, device, wanted: int = 0) -> int:
    """Load the newest complete checkpoint, or the one at step ``wanted``, into every rank's stage. Returns its step (0 = none).
    Going back to an earlier step sets the later checkpoints aside, as the other methods do. The learning-rate schedule is not
    loaded: the caller builds it from the recipe, so a changed lr or max_steps counts.
    A checkpoint without optimizer state (older runs) restores the weights only."""
    found = _checkpoint_at(save_dir, wanted) if wanted else _latest_checkpoint(save_dir)
    if found is None:
        return 0
    step, path = found
    have_opt, err = False, ""
    try:
        sd = torch.load(os.path.join(path, f"lora_stage{info.stage}.pt"), map_location="cpu")
        params = {canonical_name(n, info.layer_ids): p
                  for n, p in stage.named_parameters() if p.requires_grad}
        if set(params) != set(sd):
            raise RuntimeError(f"{len(sd)} saved tensors vs {len(params)} in this stage; "
                               "same stages/model/LoRA settings needed")
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(sd[k].to(device=p.device, dtype=p.dtype))
        opt_path = os.path.join(path, f"opt_stage{info.stage}.pt")
        if os.path.exists(opt_path):
            st = torch.load(opt_path, map_location=device)
            optimizer.load_state_dict(st["optimizer"])
            have_opt = True
    except Exception as e:      # noqa: BLE001 -- agreed on below so no rank is left waiting
        err = f"{type(e).__name__}: {e}"
    bad = torch.tensor([1 if err else 0], device=device)
    dist.all_reduce(bad)        # every rank raises together instead of hanging the others
    if bad.item():
        raise RuntimeError(f"pipeline resume from {path} failed on {int(bad.item())} rank(s)"
                           + (f" (this rank: {err})" if err else ""))
    if not have_opt and rank == 0:
        logger.warning(f"pipeline resume: no optimizer state in {path}; weights only")
    if wanted:
        _set_aside_later(save_dir, step)
        dist.barrier()
    if rank == 0:
        logger.info(f"pipeline: resumed from {path} (step {step})")
    return step


@torch.no_grad()
def _run_eval_pipeline(stage: Stage, info: PipelineInfo, val_dataset, cfg, device, rank: int,
                       dtype: torch.dtype) -> tuple[float | None, float | None]:
    """Forward-only pass of up to eval_micro_batches micro-batches per pipeline copy.

    Micro-batches go through the stages one at a time (send/recv between neighbours): eval is
    short, so the pipeline bubble does not matter and no schedule/backward machinery is used.
    Every rank of a pipeline owns a validation shard, so the pipeline takes its micro-batches
    from its `stages` ranks in turn (the source broadcasts the batch; the first stage feeds
    it in), which covers the whole validation set. Every rank pulls from its own shard in
    lockstep, so no shard's stream is left unread. Returns the mean loss per micro-batch over
    all copies (same value on every rank), or None if nothing was evaluated, and the
    next-token accuracy over the same tokens.
    """
    rows_mb = int(cfg.training.batch_size)
    seq_len = int(cfg.data.seq_len)
    limit = int(cfg.training.distributed.pipeline.eval_micro_batches)
    base = info.stage0_rank
    prev_r = rank - 1 if not info.first else None
    next_r = rank + 1 if not info.last else None
    loss_fn = _make_loss(stage, 1)
    was_training = stage.training
    stage.eval()
    loader = iter(val_dataset.iter_torch_batches(
        batch_size=rows_mb, drop_last=True, device=device,
        dtypes={"input_ids": torch.long, "attention_mask": torch.long, "labels": torch.long}))
    # Ray's split reader waits for every rank, so each pulls its first batch up front.
    pending = next(loader, None)
    exhausted = [False] * info.stages
    total, n, j = 0.0, 0, 0
    correct = counted = 0
    while n < limit and not all(exhausted):
        src_stage, j = j % info.stages, j + 1
        if exhausted[src_stage]:
            continue
        src = base + src_stage
        batch, flag = None, torch.zeros(1, device=device, dtype=torch.long)
        if info.stage == src_stage and pending is not None:
            batch, pending = pending, None
            flag.fill_(1)
        dist.broadcast(flag, src=src, group=info.pp_group)
        if not flag.item():
            exhausted[src_stage] = True
            continue
        ids = torch.empty(rows_mb, seq_len, device=device, dtype=torch.long)
        lab, msk = torch.empty_like(ids), torch.ones_like(ids)
        if batch is not None:
            ids.copy_(batch["input_ids"]); lab.copy_(batch["labels"]); msk.copy_(batch["attention_mask"])
        for t in (ids, lab, msk):
            dist.broadcast(t, src=src, group=info.pp_group)
        pos_row = positions_from_mask(msk).reshape(1, -1)
        if info.first:
            x = ids
        else:
            x = torch.empty(1, rows_mb * seq_len, info.hidden_size, device=device, dtype=dtype)
            dist.recv(x, src=prev_r, group=info.pp_group)
        h = stage(x, pos_row)
        if info.last:
            total += float(loss_fn(h, lab))
            c, k = token_accuracy_from_hidden(h, stage.lm_head, lab, rows_mb)
            correct, counted = correct + c, counted + k
        else:
            dist.send(h.contiguous(), dst=next_r, group=info.pp_group)
        n += 1
        if batch is not None:
            pending = next(loader, None)
    stage.train(was_training)
    agg = torch.tensor([total, float(n) if info.last else 0.0, float(correct), float(counted)],
                       device=device, dtype=torch.float64)
    dist.all_reduce(agg)
    if agg[1].item() == 0:
        return None, None
    return float(agg[0] / agg[1]), (float(agg[2] / agg[3]) if agg[3].item() > 0 else None)


def _sync_lora_init(lora: list, info: PipelineInfo) -> None:
    """LoRA-A matrices start random, and each rank seeds differently: without this the pipeline
    copies would train different adapters while averaging their gradients."""
    if info.copies > 1:
        for p in lora:
            dist.broadcast(p.data, src=info.stage, group=info.dp_group)


def _check_pipeline_run(cfg, val_dataset, rank: int) -> None:
    """Warn about, or refuse, settings that do not work with the pipeline loop."""
    attn = cfg.model.attn_impl or "flash_attention_2"
    if attn != "flash_attention_2" and rank == 0:
        logger.warning("pipeline: padding is kept apart from real tokens through position ids, which "
                       "only flash_attention_2 honours; with another attention the padding is attended")
    if int(cfg.training.batch_size) > 1 and attn != "flash_attention_2":
        raise ValueError("pipeline with batch_size > 1 flattens each micro-batch into one row and "
                         "needs flash_attention_2 to keep its sequences apart")
    eval_steps = int(getattr(cfg.training, "eval_steps", 0) or 0)
    if eval_steps > 0 and val_dataset is None and rank == 0:
        logger.warning("pipeline: eval_steps set but data.val_tokenized_path is not; eval skipped")


def _average_lora_grads(lora: list, info: PipelineInfo, step: int, rank: int) -> None:
    """Give a zero gradient to LoRA tensors no token reached, then average the gradients over the pipeline copies."""
    unused = [p for p in lora if p.grad is None]
    if unused:     # e.g. MoE: LoRA weights on modules no token reached this step
        for p in unused:
            p.grad = torch.zeros_like(p)
        if step == 0:
            logger.warning(f"[rank {rank}] {len(unused)} of {len(lora)} LoRA tensors got no "
                           "gradient this step; treated as zero")
    if info.copies > 1:
        flat = torch._utils._flatten_dense_tensors([p.grad for p in lora])
        dist.all_reduce(flat, group=info.dp_group)
        flat /= info.copies
        for p, g in zip(lora, torch._utils._unflatten_dense_tensors(flat, [p.grad for p in lora])):
            p.grad.copy_(g)


def _clip_and_step(lora: list, optimizer, scheduler, grad_clip: float, info: PipelineInfo, step: int, rank: int) -> float:
    """Clip the gradient over all stages and step; a non-finite norm skips the update. Returns the gradient norm."""
    sq = torch.stack([p.grad.float().pow(2).sum() for p in lora]).sum()
    dist.all_reduce(sq, group=info.pp_group)
    grad_norm = float(sq.sqrt().item())
    if math.isfinite(grad_norm):
        if grad_norm > grad_clip:
            torch._foreach_mul_([p.grad for p in lora], grad_clip / (grad_norm + 1e-6))
        optimizer.step()
    elif rank == 0:
        logger.warning(f"[step {step}] non-finite grad norm; update skipped")
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return grad_norm


def _moe_aux_values(stage: Stage, info: PipelineInfo, microbatches: int):
    """The mean per-layer load-balancing and z losses over micro-batches, all stages and copies; (None, None) without MoE."""
    if not (info.is_moe and stage._aux is not None):
        return None, None
    aux = torch.stack([stage.aux_acc, stage.z_acc.to(stage.aux_acc.device)])
    stage.aux_acc.zero_()
    stage.z_acc.zero_()
    dist.all_reduce(aux, group=info.pp_group)
    dist.all_reduce(aux, group=info.dp_group)
    aux_val, z_val = (aux / (info.copies * microbatches * max(1, info.moe_layers))).tolist()
    return aux_val, z_val


def _log_step(tracker, epoch: int, step: int, loss_val: float, lr: float, grad_norm: float, tm: dict, aux_val, z_val,
              mem: tuple[float, float], t0: float, t1: float, t2: float) -> None:
    """The step line in the log, and the same numbers to the tracker (rank 0 only)."""
    mem_alloc, mem_res = mem
    msg = f"[epoch {epoch}][step {step}] loss={loss_val:.4f} lr={lr:.2e} grad_norm={grad_norm:.4f}"
    for key, label, fmt in (("throughput/tokens_per_sec", "tok/s", ".0f"),
                            ("throughput/mfu_pct", "MFU", ".1f"),
                            ("throughput/hfu_pct", "HFU", ".1f"),
                            ("throughput/padding_pct", "pad", ".0f"),
                            ("throughput/step_time_s", "step_s", ".2f"),
                            ("throughput/mfu_step_pct", "MFU_step", ".1f")):
        if key in tm:
            unit = "%" if label in ("MFU", "HFU", "pad", "MFU_step") else ""
            msg += f" {label}={tm[key]:{fmt}}{unit}"
    if aux_val is not None:
        msg += f" aux_loss={aux_val:.4f}"
        if z_val:
            msg += f" z_loss={z_val:.3f}"
    msg += f" mem={mem_alloc:.1f}/{mem_res:.1f}GiB"
    msg += f" | pipeline={t1 - t0:.2f}s dp_sync={t2 - t1:.2f}s"
    logger.info(msg)
    if tracker:
        tracker.log({"loss": loss_val, "lr": lr, "grad_norm": grad_norm, "epoch": float(epoch),
                     **({"aux_loss": aux_val, "z_loss": z_val} if aux_val is not None else {}),
                     "time/pipeline_s": t1 - t0, "time/dp_sync_s": t2 - t1,
                     "cuda/max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                     **tm}, step=step)


def _evaluate(stage: Stage, info: PipelineInfo, val_dataset, cfg, device, rank: int, act_dtype, tracker,
              epoch: int, step: int) -> None:
    """Run the validation pass and report it (rank 0 logs; every rank takes part in the pass)."""
    te = time.perf_counter()
    with phase_span(tracker if rank == 0 else None, "evaluation", step=step, epoch=epoch) as span:
        eval_loss, eval_acc = _run_eval_pipeline(stage, info, val_dataset, cfg, device, rank, act_dtype)
        if eval_loss is not None:
            span.set_outputs({"eval_loss": eval_loss, "eval_accuracy": eval_acc})
    if rank != 0:
        return
    if eval_loss is None:
        logger.warning(f"[epoch {epoch}][step {step}] eval skipped: no validation batches")
        return
    acc_txt = f" eval_acc={eval_acc:.4f}" if eval_acc is not None else ""
    logger.info(f"[epoch {epoch}][step {step}] eval_loss={eval_loss:.4f}{acc_txt} "
                f"({time.perf_counter() - te:.1f}s)")
    if tracker:
        tracker.log({"eval/loss": eval_loss, "eval/perplexity": math.exp(min(eval_loss, 30.0)),
                     **({"eval/accuracy": eval_acc} if eval_acc is not None else {})}, step=step)


def train_pipeline(*, stage: Stage, info: PipelineInfo, dataset, cfg, val_dataset=None, rank: int, local_rank: int,
                   tracker=None, world_size: int = 1, startup_watchdog=None) -> None:
    device = torch.device(f"cuda:{local_rank}")
    train_cfg, pcfg = cfg.training, cfg.training.distributed.pipeline
    m, rows_mb = int(pcfg.microbatches), int(train_cfg.batch_size)
    rows = m * rows_mb
    seq_len = int(cfg.data.seq_len)
    packed = bool(getattr(cfg.data, "runtime_packing", False))
    _check_pipeline_run(cfg, val_dataset, rank)
    eval_steps = int(getattr(train_cfg, "eval_steps", 0) or 0)
    act_dtype = _DTYPES.get(getattr(cfg.model, "dtype", "bfloat16"), torch.bfloat16)

    optimizer = build_optimizer(stage, train_cfg, cfg.plugins.optimizers)
    lora = [p for p in stage.parameters() if p.requires_grad]
    _sync_lora_init(lora, info)
    n_train = torch.tensor(sum(p.numel() for p in lora), device=device)
    dist.all_reduce(n_train, group=info.pp_group)

    metrics_cfg = getattr(getattr(cfg, "monitoring", None), "metrics", None)
    node_every = int(getattr(metrics_cfg, "node_stats_every_n_steps", 10)) if metrics_cfg else 10
    node_per_max = int(getattr(metrics_cfg, "node_stats_per_node_max", 16)) if metrics_cfg else 16
    throughput = ThroughputTracker(
        params_for_flops=info.flops_params or info.total_params,
        world_size=world_size,
        peak_flops_per_gpu=gpu_info.peak_flops(getattr(metrics_cfg, "peak_tflops_per_gpu", None)),
        window=int(getattr(metrics_cfg, "throughput_window", 50)),
        warmup_steps=int(getattr(metrics_cfg, "throughput_warmup", 5)),
        trainable_params=int(n_train.item()),
        num_layers=info.num_layers,
        hidden_size=info.hidden_size,
        recompute=bool(pcfg.activation_checkpointing),
    )

    pstage = PipelineStage(stage, stage_index=info.stage, num_stages=info.stages,
                           device=device, group=info.pp_group)
    if pcfg.schedule not in _SCHEDULES:
        raise ValueError(f"pipeline.schedule={pcfg.schedule!r}; supported: {sorted(_SCHEDULES)}")
    sched = _SCHEDULES[pcfg.schedule](pstage, n_microbatches=m, loss_fn=_make_loss(stage, m))

    dtypes = {"input_ids": torch.long, "attention_mask": torch.long, "labels": torch.long,
              **({"position_ids": torch.long} if packed else {})}
    grad_clip = getattr(train_cfg, "grad_clip", None) or getattr(train_cfg, "max_grad_norm", 1.0)
    ckpt = cfg.checkpoint
    step, epoch = 0, 0
    if ckpt.enabled:
        step = _resume(stage, info, optimizer, ckpt.save_dir, rank, device, requested_resume_step(ckpt))
    start_step = step
    scheduler = build_resumed_scheduler(optimizer, train_cfg, step)
    if startup_watchdog is not None:
        startup_watchdog.phase("first batch + first step")
    throughput.reset_step_clock()

    while step < train_cfg.max_steps:
        loader = dataset.iter_torch_batches(
            batch_size=rows, drop_last=True, dtypes=dtypes, device=device,
            prefetch_batches=cfg.data.prefetch_batches,
            local_shuffle_buffer_size=max(rows * cfg.data.local_shuffle_buffer_multiplier, 1000),
            local_shuffle_seed=train_cfg.seed + rank,
        )
        for batch in loader:
            t0 = time.perf_counter()
            # 1. the first stage's batch is the pipeline's batch
            ids, labels = batch["input_ids"].contiguous(), batch["labels"].contiguous()
            if packed:
                pos = batch["position_ids"].contiguous()
            else:
                pos = positions_from_mask(batch["attention_mask"])
            amask = batch["attention_mask"].contiguous()
            mask_tokens = amask.sum().to(torch.long).reshape(1)
            for t in (ids, labels, pos, amask, mask_tokens):
                dist.broadcast(t, src=info.stage0_rank, group=info.pp_group)
            # 2. per-micro-batch positions (and padding masks, for the MoE aux loss) for every
            #    stage, flattened like the packed DDP path
            stage.set_positions([c.reshape(1, -1) for c in pos.chunk(m)],
                                [c.reshape(1, -1) for c in amask.chunk(m)])
            # 3. pipeline forward/backward
            losses: list = []
            if info.first:
                sched.step(ids)
            elif info.last:
                sched.step(target=labels, losses=losses)
            else:
                sched.step()
            t1 = time.perf_counter()
            # 4. average LoRA grads across copies, clip over all stages, step
            _average_lora_grads(lora, info, step, rank)
            t2 = time.perf_counter()
            grad_norm = _clip_and_step(lora, optimizer, scheduler, grad_clip, info, step, rank)

            loss = torch.tensor(sum(float(v) for v in losses) if info.last else 0.0, device=device)
            dist.all_reduce(loss, group=info.pp_group)
            dist.all_reduce(loss, group=info.dp_group)
            loss_val = loss.item() / info.copies
            aux_val, z_val = _moe_aux_values(stage, info, m)
            step += 1
            # Throughput counts per GPU: a pipeline's tokens are shared by its `stages` GPUs.
            tm = throughput.step(
                tokens_in_step=float(mask_tokens.item()) / info.stages,
                samples_in_step=rows / info.stages,
                seq_len=seq_len,
                processed_tokens_in_step=rows * seq_len / info.stages,
            )
            if startup_watchdog is not None and step == 1:
                startup_watchdog.done()
            mem = peak_mem_gib(device)          # collective: every rank (max over all stages)
            if rank == 0:
                _log_step(tracker, epoch, step, loss_val, scheduler.get_last_lr()[0], grad_norm, tm, aux_val, z_val,
                          mem, t0, t1, t2)
            # GPU and host readings of every node, gathered to rank 0 (all ranks take part in the gather)
            if node_every > 0 and step % node_every == 0:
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
            if val_dataset is not None and eval_steps > 0 and step % eval_steps == 0:
                _evaluate(stage, info, val_dataset, cfg, device, rank, act_dtype, tracker, epoch, step)
                throughput.reset_step_clock()
            if step_save_due(ckpt, step, train_cfg.max_steps):
                with phase_span(tracker if rank == 0 else None, "checkpoint", step=step):
                    _save_lora(stage, info, ckpt.save_dir, step, rank, optimizer, scheduler, ckpt.keep_last_n)
                throughput.reset_step_clock()
            if step >= train_cfg.max_steps:
                break
        epoch += 1
    if ckpt.enabled and step > start_step:
        with phase_span(tracker if rank == 0 else None, "checkpoint", step=step):
            _save_lora(stage, info, ckpt.save_dir, step, rank, optimizer, scheduler, ckpt.keep_last_n)
    _publish_adapter(stage, info, cfg, tracker, step, rank)
    dist.barrier()
