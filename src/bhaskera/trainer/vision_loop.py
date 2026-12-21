"""Image classifiers: fine-tune a Hugging Face image classifier (ViT, DeiT, BEiT, DINOv2, ...) on labelled pictures.

Chosen with ``model.kind: image_classifier`` (alias ``vit``). The rows (picture path, label id) come through Ray like the text
data; each worker opens its own pictures in a background thread with the model's image processor, so the GPU does not wait.

Strategies: ``ddp`` (a full copy per GPU, bf16 autocast), ``fsdp`` (FSDP2, every encoder block sharded over all GPUs) and HSDP
(``fsdp.sharding_strategy: HYBRID_SHARD``: sharded inside a group, copied between groups). LoRA (``lora.enabled``) trains low-rank
add-ons on the attention projections and the new classifier head. The step line has the same fields as the text loop, so the
same tools read it: images/s, patch tokens/s, MFU, step time and peak memory.
"""
from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch
import torch.distributed as dist

from bhaskera.data import images as imgdata

logger = logging.getLogger(__name__)

PEAK_FLOPS = None             # bf16 peak of the GPU in use, found on first use; only for the MFU figure


def _peak_flops() -> float:
    global PEAK_FLOPS
    if PEAK_FLOPS is None:
        from bhaskera.utils import gpu_info
        PEAK_FLOPS = gpu_info.peak_flops()
    return PEAK_FLOPS
LORA_TARGETS = ["query", "value", "q_proj", "v_proj", "qkv"]
UNUSED_IN_CLASSIFICATION = ("mask_token",)


def check_settings(cfg) -> list[str]:
    """Settings an image classifier cannot use, in plain words (empty when all is well)."""
    problems = []
    strategy = str(cfg.training.distributed.strategy).lower()
    if strategy not in ("ddp", "fsdp"):
        problems.append(f"training.distributed.strategy {strategy} is not available for image classifiers: use ddp or fsdp (HSDP is fsdp with HYBRID_SHARD)")
    if str(getattr(cfg.model, "quantization", "none")).lower() != "none":
        problems.append("model.quantization (QLoRA) is for language models; image classifiers train in bf16")
    if int(getattr(cfg.training.distributed, "context_parallel", 1) or 1) > 1 or int(getattr(cfg.training.distributed, "expert_parallel", 1) or 1) > 1:
        problems.append("context and expert parallelism are for language models; use ddp or fsdp")
    if not getattr(cfg.data, "train_path", None):
        problems.append("data.train_path is not set: a JSONL file of pictures and labels, or a folder with one sub-folder per class")
    return problems


# ── model ────────────────────────────────────────────────────────────────────

def build_classifier(cfg, names: list[str]):
    """The pretrained model with a new head for these classes (fp32 weights; bf16 compute)."""
    from transformers import AutoModelForImageClassification
    kw = dict(num_labels=len(names), id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
              ignore_mismatched_sizes=True, torch_dtype=torch.float32, trust_remote_code=bool(cfg.model.trust_remote_code))
    try:
        model = AutoModelForImageClassification.from_pretrained(cfg.model.name, attn_implementation=cfg.model.attn_impl or "sdpa", **kw)
    except (ValueError, ImportError):          # a model without SDPA support
        model = AutoModelForImageClassification.from_pretrained(cfg.model.name, **kw)
    if cfg.lora.enabled:
        from peft import LoraConfig, get_peft_model
        targets = [t for t in (cfg.lora.target_modules or []) if t != "auto"]
        if not targets:
            have = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
            targets = [t for t in LORA_TARGETS if t in have] or ["query", "value"]
        head = [n for n in ("classifier", "head", "fc") if hasattr(model, n)]
        model = get_peft_model(model, LoraConfig(r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
                                                 target_modules=targets, modules_to_save=head))
    # Parameters a classifier never uses (DINOv2's mask_token is for masked-image pretraining) get no gradient, and DDP stops at the second
    # step when a trained parameter has none: freeze them.
    for n, p in model.named_parameters():
        if n.rsplit(".", 1)[-1] in UNUSED_IN_CLASSIFICATION:
            p.requires_grad_(False)
    if _activation_checkpointing(cfg) and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except (ValueError, TypeError):
            logger.warning("this model does not support activation checkpointing; training without it")
    return model


def _activation_checkpointing(cfg) -> bool:
    d = cfg.training.distributed
    sub = d.fsdp if str(d.strategy).lower() == "fsdp" else getattr(d, "ddp", None)
    return bool(getattr(sub, "activation_checkpointing", False))


def blocks(model) -> list:
    """The repeated encoder blocks (the longest ModuleList): the units FSDP shards one by one."""
    best = None
    for _, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) > 1 and (best is None or len(m) > len(best)):
            best = m
    return list(best) if best is not None else []


def tokens_per_image(model) -> int:
    """Patches per picture plus the class token: the 'tokens' of the throughput and MFU figures."""
    c = getattr(model, "config", None)
    c = getattr(c, "vision_config", c)
    size, patch = getattr(c, "image_size", 224), getattr(c, "patch_size", 16)
    size = size if isinstance(size, int) else size[0]
    patch = patch if isinstance(patch, int) else patch[0]
    return (size // max(1, patch)) ** 2 + 1


def wrap(model, cfg, local_rank: int):
    device = torch.device("cuda", local_rank)
    model.to(device)
    strategy = str(cfg.training.distributed.strategy).lower()
    if strategy == "ddp" or not dist.is_initialized() or dist.get_world_size() == 1:
        if dist.is_initialized() and dist.get_world_size() > 1:
            from torch.nn.parallel import DistributedDataParallel as DDP
            return DDP(model, device_ids=[local_rank], find_unused_parameters=False), "ddp"
        return model, "single"
    from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
    from bhaskera.distributed.fsdp import _build_device_mesh
    mesh = _build_device_mesh(cfg.training.distributed.fsdp)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for b in blocks(model):
        fully_shard(b, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    return model, ("hsdp" if mesh is not None else "fsdp")


# ── data ─────────────────────────────────────────────────────────────────────

class Feed:
    """Ready (pixel_values, labels) batches on the GPU, made in a background thread; loops over the data as often as needed."""

    def __init__(self, dataset, processor, batch_size: int, device, seed: int, workers: int = 8, depth: int = 3):
        self.ds, self.proc, self.bs, self.device, self.seed = dataset, processor, batch_size, device, seed
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))
        self.q: "queue.Queue" = queue.Queue(maxsize=depth)
        self.epoch = 0
        self.err: Optional[BaseException] = None
        threading.Thread(target=self._fill, daemon=True, name="picture-feed").start()

    def _batches(self):
        while True:
            n = 0
            for b in self.ds.iter_batches(batch_size=self.bs, batch_format="numpy", drop_last=True, prefetch_batches=2,
                                          local_shuffle_buffer_size=max(self.bs * 8, 256), local_shuffle_seed=self.seed + self.epoch):
                n += 1
                yield b
            if n == 0:
                raise imgdata.ImageDataError(f"this GPU got no full batch of {self.bs} pictures: use more pictures, a smaller batch_size or fewer GPUs")
            self.epoch += 1

    def _fill(self):
        try:
            for b in self._batches():
                pics = list(self.pool.map(imgdata.load_picture, [str(p) for p in b["image"]]))
                px = self.proc(images=pics, return_tensors="pt")["pixel_values"].pin_memory()
                y = torch.as_tensor(b["label"], dtype=torch.long).pin_memory()
                self.q.put((px, y))
        except BaseException as e:                       # handed to the training thread
            self.err = e
            self.q.put(None)

    def next(self):
        item = self.q.get()
        if item is None:
            raise self.err or RuntimeError("the picture feed stopped")
        px, y = item
        return px.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)


def _processor(cfg):
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(cfg.model.name, trust_remote_code=bool(cfg.model.trust_remote_code))


# ── training ─────────────────────────────────────────────────────────────────

def _all_sum(values: list[float], device) -> list[float]:
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(t)
    return t.tolist()


def evaluate(model, dataset, processor, cfg, device, mode: str) -> dict:
    """Loss and accuracy over this worker's share of the validation pictures, summed over all workers."""
    model.eval()
    loss_sum = correct = seen = 0.0
    pool = ThreadPoolExecutor(max_workers=8)
    with torch.no_grad():
        for b in dataset.iter_batches(batch_size=cfg.training.batch_size, batch_format="numpy", drop_last=False):
            pics = list(pool.map(imgdata.load_picture, [str(p) for p in b["image"]]))
            px = processor(images=pics, return_tensors="pt")["pixel_values"].to(device)
            y = torch.as_tensor(b["label"], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode in ("ddp", "single")):
                out = model(pixel_values=px, labels=y)
            loss_sum += float(out.loss) * len(y)
            correct += float((out.logits.argmax(-1) == y).sum())
            seen += len(y)
    pool.shutdown(wait=False)
    model.train()
    loss_sum, correct, seen = _all_sum([loss_sum, correct, seen], device)
    return {"eval_loss": loss_sum / seen, "eval_accuracy": correct / seen, "eval_pictures": int(seen)} if seen else {}


def _save(model, cfg, processor, names, mode: str, rank: int, step: int) -> Optional[str]:
    """The trained model (or LoRA add-on) and its processor, as a Hugging Face folder: <save_dir>/final."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    inner = model.module if mode == "ddp" else model
    sd = get_model_state_dict(inner, options=StateDictOptions(full_state_dict=True, cpu_offload=True)) if mode != "single" else inner.state_dict()
    out = os.path.join(cfg.checkpoint.save_dir, "final")
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        inner.save_pretrained(out, state_dict=sd, safe_serialization=True)
        processor.save_pretrained(out)
        with open(os.path.join(out, "classes.txt"), "w") as f:
            f.write("\n".join(names) + "\n")
        logger.info(f"saved the trained classifier at step {step} to {out}")
    if dist.is_initialized():
        dist.barrier()
    return out


def _train_micro_batches(model, feed, mode: str, accum: int):
    """Forward and backward over `accum` batches. Returns this rank's summed loss, correct predictions and picture count."""
    loss_sum = correct = seen = 0.0
    for micro in range(accum):
        px, y = feed.next()
        sync = micro == accum - 1
        if mode == "ddp":
            ctx = contextlib.nullcontext() if sync else model.no_sync()
        else:
            ctx = contextlib.nullcontext()
            if mode in ("fsdp", "hsdp"):
                model.set_requires_gradient_sync(sync)
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode in ("ddp", "single")):
            out = model(pixel_values=px, labels=y)
            loss = out.loss / accum
        loss.backward()
        loss_sum += float(out.loss.detach()) * len(y)
        correct += float((out.logits.detach().argmax(-1) == y).sum())
        seen += len(y)
    return loss_sum, correct, seen


def _step_metrics(loss_sum, correct, seen, dt, tpi, flops_per_token, world_size, device, scheduler) -> tuple[dict, float]:
    """The numbers of one step (summed over all ranks), and the peak reserved memory in GiB."""
    ips = seen / dt
    tps = ips * tpi
    mfu = 100.0 * flops_per_token * tps / (world_size * _peak_flops())
    mem = torch.cuda.max_memory_allocated(device) / 2**30
    mem_res = torch.cuda.max_memory_reserved(device) / 2**30
    metrics = {"loss": loss_sum / seen, "train_accuracy": correct / seen, "throughput/images_per_s": ips, "throughput/tokens_per_s": tps,
               "throughput/mfu": mfu, "perf/step_s": dt, "lr": scheduler.get_last_lr()[0], "memory/peak_gib": mem}
    return metrics, mem_res


def train_vision(*, cfg, dataset, val_dataset, rank: int, local_rank: int, world_size: int, tracker=None, startup_watchdog=None) -> dict:
    from bhaskera.trainer.optim import build_optimizer, build_scheduler
    problems = check_settings(cfg)
    if problems:
        raise ValueError("; ".join(problems))
    names = list(cfg.data.class_names)
    device = torch.device("cuda", local_rank)
    if startup_watchdog is not None:
        startup_watchdog.phase("build_model")
    model = build_classifier(cfg, names)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tpi = tokens_per_image(model)
    processor = _processor(cfg)
    if startup_watchdog is not None:
        startup_watchdog.phase("wrap_model")
    model, mode = wrap(model, cfg, local_rank)
    if rank == 0:
        logger.info(f"image classifier {os.path.basename(str(cfg.model.name).rstrip('/'))}: {total/1e6:.1f}M parameters, "
                    f"{trainable/1e6:.2f}M trained, {len(names)} classes, {tpi} tokens per picture, {mode} on {world_size} GPU(s)")
    t = cfg.training
    optimizer = build_optimizer(model, t, cfg.plugins.optimizers)
    scheduler = build_scheduler(optimizer, t)
    feed = Feed(dataset, processor, t.batch_size, device, seed=int(t.seed) + rank, workers=int(getattr(cfg.data, "image_workers", 8) or 8))
    accum = max(1, int(t.grad_accum))
    clip = float(t.max_grad_norm or 0)
    flops_per_token = (6 if trainable > 0.5 * total else 4) * total      # LoRA: no weight gradients for the frozen part
    if startup_watchdog is not None:
        startup_watchdog.phase("first batch + first step")
    model.train()
    last = {}
    for step in range(1, int(t.max_steps) + 1):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        loss_sum, correct, seen = _train_micro_batches(model, feed, mode, accum)
        if clip > 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if startup_watchdog is not None and step == 1:
            startup_watchdog.done()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        loss_sum, correct, seen = _all_sum([loss_sum, correct, seen], device)
        last, mem_res = _step_metrics(loss_sum, correct, seen, dt, tpi, flops_per_token, world_size, device, scheduler)
        if rank == 0:
            logger.info(f"[epoch {feed.epoch}][step {step}] loss={last['loss']:.4f} acc={last['train_accuracy']:.3f} "
                        f"img/s={last['throughput/images_per_s']:.0f} tok/s={last['throughput/tokens_per_s']:.0f} "
                        f"MFU={last['throughput/mfu']:.1f}% lr={last['lr']:.2e} step_s={dt:.2f} "
                        f"mem={last['memory/peak_gib']:.1f}/{mem_res:.1f}GiB")      # peak allocated / peak reserved, as the text loop
        if tracker:
            tracker.log(last, step)
        eval_every = int(getattr(t, "eval_steps", 0) or 0)
        if val_dataset is not None and ((eval_every and step % eval_every == 0) or step == int(t.max_steps)):
            ev = evaluate(model, val_dataset, processor, cfg, device, mode)
            if ev:
                last.update(ev)
                if rank == 0:
                    logger.info(f"[eval][step {step}] eval_loss={ev['eval_loss']:.4f} eval_accuracy={ev['eval_accuracy']:.3f} on {ev['eval_pictures']} pictures")
                if tracker:
                    tracker.log(ev, step)
    if cfg.checkpoint.enabled:
        _save(model, cfg, processor, names, mode, rank, int(t.max_steps))
    if rank == 0:
        logger.info("Training finished")
    return last
