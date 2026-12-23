"""
bhaskera.distributed.checkpoint
================================
Sharded checkpointing via torch.distributed.checkpoint (DCP).


On-disk layout for one checkpoint:
    <path>/
        model/...            # DCP shard files for model state
        optim/...            # DCP shard files for optimizer state
        meta.json            # {"step": int, "avg_loss": float}
        .complete            # sentinel — written last by rank-0
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

logger = logging.getLogger(__name__)

# PyTorch version detection (fix #12)

_TORCH_VER = tuple(int(x) for x in torch.__version__.split(".")[:2] if x.isdigit())

_STEP_RE = re.compile(r"step_(\d+)$")


# DCP compatibility shim (fix #12)

def _unwrap_ddp(model: nn.Module) -> nn.Module:
    """The model inside a DDP wrapper. PyTorch's set_model_state_dict renames keys to drop the wrapper's
    `module.` prefix by popping each model key from the dict, which raises KeyError when the dict holds
    only the trainable parameters. The inner model has no prefix, and its names are what the checkpoint
    stores either way. FSDP2 models are not wrapped this way and pass through unchanged."""
    from torch.nn.parallel import DistributedDataParallel
    return model.module if isinstance(model, DistributedDataParallel) else model


def _fill_missing_hyperparameters(optimizer: torch.optim.Optimizer, fresh: list[dict]) -> None:
    """After an optimizer state load, restore any parameter-group setting (betas, eps, lr, ...) that the
    load left out, using the values the optimizer was built with. Without them the next optimizer step
    raises KeyError."""
    filled: set[str] = set()
    for group, defaults in zip(optimizer.param_groups, fresh):
        for key, value in defaults.items():
            if key not in group:
                group[key] = value
                filled.add(key)
    if filled:
        logger.warning(f"Optimizer groups were restored without {sorted(filled)}; "
                       "filled from the optimizer's configured values")


def _state_dict_options(strict: bool = True) -> StateDictOptions:
    """Sharded, CPU-offloaded, trainable parameters only.

    With LoRA / QLoRA the frozen base model is not part of the checkpoint: it is reloaded from the
    model folder when a run starts, so saving it would only cost disk space and host RAM (the 4-bit
    weights of a 123B model do not fit in a node's memory when gathered for saving). A run with no
    frozen parameters (full fine-tuning) is unaffected.
    """
    try:
        return StateDictOptions(full_state_dict=False, cpu_offload=True, ignore_frozen_params=True, strict=strict)
    except TypeError:                       # PyTorch without the option: save everything
        return StateDictOptions(full_state_dict=False, cpu_offload=True, strict=strict)


def _dcp_save(state_dict: dict, path: str) -> None:
    """
    Save via DCP, using the correct API for the installed PyTorch version.

    PyTorch < 2.5:  dcp.save(..., checkpoint_id=path)  [deprecated]
    PyTorch ≥ 2.5:  dcp.save(..., storage_writer=FileSystemWriter(path))
    """
    import torch.distributed.checkpoint as dcp
    Path(path).mkdir(parents=True, exist_ok=True)
    writer = dcp.FileSystemWriter(path)
    if _TORCH_VER >= (2, 5):
        dcp.save(state_dict, storage_writer=writer)
    else:
        # checkpoint_id= was deprecated in 2.4 and removed in 2.5
        dcp.save(state_dict, checkpoint_id=path)  # type: ignore[call-arg]


def _dcp_load(state_dict: dict, path: str) -> None:
    """
    Load via DCP, using the correct API for the installed PyTorch version.
    """
    import torch.distributed.checkpoint as dcp
    if _TORCH_VER >= (2, 5):
        dcp.load(state_dict, storage_reader=dcp.FileSystemReader(path))
    else:
        dcp.load(state_dict, checkpoint_id=path)  # type: ignore[call-arg]


# Checkpoint path helpers

def _checkpoint_path(save_dir: str, step: int) -> str:
    return os.path.join(save_dir, f"step_{step:07d}")


def _cleanup_old_checkpoints(save_dir: str, keep_last_n: int) -> None:
    """Remove all but the most recent keep_last_n completed checkpoints."""
    if keep_last_n <= 0:
        return
    candidates = sorted([
        p for p in Path(save_dir).iterdir()
        if p.is_dir()
        and _STEP_RE.search(p.name)
        and (p / ".complete").exists()
    ], key=lambda p: int(_STEP_RE.search(p.name).group(1)))
    for old in candidates[:-keep_last_n]:
        shutil.rmtree(str(old), ignore_errors=True)
        logger.info(f"Pruned old checkpoint: {old}")


# Save (fix #13 — atomic write)

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    path: str,
    extra: dict | None = None,
    rank: int = 0,
    keep_last_n: int = 3,
) -> None:
    """
    Save a sharded checkpoint atomically.

    Write flow:
      1. All ranks write shards to <path>.tmp  (DCP is collective)
      2. dist.barrier() — wait for all ranks to finish writing
      3. rank-0 renames <path>.tmp → <path>
      4. rank-0 writes .complete sentinel
      5. rank-0 prunes old checkpoints
      6. dist.barrier() — unblock all ranks

    The .complete sentinel ensures maybe_resume() only considers fully
    written checkpoints. A directory without .complete was interrupted.

    Args:
        model:       Distributed-wrapped model (FSDP2 or DDP).
        optimizer:   Optimizer whose state to save.
        step:        Current training step.
        path:        Target directory (will be written atomically).
        extra:       Optional metadata dict merged into meta.json.
        rank:        Global rank of this worker.
        keep_last_n: Number of completed checkpoints to retain.
    """
    tmp_path = path + ".tmp"

    # Clean up any leftover .tmp from a prior interrupted save
    if rank == 0 and os.path.exists(tmp_path):
        shutil.rmtree(tmp_path)
        logger.warning(f"Removed incomplete checkpoint: {tmp_path}")

    if _is_rank_zero(rank):
        Path(tmp_path).mkdir(parents=True, exist_ok=True)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    options = _state_dict_options()
    model_sd = get_model_state_dict(_unwrap_ddp(model), options=options)
    optim_sd = get_optimizer_state_dict(model, optimizer, options=options)

    _dcp_save({"model": model_sd}, os.path.join(tmp_path, "model"))
    _dcp_save({"optim": optim_sd}, os.path.join(tmp_path, "optim"))
    _save_rng(tmp_path)

    # All ranks must finish writing before rank-0 renames
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if _is_rank_zero(rank):
        # Atomically replace target with the fully-written tmp
        if os.path.exists(path):
            shutil.rmtree(path)
        os.rename(tmp_path, path)

        meta: dict = {"step": int(step)}
        if extra:
            meta.update(extra)
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f)

        # Write sentinel — this is the last thing written
        open(os.path.join(path, ".complete"), "w").close()

        save_dir = str(Path(path).parent)
        _cleanup_old_checkpoints(save_dir, keep_last_n)
        logger.info(f"Checkpoint saved → {path} (step={step})")
        from bhaskera.utils import timeline
        timeline.mark("checkpoint", f"step {step}: {path}")

    # Unblock all ranks after rank-0 finishes the rename
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# Random-number state: each rank keeps its own, so a resumed run draws the same dropout masks and shuffles as one
# that never stopped.

def _rank() -> int:
    return dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0


def _rng_state() -> dict:
    import random
    import numpy as np
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()          # this rank's device
    return state


def _set_rng_state(state: dict) -> None:
    import random
    import numpy as np
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def _save_rng(ckpt_dir: str) -> None:
    """Write this rank's random-number state into the checkpoint being written (every rank)."""
    d = Path(ckpt_dir) / "rng"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(_rng_state(), d / f"rank_{_rank()}.pt")


def _load_rng(ckpt_dir: str) -> bool:
    """Restore this rank's random-number state; a checkpoint written before it was saved still loads, with a warning."""
    f = Path(ckpt_dir) / "rng" / f"rank_{_rank()}.pt"
    if not f.exists():
        if _rank() == 0:
            logger.warning(f"{ckpt_dir} has no random-number state (written by an older version, or with another GPU "
                           "count): the resumed run continues, but its random draws differ from an uninterrupted one")
        return False
    _set_rng_state(torch.load(f, weights_only=False))
    return True


# Resume (fix #13 — .complete guard)

def list_checkpoints(save_dir: str) -> list[int]:
    """The steps of the complete checkpoints in save_dir, oldest first."""
    if not os.path.isdir(save_dir):
        return []
    return sorted(int(_STEP_RE.search(p.name).group(1)) for p in Path(save_dir).iterdir()
                  if p.is_dir() and _STEP_RE.search(p.name) and (p / ".complete").exists())


def maybe_resume(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    save_dir: str,
    step: int = 0,
) -> int:
    """
    Scan save_dir for the latest checkpoint that has a .complete sentinel (or the one at ``step`` when given: a
    way back after a loss spike). Load it in-place and return the step to resume from.

    Returns 0 if no valid checkpoint is found (fresh start). A requested step that does not exist is an error that
    lists the steps that do.
    """
    if step:
        have = list_checkpoints(save_dir)
        if step not in have:
            raise FileNotFoundError(f"no checkpoint at step {step} in {save_dir}; the checkpoints there are at steps "
                                    f"{', '.join(map(str, have)) or '(none)'}")
    if not os.path.isdir(save_dir):
        logger.info("No checkpoint directory found. Starting from step 0.")
        return 0

    candidates = sorted([
        p for p in Path(save_dir).iterdir()
        if p.is_dir()
        and _STEP_RE.search(p.name)
        and (p / ".complete").exists()      # skip partially-written checkpoints
    ], key=lambda p: int(_STEP_RE.search(p.name).group(1)))

    if not candidates:
        logger.info("No valid checkpoints found (missing .complete sentinel). Starting from step 0.")
        return 0

    if step:
        candidates = [p for p in candidates if int(_STEP_RE.search(p.name).group(1)) == step]
    ckpt_path  = str(candidates[-1])
    start_step = int(_STEP_RE.search(ckpt_path).group(1))
    logger.info(f"Resuming from {ckpt_path} (step {start_step})")
    fresh_hyperparameters = [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups]

    options  = _state_dict_options()
    model_sd = get_model_state_dict(_unwrap_ddp(model), options=options)
    optim_sd = get_optimizer_state_dict(model, optimizer, options=options)

    _dcp_load({"model": model_sd}, os.path.join(ckpt_path, "model"))
    _dcp_load({"optim": optim_sd}, os.path.join(ckpt_path, "optim"))

    # strict=False: the checkpoint holds only the trainable parameters; the frozen base was loaded from
    # the model folder. (dcp.load above already fails if a requested trainable key is missing.)
    set_model_state_dict(_unwrap_ddp(model), model_state_dict=model_sd, options=_state_dict_options(strict=False))
    set_optimizer_state_dict(
        model,
        optimizers=optimizer,
        optim_state_dict=optim_sd,
        options=options,
    )
    _fill_missing_hyperparameters(optimizer, fresh_hyperparameters)
    _load_rng(ckpt_path)

    # Read step from meta.json (ground truth)
    meta_path = os.path.join(ckpt_path, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        start_step = int(meta.get("step", start_step))

    if step:
        _set_aside_later(save_dir, start_step)
    logger.info(f"Resume complete — starting from step {start_step}")
    return start_step


def _set_aside_later(save_dir: str, step: int) -> None:
    """After resuming from an earlier step, the checkpoints after it belong to the abandoned run of those steps. They are
    renamed (rolledback-<step>), not deleted, so they cannot be taken for the newest or be pruned over the new ones."""
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return
    for p in Path(save_dir).iterdir():
        m = _STEP_RE.fullmatch(p.name)
        if p.is_dir() and m and int(m.group(1)) > step:
            target, n = p.with_name(f"rolledback-{m.group(1)}"), 2
            while target.exists():                       # set aside before, by an earlier way back
                target, n = p.with_name(f"rolledback-{m.group(1)}-{n}"), n + 1
            try:
                p.rename(target)
                logger.info(f"Set aside {p.name} (it came after the step resumed from): now {target.name}")
            except OSError as e:
                logger.warning(f"Could not set aside {p}: {e}")
    try:
        (Path(save_dir) / _WENT_BACK).write_text(f"{_job_chain()} {step}")
    except OSError as e:
        logger.warning(f"Could not note the step resumed from: {e}")


_WENT_BACK = ".went-back"


def _job_chain() -> str:
    """The Slurm job, or the first job of the chain when this one is an automatic restart."""
    return os.environ.get("BHASKERA_RESTART_CHAIN") or os.environ.get("SLURM_JOB_ID") or ""


def went_back_already(save_dir: str, step: int) -> bool:
    """Whether this job, before an automatic restart, already went back to ``step``: it then continues from its newest checkpoint."""
    try:
        return bool(_job_chain()) and (Path(save_dir) / _WENT_BACK).read_text() == f"{_job_chain()} {step}"
    except OSError:
        return False


# Legacy save_and_prune wrapper (used by trainer/checkpointing.py)

def save_and_prune(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    avg_loss: float,
    ckpt_cfg,
    rank: int,
    best_ckpts: list,
) -> list:
    """
    Compatibility wrapper around save_checkpoint used by the training loop.
    Maintains the list of best checkpoints by loss.
    """
    path = _checkpoint_path(ckpt_cfg.save_dir, step)
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=step,
        path=path,
        extra={"avg_loss": float(avg_loss)},
        rank=rank,
        keep_last_n=ckpt_cfg.keep_last_n,
    )

    best_ckpts = best_ckpts + [(avg_loss, path)]
    best_ckpts.sort(key=lambda x: x[0])
    return best_ckpts[:ckpt_cfg.keep_last_n]


def _is_rank_zero(rank: int = 0) -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0
