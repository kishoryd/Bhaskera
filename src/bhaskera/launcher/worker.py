"""
bhaskera.launcher.worker
========================
Per-GPU entry point.  Called by Ray Train's TorchTrainer for each
actor and also directly by raw SLURM workers.


"""
from __future__ import annotations

import contextlib

import logging
import os
import random

import numpy as np
import ray.train
import torch

from bhaskera.config import Config
from bhaskera.distributed import wrap_model
from bhaskera.distributed.wrap import _verify_all_ranks_live, _wait_for_dist
from bhaskera.models import build_model
from bhaskera.trainer import train
from bhaskera.utils import build_logger
from bhaskera.utils.startup_timer import mark as startup_mark
from bhaskera.utils.watchdog import StartupWatchdog

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _close_tracker_on_failure(tracker):
    """If the job stops with an error, close the run as FAILED, so the run is listed with how far it got and its log.
    The run is opened before the model is loaded: a recipe that fails while loading is listed too, not only one that fails while training."""
    try:
        yield
    except BaseException:
        if tracker:
            try:
                tracker.finish(failed=True)
            except Exception:
                pass
        raise


def _run_image_classifier(cfg, dataset, rank, local_rank, world_size, watchdog) -> None:
    """Labelled pictures: a loop of its own (trainer/vision_loop.py), with the same wrappers, logging and step line."""
    from bhaskera.trainer.vision_loop import train_vision
    pictures_val = ray.train.get_dataset_shard("val") if getattr(cfg.data, "val_path", None) else None
    tracker = build_logger(cfg, rank=rank, world_size=world_size)
    with _close_tracker_on_failure(tracker):
        train_vision(cfg=cfg, dataset=dataset, val_dataset=pictures_val, rank=rank, local_rank=local_rank,
                     world_size=world_size, tracker=tracker, startup_watchdog=watchdog)
        if tracker:
            tracker.finish()


def _run_pipeline(cfg, dataset, val_dataset, rank, local_rank, world_size, device, watchdog) -> None:
    """Each GPU builds and keeps only its slice of the frozen model (distributed/pipeline.py)."""
    from bhaskera.distributed.pipeline import build_stage
    from bhaskera.trainer.pipeline_loop import train_pipeline

    tracker = build_logger(cfg, rank=rank, world_size=world_size)
    if rank == 0 and (cfg.logging.mlflow_log_adapter or cfg.logging.mlflow_register_model):
        logger.warning("exporting the adapter is not available for the pipeline strategy yet; "
                       "the run is recorded without it")
    with _close_tracker_on_failure(tracker):
        watchdog.phase("build_model")
        stage, info = build_stage(cfg, rank, world_size, device)
        startup_mark("model_loaded", rank)
        train_pipeline(stage=stage, info=info, dataset=dataset, val_dataset=val_dataset, cfg=cfg, rank=rank,
                       local_rank=local_rank, tracker=tracker, world_size=world_size,
                       startup_watchdog=watchdog)
        if tracker:                 # close the run, so it is marked finished and the last metrics are written
            tracker.finish()


def _run_standard(cfg, dataset, val_dataset, rank, local_rank, world_size, device, watchdog) -> None:
    """DDP or FSDP training of a language model."""
    # FSDP builds on the CPU: the wrap step shards the model and moves the pieces to the GPUs.
    load_device = torch.device("cpu") if cfg.training.distributed.strategy.lower() == "fsdp" else device

    # Every rank builds a logger; build_logger() decides which backends a non-zero rank uses (Ray only).
    tracker = build_logger(cfg, rank=rank, world_size=world_size)

    with _close_tracker_on_failure(tracker):
        watchdog.phase("build_model")
        model, profile = build_model(cfg, load_device, rank=rank)
        startup_mark("model_loaded", rank)

        if rank == 0:
            logger.info(
                f"Model profile: moe={profile.is_moe} | "
                f"decoder={profile.decoder_layer_cls.__name__ if profile.decoder_layer_cls else 'None'} | "
                f"experts={len(profile.expert_modules)} | "
                f"dtype={profile.model_dtype} | "
                f"has_aux_loss={profile.has_aux_loss}"
            )

        watchdog.phase("wrap_model")
        model = wrap_model(model, cfg, local_rank, profile)
        startup_mark("model_wrapped", rank)

        train(
            model=model,
            dataset=dataset,
            val_dataset=val_dataset,
            cfg=cfg,
            profile=profile,
            rank=rank,
            local_rank=local_rank,
            tracker=tracker,
            world_size=world_size,
            startup_watchdog=watchdog,
        )


def worker_fn(cfg_dict: dict) -> None:
    """Entry point for a single GPU worker."""
    cfg = Config.from_dict(cfg_dict)
    from bhaskera.models.multimodal import check_multimodal_settings
    check_multimodal_settings(cfg)

    ray_ctx    = ray.train.get_context()
    local_rank = ray_ctx.get_local_rank()
    rank       = ray_ctx.get_world_rank()
    world_size = ray_ctx.get_world_size()

    watchdog = StartupWatchdog(
        getattr(cfg.training, "startup_timeout_s", 0), rank
    ).start()

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    watchdog.phase("distributed init")
    _wait_for_dist()
    _verify_all_ranks_live(rank, world_size, device)

    _seed_everything(cfg.training.seed, rank, cfg.training.deterministic)

    logger.info(f"[rank {rank}/{world_size}] GPU {local_rank} ready")
    startup_mark("dist_ready", rank)

    dataset = ray.train.get_dataset_shard("train")
    # "val" is in the TorchTrainer datasets only when data.val_tokenized_path is set (launcher/train.py), so ask
    # under the same condition instead of probing get_dataset_shard for a KeyError.
    val_dataset = (
        ray.train.get_dataset_shard("val")
        if getattr(cfg.data, "val_tokenized_path", None)
        else None
    )

    from bhaskera.models.multimodal import normalize_kind
    if normalize_kind(cfg.model.kind) == "image_classifier":
        _run_image_classifier(cfg, dataset, rank, local_rank, world_size, watchdog)
    elif cfg.training.distributed.strategy.lower() == "pipeline":
        _run_pipeline(cfg, dataset, val_dataset, rank, local_rank, world_size, device, watchdog)
    else:
        _run_standard(cfg, dataset, val_dataset, rank, local_rank, world_size, device, watchdog)


# Seeding

def _seed_everything(base_seed: int, rank: int, deterministic: bool) -> None:
    """
    Seed PyTorch, NumPy and Python RNGs with a rank-offset seed so each
    rank shuffles its data differently but every run is reproducible.
    """
    seed = int(base_seed) + int(rank)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as e:  # pragma: no cover
            logger.warning(f"Could not enable deterministic mode: {e}")
