"""
bhaskera.launcher.train
=======================
Unified CLI + Ray Train driver.

Local (1–N GPUs):
    python -m bhaskera.launcher.train --config configs/config.yaml

SLURM (called by slurm/train.sbatch after Ray cluster is bootstrapped):
    python -m bhaskera.launcher.train --config configs/config.yaml --num-workers 8


"""
from __future__ import annotations
import argparse
import logging
import os
import sys
from typing import Optional

import ray
import ray.data
from ray.train import DataConfig, ScalingConfig, RunConfig, CheckpointConfig
from ray.train.torch import TorchTrainer

from bhaskera.config import load_config
from bhaskera.data import build_ray_dataset, build_val_ray_dataset
from bhaskera.launcher.monitoring import setup_monitoring
from bhaskera.launcher.worker import worker_fn

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def _data_config(cfg, datasets_to_split) -> DataConfig:
    """Ray hands data blocks to the GPUs in whatever order they finish, so two runs of one recipe see different batches.
    data.deterministic fixes the order (Ray's preserve_order, no locality-based assignment) for comparisons and checks."""
    if not getattr(cfg.data, "deterministic", False):
        return DataConfig(datasets_to_split=datasets_to_split)
    opts = DataConfig.default_ingest_options()
    opts.preserve_order = True
    return DataConfig(datasets_to_split=datasets_to_split, execution_options=opts, enable_shard_locality=False)


def main() -> None:
    args = _parse_args()
    cfg  = load_config(args.config)
    # Workers run in their own temporary working directories, which are removed when the job ends, so a
    # relative checkpoint folder is resolved here, against the folder the job was submitted from.
    cfg.checkpoint.save_dir = os.path.abspath(cfg.checkpoint.save_dir)

    # Multimodal settings that cannot work fail here, before Ray or any GPU starts.
    from bhaskera.models.multimodal import check_multimodal_settings
    check_multimodal_settings(cfg)

    if args.no_dashboard:
        cfg.monitoring.dashboard = False
    if args.dashboard_port:
        cfg.monitoring.dashboard_port = args.dashboard_port

    monitoring = setup_monitoring(cfg)

    _init_ray(monitoring)

    logger.info(monitoring.banner())

    # fix #26: resolve world_size before building the dataset so
    # partitioning reflects the actual cluster size (not just head-node GPUs)
    num_workers = args.num_workers or _count_gpus()
    logger.info(f"Launching with {num_workers} GPU worker(s)")

    from bhaskera.models.multimodal import normalize_kind
    if normalize_kind(cfg.model.kind) == "image_classifier":
        datasets, datasets_to_split = _picture_datasets(cfg, num_workers)
    else:
        datasets, datasets_to_split = _token_datasets(cfg, num_workers)

    trainer = TorchTrainer(
        train_loop_per_worker=worker_fn,
        train_loop_config=cfg.as_dict(),
        datasets=datasets,
        dataset_config=_data_config(cfg, datasets_to_split),
        scaling_config=ScalingConfig(
            num_workers=num_workers,
            use_gpu=True,
            resources_per_worker={"GPU": 1},
        ),
        run_config=RunConfig(
            name=cfg.logging.run_name,
            storage_path=os.path.abspath(args.storage_path or cfg.checkpoint.save_dir),
            checkpoint_config=CheckpointConfig(num_to_keep=cfg.checkpoint.keep_last_n),
            failure_config=ray.train.FailureConfig(max_failures=args.max_failures),
        ),
    )

    result = trainer.fit()
    logger.info(f"Training finished | best checkpoint: {result.best_checkpoints}")
    from bhaskera.utils import timeline
    timeline.mark("finished", "training finished")
    if cfg.checkpoint.export_hf and result.error is None:
        export_hf_at_end(cfg, args.config)


def export_hf_at_end(cfg, config_path: str, progress=logger.info) -> Optional[str]:
    """checkpoint.export_hf: write a Hugging Face model folder from the finished run, on this process's CPU after the
    GPU workers have stopped. LoRA: the adapter (saved one, or taken from the newest checkpoint) merged into the base
    model. Full fine-tuning: the newest checkpoint over the base model. A failure is logged and never fails the run."""
    from bhaskera.launcher import export as ex
    save_dir = cfg.checkpoint.save_dir
    out = cfg.checkpoint.export_hf_dir or os.path.join(save_dir, "hf_final")
    try:
        if cfg.lora.enabled:
            adapter = os.path.join(save_dir, "adapter")
            if not os.path.exists(os.path.join(adapter, "adapter_config.json")):
                adapter = os.path.join(save_dir, "adapter_final")
                ex.export_adapter(save_dir, config_path, adapter, progress=progress)
            info = ex.merge(cfg.model.name, adapter, out, progress=progress)
            progress(f"export_hf: {out} written ({info['merged_weights']} weights merged)")
        else:
            info = ex.export_full(save_dir, cfg.model.name, out, progress=progress)
            progress(f"export_hf: {out} written ({info['from_checkpoint']} tensors from the checkpoint)")
        return out
    except Exception as e:
        logger.warning(f"export_hf failed (training itself finished): {e}")
        return None


# Ray messages that are harmless and only fill the job log

# Ray Train's placement-group cleaner asks Ray's State API whether the training controller is alive. Jobs start Ray without the
# dashboard (so users on one login node do not fight over its port), the State API is then unavailable, and the cleaner repeats
# this warning every few seconds for the whole run. The cleaner works without it.
HARMLESS_RAY_LINES = ("Failed to query Ray Train Controller actor state",)


class QuietStream:
    """Passes everything on to the real stream except whole lines that contain one of ``phrases``."""

    def __init__(self, stream, phrases=HARMLESS_RAY_LINES):
        self._stream = stream
        self._phrases = phrases
        self._pending = ""

    def write(self, text: str) -> int:
        self._pending += text
        lines = self._pending.split("\n")
        self._pending = lines.pop()  # the unfinished last line waits for its newline
        for line in lines:
            if not any(phrase in line for phrase in self._phrases):
                self._stream.write(line + "\n")
        return len(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _hide_harmless_ray_lines() -> None:
    """Filter this process's output (where Ray prints the workers' logs). Set BHASKERA_SHOW_RAY_NOISE=1 to see everything."""
    if os.environ.get("BHASKERA_SHOW_RAY_NOISE") == "1":
        return
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if not isinstance(stream, QuietStream):
            setattr(sys, name, QuietStream(stream))


# Ray init

def _init_ray(monitoring) -> None:
    if ray.is_initialized():
        return
    _hide_harmless_ray_lines()

    slurm_address = os.environ.get("RAY_ADDRESS")

    if slurm_address:
        logger.info(f"Connecting to Ray cluster at {slurm_address}")
        ray.init(address=slurm_address)
    else:
        # A private Ray instance for this run. `ray stop --force` used to come first: on a shared machine (a login node,
        # a workstation) it killed every Ray process of this user, other runs included. address="local" always starts
        # a new instance and never attaches to one that is already running.
        for var in ("RAY_ADDRESS", "RAY_HEAD_SERVICE_HOST", "RAY_HEAD_SERVICE_PORT"):
            os.environ.pop(var, None)

        n_gpus = _count_gpus()
        logger.info(f"Starting local Ray cluster ({n_gpus} GPU(s))")

        init_kwargs = {
            "address": "local",
            "num_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "num_gpus": n_gpus,
        }
        init_kwargs.update(monitoring.ray_init_kwargs())
        ray.init(**init_kwargs)

    logger.info(f"Ray resources: {ray.available_resources()}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ExaAI training launcher")
    p.add_argument("--config",         required=True,          help="Path to YAML config")
    p.add_argument("--num-workers",    type=int, default=None, help="Number of GPU workers (default: all visible GPUs)")
    p.add_argument("--max-failures",   type=int, default=2,    help="Ray fault tolerance — worker restart limit")
    p.add_argument("--storage-path",   type=str, default=None, help="Ray Train storage path (overrides config)")
    p.add_argument("--no-dashboard",   action="store_true",    help="Disable Ray Dashboard for this run (overrides config)")
    p.add_argument("--dashboard-port", type=int, default=None, help="Ray Dashboard port (overrides config)")
    return p.parse_args()


def _count_gpus() -> int:
    """
    fix #26: returns the true total GPU count across the SLURM job.

    On SLURM, torch.cuda.device_count() only sees GPUs on the head node
    (typically 0 or 1 on login nodes). The correct count comes from
    SLURM_NNODES × SLURM_GPUS_PER_NODE when both are set.

    Priority:
      1. SLURM_NNODES × SLURM_GPUS_PER_NODE (multi-node SLURM job)
      2. torch.cuda.device_count()            (local / single-node)
    """
    import torch

    slurm_nodes = int(os.environ.get("SLURM_NNODES", 0))
    slurm_gpus  = int(os.environ.get("SLURM_GPUS_PER_NODE", 0))

    if slurm_nodes > 0 and slurm_gpus > 0:
        total = slurm_nodes * slurm_gpus
        logger.info(
            f"SLURM GPU count: {slurm_nodes} nodes × {slurm_gpus} GPUs/node = {total} total"
        )
        return total

    n = torch.cuda.device_count()
    if n == 0:
        raise RuntimeError(
            "No GPUs found. Check your CUDA installation. "
            "If running on SLURM, ensure SLURM_NNODES and SLURM_GPUS_PER_NODE are set."
        )
    return n



def _token_datasets(cfg, num_workers: int):
    """The tokenised training (and validation) data as Ray datasets, and the names of those split across workers."""
    # fix #10: pass world_size so build_ray_dataset can partition correctly
    ray_dataset = build_ray_dataset(cfg, world_size=num_workers)
    if getattr(cfg.data, "runtime_packing", False):
        from bhaskera.data.packing import pack_dataset

        ray_dataset = pack_dataset(ray_dataset, cfg)
        logger.info(
            f"runtime_packing on: train rows packed to seq_len={cfg.data.seq_len} "
            f"within windows of {cfg.data.packing_window_rows} rows"
        )

    datasets = {"train": ray_dataset}
    datasets_to_split = ["train"]
    val_dataset = build_val_ray_dataset(cfg, world_size=num_workers)
    if val_dataset is not None:
        # Unlike train_dataset, val_dataset is re-read via iter_torch_batches()
        # on every _run_eval() call (every eval_steps), not just once per
        # epoch — without materializing, each eval re-triggers the full lazy
        # read+repartition pipeline from disk, which can dominate wall-clock
        # time under filesystem contention. Materialize once so eval calls
        # read from the object store instead of re-hitting disk every time.
        val_dataset = val_dataset.materialize()
        datasets["val"] = val_dataset

        # Splitting "val" equal(world_size) leaves every rank with an empty
        # shard once world_size exceeds the val set's row count, which
        # silently produces a bogus eval_loss=0.0 and a false convergence
        # early-stop (this bit us on the GovReport LoRA configs: a 173-row
        # val set under 64-128 workers). Only split when every rank is
        # guaranteed at least one row; otherwise fall back to giving every
        # worker the full, identical val set (redundant compute, but never
        # empty). .count() is cheap here since the dataset is already
        # materialized above.
        val_rows = val_dataset.count()
        if val_rows >= num_workers:
            datasets_to_split.append("val")
            logger.info(
                f"val dataset has {val_rows} rows >= {num_workers} workers — "
                "sharding val across ranks (1/world_size eval cost each)."
            )
        else:
            logger.info(
                f"val dataset has {val_rows} rows < {num_workers} workers — "
                "giving every rank the full val set to avoid empty shards."
            )
    return datasets, datasets_to_split


def _picture_datasets(cfg, num_workers: int):
    """Labelled pictures (image classifiers): the rows are paths and label ids; each worker opens its own pictures."""
    import ray
    from bhaskera.data import images as imgdata
    from bhaskera.trainer.vision_loop import check_settings
    problems = check_settings(cfg)
    if problems:
        raise SystemExit("cannot train this image classifier: " + "; ".join(problems))
    media = getattr(cfg.data, "media_root", None)
    rows = imgdata.read_rows(cfg.data.train_path, media)
    names = imgdata.class_names(rows, cfg.data.class_names)
    imgdata.check_pictures(rows)
    cfg.data.class_names = names                     # the workers build the classifier head from this list
    per_gpu = len(rows) // max(1, num_workers)
    logger.info(f"{len(rows):,} training pictures in {len(names)} classes ({per_gpu:,} per GPU); "
                f"steps loop over the pictures as often as needed")
    rows = imgdata.shuffled(rows, int(cfg.training.seed))   # class-sorted data would give one-class batches and one-class GPUs
    datasets = {"train": ray.data.from_items(imgdata.with_ids(rows, names))}
    split = ["train"]
    if cfg.data.val_path:
        val = imgdata.read_rows(cfg.data.val_path, media)
        imgdata.class_names(val, names)              # every validation label must be a training class
        datasets["val"] = ray.data.from_items(imgdata.with_ids(val, names)).materialize()
        if len(val) >= num_workers:
            split.append("val")
    return datasets, split

if __name__ == "__main__":
    main()