"""
bhaskera.launcher.tokenize
==========================
One-shot CLI that tokenizes a dataset, writes to persistent storage, and
prints the config snippet to paste into your training config.

Usage examples
--------------
HF dataset (unchanged):
    bhaskera-tokenize --config configs/text/tokenize.yaml

Local JSONL with ChatML (your case):
    bhaskera-tokenize --config configs/local_chatml.yaml --split both

Override paths from the CLI:
    bhaskera-tokenize --config configs/local_chatml.yaml \\
        --train-path /data/train.jsonl --val-path /data/val.jsonl \\
        --format chatml --split both

After running, paste the printed YAML snippet into your training config:

    data:
      name: local
      tokenized_path:     "/scratch/cache/local_train_<hash>"
      val_tokenized_path: "/scratch/cache/local_val_<hash>"


"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

_BOX_WIDTH = 78


# Tokenizer prefetch (fix #29 — unchanged)

def _prefetch_tokenizer(cfg) -> None:
    """Download the tokenizer once in the driver before Ray spawns workers."""
    from transformers import AutoTokenizer

    model_name        = cfg.model.name
    trust_remote_code = getattr(cfg.model, "trust_remote_code", False)

    logger.info(
        f"Prefetching tokenizer for '{model_name}' "
        f"(trust_remote_code={trust_remote_code}) …"
    )

    try:
        tok = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code, local_files_only=True,
        )
        logger.info(f"Tokenizer already cached locally. vocab_size={tok.vocab_size}")
        return
    except OSError:
        pass
    except Exception as e:
        logger.warning(f"Local tokenizer check raised: {e}. Will attempt download.")

    try:
        tok = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code, local_files_only=False,
        )
        logger.info(f"Tokenizer downloaded. vocab_size={tok.vocab_size}")
    except Exception as e:
        logger.warning(
            f"Tokenizer prefetch failed: {e}. "
            "Ray workers will retry on their own."
        )


# Main

def _tokenize_one_split(cfg, dataset_name: str, split: str | None) -> str:
    """
    Tokenize one split and persist to disk. Returns the cache path.

    The persisted cache directory is named ``<dataset><_split>_<hash>`` so
    train and val always end up in different folders.
    """
    from bhaskera.data.registry import call_raw_builder, TEXT_COL
    from bhaskera.data.tokenize import persist_tokenized

    if dataset_name not in TEXT_COL:
        raise ValueError(
            f"No text_col registered for dataset '{dataset_name}'. "
            "Use @register_raw('name', text_col='column_name')."
        )

    logger.info(f"Building raw dataset '{dataset_name}' (split={split!r})…")
    raw_ds   = call_raw_builder(dataset_name, cfg, split=split)
    text_col = TEXT_COL[dataset_name]

    # Suffix the dataset_name with the split so caches don't collide.
    persist_name = f"{dataset_name}_{split}" if split else dataset_name

    cache_path = persist_tokenized(
        ds=raw_ds,
        cfg=cfg,
        text_col=text_col,
        dataset_name=persist_name,
    )
    return cache_path


def _apply_command_line_overrides(cfg, args) -> None:
    """Options given on the command line win over the recipe."""
    if args.dataset:
        cfg.data.name = args.dataset
    if args.storage_path:
        cfg.data.cache_dir = args.storage_path
    if args.overwrite:
        cfg.data.overwrite_cache = True
    if args.num_workers:
        cfg.data.num_workers = args.num_workers
    if args.format:
        cfg.data.format = args.format
    if args.train_path:
        cfg.data.train_path = args.train_path
    if args.val_path:
        cfg.data.val_path = args.val_path


def _start_ray(cfg) -> None:
    """Start Ray for the tokenizing pass, with its spill folder moved off the small local /tmp.

    When the object store overflows, Ray spills to disk, and its default place is the node's local /tmp, which is far
    smaller than scratch on the compute nodes. A real seq_len=16384 pass produced blocks large enough to fill it
    ("OSError: [Errno 28] No space left on device", hit tokenizing Nemotron chat at 2.3M rows).

    Only the spill folder is moved (object_spilling_config), not Ray's whole temp dir (`_temp_dir=`): that would also
    move Ray's Unix sockets under a long session path, and a scratch-rooted path is long enough to break the 107-byte
    AF_UNIX path limit ("validate_socket_filename failed"). Sockets are tiny and fine on /tmp; only the large spilled
    data needs to move.
    """
    import json
    import ray
    default_spill_dir = os.path.join(os.path.dirname(cfg.data.cache_dir.rstrip("/")) or ".", ".ray_spill")
    spill_dir = os.environ.get("RAY_TMPDIR", default_spill_dir)
    os.makedirs(spill_dir, exist_ok=True)
    ray.init(
        num_cpus=os.cpu_count(),
        include_dashboard=False,
        ignore_reinit_error=True,
        _system_config={
            "object_spilling_config": json.dumps({
                "type": "filesystem",
                "params": {"directory_path": spill_dir},
            }),
        },
    )
    logger.info(f"Ray initialized for tokenization (spill dir: {spill_dir}).")


def _stop_with_error(message: str, exit_code: int) -> None:
    """Log the problem, shut Ray down and leave with the given exit code."""
    import ray
    logger.error(message)
    ray.shutdown()
    sys.exit(exit_code)


def _tokenize_all_splits(cfg, dataset_name: str, splits: list) -> dict[str, str]:
    """Tokenize each split and return {split name: cache folder}."""
    cache_paths: dict[str, str] = {}
    for split in splits:
        try:
            cache_paths[split or "default"] = _tokenize_one_split(cfg, dataset_name, split)
        except Exception as e:
            logger.error(f"Tokenization failed for split={split!r}: {e}", exc_info=True)
            import ray
            ray.shutdown()
            sys.exit(2)
    return cache_paths


def main() -> None:
    args = _parse_args()

    from bhaskera.config import load_config
    cfg = load_config(args.config)
    _apply_command_line_overrides(cfg, args)

    if not cfg.data.cache_dir:
        logger.error(
            "cfg.data.cache_dir is not set. "
            "Pass --storage-path <dir> or set data.cache_dir in your config."
        )
        sys.exit(1)

    dataset_name = cfg.data.name
    splits = _resolve_splits(args.split, cfg)
    logger.info(
        f"bhaskera-tokenize | dataset={dataset_name!r} | format={cfg.data.format!r} | "
        f"splits={splits} | config={args.config!r}"
    )

    _prefetch_tokenizer(cfg)  # before Ray starts (fix #29)
    _start_ray(cfg)

    import bhaskera.data.datasets  # noqa: F401  (registers every dataset builder, including "local")
    from bhaskera.data.registry import RAW_REGISTRY
    if dataset_name not in RAW_REGISTRY:
        _stop_with_error(
            f"Dataset '{dataset_name}' is not registered in RAW_REGISTRY. Available: {sorted(RAW_REGISTRY)}.", 1)

    cache_paths = _tokenize_all_splits(cfg, dataset_name, splits)
    import ray
    ray.shutdown()
    _print_result_box(cache_paths, dataset_name, cfg)
    register_caches(cache_paths, cfg)


def _resolve_splits(arg_split: str, cfg) -> List[str | None]:
    """
    Decide which splits to tokenize.

    Any registered raw builder that declares a `split` parameter (checked the
    same way call_raw_builder does) can be tokenized per-split; builders that
    don't declare it get a single pass with split=None, regardless of dataset
    name — no dataset names are hardcoded here.
    """
    from bhaskera.data.registry import RAW_REGISTRY
    import inspect

    fn = RAW_REGISTRY.get(cfg.data.name)
    supports_split = fn is not None and "split" in inspect.signature(fn).parameters

    if arg_split == "none" or not supports_split:
        if arg_split in ("val", "both"):
            logger.warning(
                f"--split {arg_split!r} requested but builder for "
                f"'{cfg.data.name}' doesn't accept a split argument — "
                "running a single pass instead."
            )
        return [None]

    if arg_split == "train":
        return ["train"]
    if arg_split == "val":
        return ["val"]
    if arg_split == "both":
        if cfg.data.name == "local" and not getattr(cfg.data, "val_path", None):
            logger.info("data.val_path is not set, so only the training data is tokenised (training then runs without an evaluation set; "
                        "set val_path and tokenise again to add one).")
            return ["train"]
        return ["train", "val"]

    # Default if --split not given: tokenize train only.
    return ["train"]


def _print_result_box(cache_paths: dict[str, str], dataset_name: str, cfg) -> None:
    """Print a copy-pasteable config snippet inside a box."""
    lines: list[str] = ["Tokenization complete!", ""]

    snippet_lines = [
        "data:",
        f"  name: \"{dataset_name}\"",
        f"  seq_len: {cfg.data.seq_len}",
    ]
    if cfg.data.format:
        snippet_lines.append(f"  format: \"{cfg.data.format}\"")

    # Map split -> YAML field
    field_for_split = {
        "train":   "tokenized_path",
        "default": "tokenized_path",
        "val":     "val_tokenized_path",
    }
    for split, path in cache_paths.items():
        field = field_for_split.get(split, "tokenized_path")
        snippet_lines.append(f"  {field}: \"{path}\"")

    lines += ["Cache path(s):"]
    for split, path in cache_paths.items():
        lines.append(f"  [{split}] {path}")
    lines += ["", "Paste this into your training config:", ""]
    lines += snippet_lines

    border = "═" * _BOX_WIDTH
    print(f"\n╔{border}╗")
    for line in lines:
        padding = _BOX_WIDTH - len(line) - 1
        print(f"║ {line}{' ' * max(padding, 0)}║")
    print(f"╚{border}╝\n")


NAME_LIMIT = 64          # dataversions.NAME allows at most 64 characters
MODEL_PART = 24          # characters of the model folder name kept in a cache name


def cache_name(cfg, split: str) -> str:
    """The data list name of a tokenised cache: <source>-<model>-<seq_len>, plus -val for the validation part."""
    source = getattr(cfg.data, "val_path" if split == "val" else "train_path", None) or ""
    from bhaskera import dataversions
    known = dataversions.for_path(source, fresh=False) if source else None
    if known:
        base = known["name"]
    elif source:
        base = os.path.splitext(os.path.basename(source.rstrip("/")))[0]
    else:
        base = cfg.data.name
    model = os.path.basename(str(cfg.model.name).rstrip("/")).lower()[:MODEL_PART]
    tail = f"-{model}-{cfg.data.seq_len}" + ("-val" if split == "val" else "")
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", base)[:NAME_LIMIT - len(tail)] + tail
    return re.sub(r"^[^A-Za-z0-9]+", "", name) or "tokenized" + tail


def register_caches(cache_paths: dict[str, str], cfg) -> None:
    """Put each tokenised cache in the data list, so the page shows it. A failure is a warning: the cache itself is fine."""
    from bhaskera import dataversions
    for split, path in cache_paths.items():
        try:
            name = cache_name(cfg, split)
            note = f"Tokenised for {cfg.model.name}, sequence length {cfg.data.seq_len}"
            source = {"type": "tokenize"}
            raw = getattr(cfg.data, "val_path" if split == "val" else "train_path", None)
            if raw:
                source["from"] = str(raw)      # the data it was made from: the page lists it under that dataset
            v = dataversions.add(name, path, note, source)
            print(f"registered as {name} v{v['version']}" + ("" if v.get("new", True) else " (the same rows as before)"))
        except Exception as e:  # noqa: BLE001 — registering is a convenience; the job has done its work
            print(f"warning: the tokenised data in {path} was not added to the data list ({e}). "
                  f"Add it on the Data page, or: python -m bhaskera.dataversions add --name <name> --path {path}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="bhaskera-tokenize",
        description=(
            "One-shot tokenization CLI. Tokenizes a dataset once and writes to disk. "
            "Subsequent runs with the same config return immediately (cache hit)."
        ),
    )
    p.add_argument("--config", required=True,
        help="Path to ExaAI YAML config")
    p.add_argument("--dataset", type=str, default=None,
        help="Dataset name to tokenize (overrides config.data.name)")
    p.add_argument("--storage-path", type=str, default=None,
        help="Root directory for tokenized parquet cache (overrides config.data.cache_dir)")
    p.add_argument("--overwrite", action="store_true",
        help="Force re-tokenization even if a valid cache exists")
    p.add_argument("--num-workers", type=int, default=None,
        help="Number of Ray CPU workers (overrides config.data.num_workers)")

    p.add_argument("--split", type=str, default="train",
        choices=["train", "val", "both", "none"],
        help="Which split(s) to tokenize. 'none' disables split handling. "
             "Only meaningful for the 'local' dataset.")
    p.add_argument("--format", type=str, default=None,
        help="Format renderer name: chatml | alpaca | sharegpt | prompt_completion | dolly | qa | scored_response | tool_calling | reasoning | <custom>. "
             "Overrides config.data.format.")
    p.add_argument("--train-path", type=str, default=None,
        help="Path/dir/glob for train data (overrides config.data.train_path)")
    p.add_argument("--val-path", type=str, default=None,
        help="Path/dir/glob for val data (overrides config.data.val_path)")
    return p.parse_args()


if __name__ == "__main__":
    main()
