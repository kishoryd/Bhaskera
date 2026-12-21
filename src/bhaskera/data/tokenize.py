"""
bhaskera.data.tokenize
======================
Stateful Ray-Data tokeniser with persistent caching.


"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import ray.data
import torch.distributed as dist

logger = logging.getLogger(__name__)

# ExaAI version written into metadata.json -- single source of truth is pyproject.toml
try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version
    _BHASKERA_VERSION = _pkg_version("bhaskera")
except PackageNotFoundError:          # running from a source tree that was never pip-installed
    _BHASKERA_VERSION = "unknown"


# Cache helpers

def answers_only(cfg) -> bool:
    """data.loss_on: assistant (the default) for formatted text rows: the loss is kept on the answers only.

    Rows without a format (plain text, continual pre-training) and chunked documents have no prompt, so every token is
    trained on. Multimodal rows have their own masking (data/multimodal.py) and are not covered here."""
    d = cfg.data
    if not getattr(d, "format", None):
        return False
    if str(getattr(d, "loss_on", "assistant") or "assistant").lower() == "all":
        return False
    return not (getattr(d, "format_options", None) or {}).get("chunk")


def _cache_version_hash(
    model_name: str,
    seq_len: int,
    dataset_name: str,
    format_name: Optional[str] = None,
    format_options: Optional[dict] = None,
    source: str = "",
) -> str:
    """
    Deterministic 16-char hex hash.

    NEVER use Python's hash() — it is randomised per-process since Python 3.3
    (PEP 456). hashlib.sha256 is stable across runs and machines.

    Phase 2: format_name + format_options are mixed into the key so a config
    change like ``format: chatml -> alpaca`` invalidates the cache without
    the user having to clear it manually. Old configs (no format set) hash
    to the same value as before, so existing caches keep working.
    """
    parts = [model_name, str(seq_len), dataset_name]
    if format_name:
        parts.append(f"fmt:{format_name}")
    if format_options:
        parts.append(f"opts:{json.dumps(format_options, sort_keys=True, default=str)}")
    if source:                          # a fingerprint of the input files (data/cache_key.py): other data, other cache
        parts.append(f"src:{source}")
    key = "|".join(parts)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _source_signature(cfg, dataset_name: str, legacy: bool = False) -> str:
    """A fingerprint of the local input files this split is made from ('' for the built-in datasets, which have no local files).
    legacy: the fingerprint older versions used (names, sizes, times), to find their caches."""
    data = cfg.data
    if getattr(data, "name", None) != "local":
        return ""
    path = (getattr(data, "val_path", None) if dataset_name.endswith("_val") else (getattr(data, "train_path", None) or getattr(data, "path", None)))
    if not path:
        return ""
    try:
        from bhaskera.data.datasets.local_chat import _resolve_files
        from bhaskera.data.cache_key import files_signature, legacy_files_signature
        return (legacy_files_signature if legacy else files_signature)(_resolve_files(path))
    except (OSError, ValueError):
        return ""


def _write_metadata(
    cache_path: str,
    model_name: str,
    seq_len: int,
    dataset_name: str,
    num_rows: int,
    format_name: Optional[str] = None,
    format_options: Optional[dict] = None,
    schema: Optional[list] = None,
    source: str = "",
) -> None:
    """
    Write metadata.json alongside the parquet files.
    Must only be called from rank 0.
    """
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return

    meta = {
        "model_name":       model_name,
        "seq_len":          seq_len,
        "dataset_name":     dataset_name,
        "num_rows":         num_rows,
        "schema":           schema or ["input_ids", "attention_mask", "labels"],
        "created_at":       datetime.datetime.utcnow().isoformat() + "Z",
        "bhaskera_version": _BHASKERA_VERSION,
        "format_name":      format_name,
        "format_options":   format_options or {},
        **({"source": source} if source else {}),
    }
    meta_path = os.path.join(cache_path, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    logger.info(f"Tokenizer cache metadata written → {meta_path}")


def _verify_cache(
    cache_path: str,
    model_name: str,
    seq_len: int,
    dataset_name: str,
    format_name: Optional[str] = None,
) -> bool:
    """
    Returns True only if ALL of:
      - metadata.json exists at cache_path
      - model_name, seq_len, dataset_name match
      - (if provided) format_name matches
      - at least one .parquet file exists in cache_path
    """
    meta_path = os.path.join(cache_path, "metadata.json")
    if not os.path.isfile(meta_path):
        return False

    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.warning(f"Cache metadata corrupt or unreadable at {meta_path}")
        return False

    for key, expected in (
        ("model_name",   model_name),
        ("seq_len",      seq_len),
        ("dataset_name", dataset_name),
    ):
        if meta.get(key) != expected:
            logger.info(
                f"Cache miss: {key} mismatch "
                f"(cached={meta.get(key)!r}, requested={expected!r})"
            )
            return False

    # format_name is only checked if the caller supplied one. This means caches
    # written by older ExaAI versions (no format_name in metadata) still
    # validate when the new code is asked for "no format" (format_name=None).
    if format_name is not None and meta.get("format_name") != format_name:
        logger.info(
            f"Cache miss: format_name mismatch "
            f"(cached={meta.get('format_name')!r}, requested={format_name!r})"
        )
        return False

    parquet_files = list(Path(cache_path).glob("*.parquet"))
    if not parquet_files:
        logger.warning(f"Cache dir exists but contains no .parquet files: {cache_path}")
        return False

    return True


# Partition calculation (fix #10)

def _compute_num_partitions(cfg, world_size: int) -> int:
    """Round up to the nearest multiple of world_size; minimum 16."""
    base = max(world_size * 4, cfg.data.num_workers * 4, 16)
    return ((base + world_size - 1) // world_size) * world_size


# Persistent cache (fix #2)

def _cache_location(cfg, dataset_name: str):
    """Where this dataset's tokenised cache lives, and what goes into its name and metadata.

    Returns (cache_path, format_options, schema, source). Media settings of multimodal rows (modalities, pixel bounds,
    fps, frames) change the token ids, so they are part of the cache name and are recorded in metadata.json.
    """
    from bhaskera.data.multimodal import is_multimodal_data, media_options

    format_options = dict(getattr(cfg.data, "format_options", None) or {})
    schema = None
    if is_multimodal_data(cfg):
        format_options = {**format_options, "media": media_options(cfg)}
        schema = ["input_ids", "attention_mask", "labels", "text", "media"]

    elif answers_only(cfg):
        format_options = {**format_options, "answers_only": True}   # another loss mask, another cache

    format_name = getattr(cfg.data, "format", None)
    source = _source_signature(cfg, dataset_name)
    version = _cache_version_hash(cfg.model.name, cfg.data.seq_len, dataset_name, format_name, format_options, source)
    path = os.path.join(cfg.data.cache_dir, f"{dataset_name}_{version}")
    if source and not os.path.exists(os.path.join(path, "metadata.json")):
        old = _source_signature(cfg, dataset_name, legacy=True)
        old_path = os.path.join(cfg.data.cache_dir, f"{dataset_name}_"
                                f"{_cache_version_hash(cfg.model.name, cfg.data.seq_len, dataset_name, format_name, format_options, old)}")
        if old and os.path.exists(os.path.join(old_path, "metadata.json")):
            return old_path, format_options, schema, old     # made by an older version from these same files
    return path, format_options, schema, source


def persist_tokenized(
    ds: ray.data.Dataset,
    cfg,
    text_col: str,
    dataset_name: str,
) -> str:
    """Tokenise *ds* once, write it as parquet under cfg.data.cache_dir and return that cache folder.

    A cache made earlier with the same model, sequence length, dataset, format and source is reused,
    unless cfg.data.overwrite_cache is set.
    """
    if not cfg.data.cache_dir:
        raise ValueError(
            "cfg.data.cache_dir must be set to use persist_tokenized(). "
            "Set data.cache_dir in your config or pass --cache-dir."
        )

    model_name  = cfg.model.name
    seq_len     = cfg.data.seq_len
    format_name = getattr(cfg.data, "format", None)
    cache_path, format_options, schema, source = _cache_location(cfg, dataset_name)

    if (_verify_cache(cache_path, model_name, seq_len, dataset_name, format_name)
            and not cfg.data.overwrite_cache):
        logger.info(
            f"Tokenizer cache hit → {cache_path} "
            f"(model={model_name!r}, seq_len={seq_len}, "
            f"dataset={dataset_name!r}, format={format_name!r})"
        )
        return cache_path

    if cfg.data.overwrite_cache and os.path.exists(cache_path):
        logger.info(f"overwrite_cache=True — removing existing cache: {cache_path}")
        import shutil
        shutil.rmtree(cache_path)

    logger.info(
        f"Tokenizing dataset '{dataset_name}' → {cache_path} "
        f"(model={model_name!r}, seq_len={seq_len}, "
        f"format={format_name!r}, compression={cfg.data.tokenize_compression!r})"
    )

    tokenized_ds = _apply_map_batches(ds, cfg, text_col)

    Path(cache_path).mkdir(parents=True, exist_ok=True)
    tokenized_ds.write_parquet(
        cache_path,
        compression=cfg.data.tokenize_compression,
        num_rows_per_file=50_000,
    )

    try:
        num_rows = tokenized_ds.count()
    except Exception:
        num_rows = -1

    _write_metadata(cache_path, model_name, seq_len, dataset_name, num_rows,
                    format_name, format_options, schema, source)

    logger.info(f"Tokenization complete → {cache_path}")
    return cache_path


# Load pre-tokenized cache (called from driver before TorchTrainer)

def _add_all_ones_attention_mask(batch: dict) -> dict:
    batch["attention_mask"] = np.array(
        [np.ones(len(row), dtype=np.int64) for row in batch["input_ids"]],
        dtype=object,
    )
    return batch


# Kept in bhaskera.cache_meta, which imports nothing heavy, so the login-node preflight can use it without loading Ray Data.
from bhaskera.cache_meta import validate_tokenized_cache as _validate_tokenized_cache  # noqa: E402


def _note_prompt_loss(tokenized_path: str, cfg) -> None:
    """A chat cache made before text rows were masked trains on prompts too. It still works the way it always did;
    the log says so, and how to get the answer-only loss (data.loss_on: assistant)."""
    try:
        with open(os.path.join(tokenized_path, "metadata.json")) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return
    opts = meta.get("format_options") or {}
    if (meta.get("format_name") and "media" not in opts and not opts.get("answers_only") and not opts.get("chunk")
            and str(getattr(cfg.data, "loss_on", "assistant") or "assistant").lower() != "all"):
        logger.warning(f"{tokenized_path} was tokenized before answer-only training: its loss covers the prompts too. "
                       "It trains as it always did; tokenize the data again to train on the answers only.")


def load_tokenized(tokenized_path: str, cfg, world_size: int) -> ray.data.Dataset:
    if not os.path.isdir(tokenized_path):
        raise FileNotFoundError(
            f"tokenized_path='{tokenized_path}' does not exist or is not a directory. "
            "Run: bhaskera-tokenize --config <config.yaml>"
        )

    parquet_files = list(Path(tokenized_path).glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"tokenized_path='{tokenized_path}' exists but contains no .parquet files."
        )

    logger.info(
        f"Loading pre-tokenized dataset from {tokenized_path} "
        f"({len(parquet_files)} parquet file(s))"
    )
    _validate_tokenized_cache(tokenized_path, cfg)
    _note_prompt_loss(tokenized_path, cfg)

    ds = ray.data.read_parquet(tokenized_path)

    column_map = getattr(cfg.data, "column_map", None) or {}
    if column_map:
        present = {k: v for k, v in column_map.items() if k in ds.schema().names}
        if present:
            ds = ds.rename_columns(present)
            logger.info(f"tokenized_path columns renamed via data.column_map: {present}")

    if "attention_mask" not in ds.schema().names:
        if not cfg.data.pack_sequences:
            raise ValueError(
                f"tokenized_path='{tokenized_path}' has no 'attention_mask' column. "
                "This cache wasn't produced by bhaskera-tokenize. If it's packed/"
                "truncated to a fixed length with no padding, set data.pack_sequences: "
                "true to synthesize an all-ones mask (use data.column_map first if the "
                "source columns are named differently). Otherwise re-tokenize via "
                "bhaskera-tokenize so the cache carries a real mask."
            )
        logger.warning(
            f"tokenized_path='{tokenized_path}' has no 'attention_mask' column — "
            "data.pack_sequences=true, synthesizing all-ones masks."
        )
        ds = ds.map_batches(_add_all_ones_attention_mask, batch_format="numpy")

    num_partitions = _compute_num_partitions(cfg, world_size)
    ds = ds.repartition(num_partitions)
    logger.info(
        f"Dataset repartitioned to {num_partitions} partitions "
        f"for world_size={world_size}"
    )
    return ds


# Public tokenize_dataset (dispatch)

def tokenize_dataset(
    ds: ray.data.Dataset,
    cfg,
    text_col: str,
    world_size: int = 1,
) -> ray.data.Dataset:
    """
    If cfg.data.tokenized_path is set, load from cache.
    Otherwise tokenize on the fly (re-tokenizes every run — use the CLI for prod).
    """
    if cfg.data.tokenized_path:
        return load_tokenized(cfg.data.tokenized_path, cfg, world_size)
    return _apply_map_batches(ds, cfg, text_col)


# Internal: TokenizerActor (now format-aware)


def ensure_pad_token(tokenizer, model_name: str, trust_remote_code: bool = False) -> None:
    """Make sure `tokenizer` has a pad token (padding rows to seq_len needs one).

    Order: the tokenizer's own pad token, then its EOS token (Falcon, GPT-2, Llama-2, Param2), then the
    pad/EOS id from the model's config.json for tokenizers that declare no special tokens at all
    (BharatGen Param-1-7B). Padded positions are masked out of the loss, so which id is used does not
    change training.
    """
    if tokenizer.pad_token is not None:
        return
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        return
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    for attr in ("pad_token_id", "eos_token_id"):
        tid = getattr(cfg, attr, None)
        if isinstance(tid, (list, tuple)):
            tid = tid[0] if tid else None
        if tid is not None:
            tokenizer.pad_token = tokenizer.convert_ids_to_tokens(int(tid))
            return
    raise ValueError(
        f"{model_name}: the tokenizer has no pad or EOS token and config.json has no pad_token_id or "
        "eos_token_id. Add a pad token to the tokenizer (special_tokens_map.json) and retry.")

class TokenizerActor:
    """
    Loads the tokenizer once per Ray worker, tokenizes many batches.

    When ``format_name`` is set, each row is rendered to a string by the
    format registry before tokenisation, so the same actor handles raw
    pretrain text *and* chat data without an extra .map() pass.
    """

    def __init__(
        self,
        model_name: str,
        seq_len: int,
        text_col: str = "text",
        trust_remote_code: bool = False,
        format_name: Optional[str] = None,
        format_options: Optional[dict] = None,
    ):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code,
        )
        ensure_pad_token(self.tokenizer, model_name, trust_remote_code)
        self.seq_len        = seq_len
        self.text_col       = text_col
        self.format_name    = format_name
        self.format_options = format_options or {}
        self.answers_only   = bool(self.format_options.get("answers_only")) and bool(format_name)
        if self.answers_only and not getattr(self.tokenizer, "is_fast", False):
            logger.warning("data.loss_on: assistant needs a fast tokenizer (character offsets); this one is not, so "
                           "every token is trained on, prompts included")
            self.answers_only = False
        self.counts = {"answers": 0, "every_token": 0, "dropped": 0}
        self._batches = 0

        # Pre-import the format registry on this worker so the lookup is hot.
        if self.format_name:
            from bhaskera.data.formats import _ensure_builtins_loaded
            _ensure_builtins_loaded()

    def _render_batch(self, batch: dict) -> list[str]:
        """Render every row in the batch to a string using the chosen format."""
        from bhaskera.data.formats import render_with_format

        # Find the batch length from any column.
        any_col = next(iter(batch.values()))
        n = len(any_col)

        # Build per-row dicts. batch values arrive as numpy arrays / object arrays.
        texts: list[str] = []
        for i in range(n):
            row = {k: v[i] for k, v in batch.items()}
            texts.append(
                render_with_format(
                    self.format_name, row, self.tokenizer, self.format_options,
                )
            )
        return texts

    def _render_batch_spans(self, batch: dict) -> tuple:
        """Rendered texts plus the answer spans of each row (None: no answers marked, train on every token)."""
        from bhaskera.data.formats import render_with_spans
        n = len(next(iter(batch.values())))
        texts, spans = [], []
        for i in range(n):
            t, s = render_with_spans(self.format_name, {k: v[i] for k, v in batch.items()}, self.tokenizer,
                                     self.format_options)
            texts.append(t)
            spans.append(s)
        return texts, spans

    def _answer_labels(self, labels, offsets, attention_mask, spans):
        """Keep the loss on tokens that overlap an answer span; returns (labels, rows to keep).

        A row whose answers were all cut off by seq_len has nothing to learn from and is dropped."""
        keep = np.ones(len(labels), dtype=bool)
        for r, sp in enumerate(spans):
            if attention_mask[r].sum() == 0:
                continue
            if sp is None:
                self.counts["every_token"] += 1
                continue
            starts, ends = offsets[r][:, 0], offsets[r][:, 1]
            train = np.zeros(len(starts), dtype=bool)
            for a, b in sp:
                train |= (starts < b) & (ends > a)
            train &= (attention_mask[r] == 1) & (ends > starts)
            labels[r][~train] = -100
            if train.any():
                self.counts["answers"] += 1
            else:
                keep[r] = False
                self.counts["dropped"] += 1
        self._batches += 1
        if self._batches in (1, 10, 100) or self._batches % 1000 == 0:
            c = self.counts
            logger.info(f"loss on answers only: {c['answers']} rows; every token (no answers marked): {c['every_token']}; "
                        f"dropped (answers cut off by seq_len): {c['dropped']}")
        return labels, keep

    def _chunked(self, texts) -> dict:
        """data.format_options.chunk: every document becomes as many seq_len rows as it needs, instead of being cut to the first seq_len tokens.

        Each document ends with the end-of-text token (when the tokenizer has one) so the model learns where documents stop; the last piece
        is padded and its padding is masked out of the loss, like any other row."""
        eos = self.tokenizer.eos_token_id
        ids = self.tokenizer(list(texts), truncation=False, padding=False)["input_ids"]
        rows: list = []
        for doc in ids:
            doc = list(doc)
            if eos is not None and (not doc or doc[-1] != eos):
                doc.append(eos)
            rows.extend(doc[i:i + self.seq_len] for i in range(0, len(doc), self.seq_len))
        n = len(rows)
        if n == 0:
            dummy = np.zeros((1, self.seq_len), dtype=np.int32)
            return {"input_ids": dummy, "attention_mask": dummy, "labels": np.full_like(dummy, -100)}
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        input_ids = np.full((n, self.seq_len), pad, dtype=np.int64)
        mask = np.zeros((n, self.seq_len), dtype=np.int64)
        for r, row in enumerate(rows):
            input_ids[r, :len(row)] = row
            mask[r, :len(row)] = 1
        labels = input_ids.copy()
        labels[mask == 0] = -100
        return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    def __call__(self, batch: dict) -> dict:
        spans = None
        if self.format_name and self.answers_only and not self.format_options.get("chunk"):
            texts, spans = self._render_batch_spans(batch)
        elif self.format_name:
            texts = self._render_batch(batch)
        else:
            texts = batch[self.text_col]
            if hasattr(texts, "tolist"):
                texts = texts.tolist()

        if self.format_options.get("chunk"):
            return self._chunked(texts)

        out = self.tokenizer(
            texts,
            max_length=self.seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="np",
            **({"return_offsets_mapping": True} if spans is not None else {}),
        )

        input_ids      = out["input_ids"]
        attention_mask = out["attention_mask"]

        # CRITICAL: mask pad positions so the LM loss ignores them.
        labels = input_ids.copy()
        labels[attention_mask == 0] = -100
        keep = None
        if spans is not None:
            labels, keep = self._answer_labels(labels, out["offset_mapping"], attention_mask, spans)

        # fix #27: filter empty rows
        valid_mask = attention_mask.sum(axis=1) > 0
        if keep is not None:
            valid_mask &= keep
        if not valid_mask.all():
            n_bad = int((~valid_mask).sum())
            logger.warning(
                f"TokenizerActor: filtered {n_bad} empty row(s) "
                f"(text was empty or rendered to empty string)"
            )
            input_ids      = input_ids[valid_mask]
            attention_mask = attention_mask[valid_mask]
            labels         = labels[valid_mask]

        if len(input_ids) == 0:
            dummy = np.zeros((1, self.seq_len), dtype=np.int32)
            return {
                "input_ids":      dummy,
                "attention_mask": dummy,
                "labels":         np.full_like(dummy, -100),
            }

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


class _TokenizerActorFactory:
    """
    Lazy per-process initialiser for Ray-Data map_batches.

    fix #6: tokenizer is initialised lazily so Ray pickles a tiny stateless
    object instead of a live tokenizer. Phase 2 just adds format fields.
    """

    def __init__(
        self,
        model_name: str,
        seq_len: int,
        text_col: str,
        trust_remote_code: bool = False,
        format_name: Optional[str] = None,
        format_options: Optional[dict] = None,
    ):
        self.model_name        = model_name
        self.seq_len           = seq_len
        self.text_col          = text_col
        self.trust_remote_code = trust_remote_code
        self.format_name       = format_name
        self.format_options    = format_options
        self._actor: Optional[TokenizerActor] = None

    def __call__(self, batch: dict) -> dict:
        if self._actor is None:
            self._actor = TokenizerActor(
                model_name=self.model_name,
                seq_len=self.seq_len,
                text_col=self.text_col,
                trust_remote_code=self.trust_remote_code,
                format_name=self.format_name,
                format_options=self.format_options,
            )
        return self._actor(batch)


def _apply_map_batches(
    ds: ray.data.Dataset,
    cfg,
    text_col: str,
) -> ray.data.Dataset:
    """
    Apply tokenisation via Ray Data map_batches.

    fix #27: batch_size from cfg.data.tokenize_batch_size.
    Phase 2: format_name / format_options pulled from cfg.data and threaded
    through the factory.
    """
    from bhaskera.data.multimodal import apply_multimodal_tokenizer, is_multimodal_data
    if is_multimodal_data(cfg):
        # Image / video / audio rows go through the model's processor (data/multimodal.py).
        return apply_multimodal_tokenizer(ds, cfg)

    model_name        = cfg.model.name
    seq_len           = cfg.data.seq_len
    trust_remote_code = getattr(cfg.model, "trust_remote_code", False)
    num_workers       = getattr(cfg.data, "num_workers", 4)
    batch_size        = getattr(cfg.data, "tokenize_batch_size", 128)
    format_name       = getattr(cfg.data, "format", None)
    format_options    = dict(getattr(cfg.data, "format_options", None) or {})
    if answers_only(cfg):
        format_options["answers_only"] = True

    factory = _TokenizerActorFactory(
        model_name=model_name,
        seq_len=seq_len,
        text_col=text_col,
        trust_remote_code=trust_remote_code,
        format_name=format_name,
        format_options=format_options,
    )

    ds = ds.repartition(max(num_workers * 2, 1))

    return ds.map_batches(
        factory,
        batch_format="numpy",
        batch_size=batch_size,
        num_cpus=1,
        concurrency=num_workers,
    )
