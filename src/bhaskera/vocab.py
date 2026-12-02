"""Do two models share a tokenizer? Read from the files on disk only (no download, no transformers), so the login node can ask.

Data prepared with one model's tokenizer holds that model's token ids. Trained on a model with another vocabulary, the ids are wrong:
larger ones crash the GPU on the first step ("device-side assert"), smaller ones train on nonsense. Models of one family (Qwen3-14B and
Qwen3-30B-A3B, say) share a vocabulary, so their data is interchangeable; this compares the vocabularies themselves, not the names.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

_FILES = ("tokenizer.json", "vocab.json", "tokenizer.model", "spiece.model", "vocab.txt")


def _folder(model: str) -> Optional[Path]:
    """The local folder of a model: the path itself, or the Hugging Face cache snapshot of a repo name (never downloads)."""
    if not model:
        return None
    p = Path(os.path.expanduser(model))
    if p.is_dir():
        return p.resolve()
    if model.count("/") == 1 and not model.startswith(("/", ".", "~")):
        try:
            from huggingface_hub import try_to_load_from_cache
            for name in _FILES:
                hit = try_to_load_from_cache(model, name)
                if isinstance(hit, str):
                    return Path(hit).parent
        except Exception:
            return None
    return None


@lru_cache(maxsize=64)
def _fingerprint_at(folder: str, mtime: float) -> Optional[str]:
    f = Path(folder)
    tj = f / "tokenizer.json"
    if tj.is_file():
        try:
            data = json.loads(tj.read_text(encoding="utf-8"))
            vocab = (data.get("model") or {}).get("vocab")
            items = sorted(vocab.items()) if isinstance(vocab, dict) else vocab
            added = sorted((t.get("id"), t.get("content")) for t in (data.get("added_tokens") or []))
            return hashlib.sha1(json.dumps([items, added], ensure_ascii=False).encode()).hexdigest()
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    for name in _FILES[1:]:
        if (f / name).is_file():
            try:
                return hashlib.sha1((f / name).read_bytes()).hexdigest()
            except OSError:
                return None
    return None


def fingerprint(model: str) -> Optional[str]:
    """A short digest of the model's vocabulary, or None when its tokenizer files are not on this machine."""
    f = _folder(model)
    if f is None:
        return None
    try:
        mtime = max((f / n).stat().st_mtime for n in _FILES if (f / n).exists())
    except ValueError:
        return None
    return _fingerprint_at(str(f), mtime)


def same_tokenizer(a: str, b: str) -> Optional[bool]:
    """True or False when both tokenizers can be read here; None when one cannot (then nothing is decided)."""
    if a and b and os.path.realpath(os.path.expanduser(a)) == os.path.realpath(os.path.expanduser(b)):
        return True
    fa, fb = fingerprint(a), fingerprint(b)
    if fa is None or fb is None:
        return None
    return fa == fb


def mismatch_message(data_path: str, data_model: str, model: str) -> str:
    return (f"the data in {data_path} was prepared with the tokenizer of {os.path.basename(data_model.rstrip('/'))}, but this recipe trains "
            f"{os.path.basename(model.rstrip('/'))}, whose vocabulary is different: every token id would be wrong (the first step crashes the GPU). "
            f"Prepare the data again for {os.path.basename(model.rstrip('/'))} (Train, Prepare my data), or pick data prepared for it.")


def vocab_size(model: str) -> Optional[int]:
    """The model's vocabulary size from its config.json (the text part of a multimodal model), or None."""
    f = _folder(model)
    try:
        cfg = json.loads((f / "config.json").read_text()) if f else None
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    for c in (cfg, cfg.get("text_config") or {}, (cfg.get("thinker_config") or {}).get("text_config") or {}):
        if isinstance(c, dict) and isinstance(c.get("vocab_size"), int):
            return c["vocab_size"]
    return None


def _stat_max(f: Path) -> Optional[int]:
    """The largest input_ids value of one Parquet file from the column statistics in its footer: nothing is decoded, so it is fast and cannot
    crash on a large file. None when the file has no statistics."""
    import pyarrow.parquet as pq
    meta = pq.ParquetFile(str(f), memory_map=False).metadata
    idx = next((i for i in range(meta.num_columns) if meta.row_group(0).column(i).path_in_schema.split(".")[0] == "input_ids"), None) if meta.num_row_groups else None
    if idx is None:
        return None
    best = None
    for g in range(meta.num_row_groups):
        st = meta.row_group(g).column(idx).statistics
        if st is None or not st.has_min_max:
            return None
        best = st.max if best is None else max(best, st.max)
    return int(best) if best is not None else None


def _scan_max(f: Path) -> Optional[int]:
    """The same number by reading the column: used only when the file has no statistics. One thread, no memory map."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    col = pq.read_table(str(f), columns=["input_ids"], use_threads=False, memory_map=False).column("input_ids")
    m = pc.max(pc.list_flatten(col)).as_py()
    return None if m is None else int(m)


def max_token_id(data_path: str) -> Optional[int]:
    """The largest token id in a tokenised folder (its Parquet files), or None when it cannot be read here."""
    try:
        best = None
        for f in sorted(Path(data_path).glob("*.parquet")):
            m = _stat_max(f)
            if m is None:
                m = _scan_max(f)
            if m is not None:
                best = m if best is None else max(best, m)
        return best
    except Exception:
        return None


def data_problem(data_path: str, made_with: str, model: str) -> Optional[str]:
    """Why the data cannot train this model, or None when it can (or nothing can be told).

    The vocabularies are compared when both tokenizers are on disk. When the one the data was made with is gone, the largest token id
    in the data is checked against the model's vocabulary size instead, which is exactly what crashes the GPU."""
    same = same_tokenizer(made_with, model)
    if same is False:
        return mismatch_message(data_path, made_with, model)
    if same is None:
        size, top = vocab_size(model), max_token_id(data_path)
        if size and top is not None and top >= size:
            return (f"the data in {data_path} holds token ids up to {top:,}, but {os.path.basename(model.rstrip('/'))} knows only {size:,} tokens: "
                    f"it was prepared with another tokenizer ({os.path.basename(made_with.rstrip('/'))}), and the first step would crash the GPU. "
                    f"Prepare the data again for {os.path.basename(model.rstrip('/'))} (Train, Prepare my data), or pick data prepared for it.")
    return None
