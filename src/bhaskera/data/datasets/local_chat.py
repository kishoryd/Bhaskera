"""
bhaskera.data.datasets.local_chat
=================================
Generic dataset builder for *local* files: JSONL, JSON (lines or one array), CSV, TSV, Parquet, Arrow/Feather, plain text (.txt, .md),
any of them gzipped (.gz), and Hugging Face datasets saved to disk.

Plain text needs no ``format``: each file is read into a ``text`` column. ``data.format_options`` then says how (both are optional):

    text_split: file          # file (default: one document per file) | paragraphs (blank-line separated) | lines (one per line)
    chunk: true               # cut every document into seq_len pieces instead of keeping only the first seq_len tokens (see data/tokenize.py)

Reads from a path you specify in YAML and forwards everything else to the
existing tokenizer pipeline. The ``format`` column determines how rows are
rendered into a single text string before tokenisation.

YAML usage (tokenize CLI — needs raw paths):

    data:
      name: local
      format: chatml
      train_path: /data/customer_svc/train.jsonl
      val_path:   /data/customer_svc/val.jsonl
      seq_len:    2048
      cache_dir:  /scratch/cache

YAML usage (training — only needs the cache):

    data:
      name: local
      format: chatml
      tokenized_path:     /scratch/cache/local_train_<hash>
      val_tokenized_path: /scratch/cache/local_val_<hash>


"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import ray.data

from bhaskera.data.registry import register, register_raw
from bhaskera.data.tokenize import load_tokenized, tokenize_dataset

logger = logging.getLogger(__name__)


# File discovery

_JSON_EXTS    = (".jsonl", ".json", ".ndjson")
_PARQUET_EXTS = (".parquet",)
_CSV_EXTS     = (".csv",)
_TSV_EXTS     = (".tsv",)
_ARROW_EXTS   = (".arrow", ".feather")
_TEXT_EXTS    = (".txt", ".text", ".md")
_ALL_EXTS     = _JSON_EXTS + _PARQUET_EXTS + _CSV_EXTS + _TSV_EXTS + _ARROW_EXTS + _TEXT_EXTS
TEXT_SPLITS   = ("file", "paragraphs", "lines")
_STRUCTURED   = ("messages", "conversations")      # columns that hold a list: a CSV or TSV cell holds it as JSON text


def _base(f: str) -> str:
    """The file name without a compression suffix (.gz): data.csv.gz -> data.csv."""
    f = f.lower()
    return f[:-3] if f.endswith(".gz") else f


def _kind(f: str) -> str:
    """json | parquet | csv | tsv | arrow | text | hf (a Hugging Face dataset saved to disk) | '' (not supported)."""
    if Path(f).is_dir() and _is_hf_disk(Path(f)):
        return "hf"
    b = _base(f)
    for kind, exts in (("json", _JSON_EXTS), ("parquet", _PARQUET_EXTS), ("csv", _CSV_EXTS), ("tsv", _TSV_EXTS), ("arrow", _ARROW_EXTS), ("text", _TEXT_EXTS)):
        if b.endswith(exts):
            return kind
    return ""


def _is_hf_disk(p: Path) -> bool:
    """A folder written by ``datasets``' save_to_disk (one split, or several)."""
    return (p / "dataset_info.json").is_file() or (p / "state.json").is_file() or (p / "dataset_dict.json").is_file()



_DOC_NAMES = ("readme", "license", "licence", "notice", "changelog", "citation", "authors", "contributing")


def _is_doc(path) -> bool:
    """A dataset's documentation (README.md, LICENSE, a .md card), not data: skipped in a folder that also has data files."""
    from pathlib import Path as _P
    name = _P(str(path)).name.lower()
    return name.endswith(".md") or name.split(".")[0] in _DOC_NAMES

def _resolve_files(path: str) -> List[str]:
    """Expand ``path`` (file, directory, or glob) into a sorted list of files. A Hugging Face dataset folder is returned as itself."""
    p = Path(path)

    if p.is_file():
        return [str(p)]

    if p.is_dir():
        if _is_hf_disk(p):
            return [str(p)]
        files = []
        for f in sorted(p.rglob("*")):
            if f.is_file() and _kind(str(f)):
                files.append(f)
        if any(_kind(str(f)) != "text" for f in files):        # a downloaded dataset folder has a README.md: it is not data
            files = [f for f in files if not (_kind(str(f)) == "text" and _is_doc(f))]   # other .txt files stay, and mixing them is refused
        return [str(f) for f in files]

    # Treat as glob (e.g. "/data/shards/*.jsonl")
    parent = p.parent if p.parent.exists() else Path(".")
    matches = sorted(parent.glob(p.name))
    if not matches:
        raise FileNotFoundError(
            f"local dataset path '{path}' matched no files. "
            "Provide a file, a directory, or a glob pattern."
        )
    return [str(m) for m in matches]


def _is_json_array(f: str) -> bool:
    """True when a JSON file is one array of rows ([{...}, {...}]) instead of one row per line."""
    import gzip
    opener = gzip.open if f.lower().endswith(".gz") else open
    with opener(f, "rb") as fh:
        head = fh.read(4096).lstrip()
    return head[:1] == b"["


def _decode_structured(df, cols=_STRUCTURED):
    """Turn a JSON-text cell into the list it holds, for the columns that hold lists (a CSV cannot hold a list)."""
    import json
    for c in cols:
        if c in df.columns and df[c].dtype == object:
            def fix(v):
                if isinstance(v, str) and v.lstrip()[:1] in ("[", "{"):
                    try:
                        return json.loads(v)
                    except ValueError:
                        return v
                return v
            df[c] = df[c].map(fix)
    return df


def _from_pandas(df):
    return ray.data.from_pandas(_decode_structured(df))


def _split_text(body: str, how: str) -> List[str]:
    """One file's text as documents: the whole file, its blank-line separated paragraphs, or its lines. Empty pieces are dropped."""
    import re
    if how == "lines":
        parts = body.splitlines()
    elif how == "paragraphs":
        parts = re.split(r"\n\s*\n", body.replace("\r\n", "\n"))
    else:
        parts = [body]
    return [p.strip() for p in parts if p.strip()]


def _read_text(files: List[str], how: str) -> ray.data.Dataset:
    """Plain text files -> rows with one column, ``text``. Each file is read by a Ray task of its own, so a big corpus is never held by one process."""
    if how not in TEXT_SPLITS:
        raise ValueError(f"data.format_options.text_split is {how!r}; use one of {', '.join(TEXT_SPLITS)}")

    def read(batch: dict) -> dict:
        import gzip
        out: List[str] = []
        for f in batch["path"]:
            opener = gzip.open if str(f).lower().endswith(".gz") else open
            with opener(f, "rt", encoding="utf-8", errors="replace") as fh:
                out.extend(_split_text(fh.read(), how))
        return {"text": out}

    paths = ray.data.from_items([{"path": f} for f in files], override_num_blocks=min(len(files), 64))
    ds = paths.map_batches(read, batch_size=1, batch_format="numpy")
    return ds


def _wrap_text_content(row: dict) -> dict:
    """Chat rows for multimodal data: a message whose content is a string becomes a list with one text part, so one column holds one type."""
    for col in _STRUCTURED:
        msgs = row.get(col)
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    m["content"] = [{"type": "text", "text": m["content"]}]
    return row


def _read_jsonl_python(lines: List[str]) -> ray.data.Dataset:
    """JSON lines read with the json module (Arrow's reader fails on a column that is a string in one row and a list in another)."""
    import json

    def parse(batch: dict) -> dict:
        rows = [_wrap_text_content(json.loads(t)) for t in batch["text"] if str(t).strip()]
        return {"messages_json": [json.dumps(r) for r in rows]}

    def expand(batch: dict) -> dict:
        rows = [json.loads(t) for t in batch["messages_json"]]
        cols = sorted({k for r in rows for k in r})
        return {c: [r.get(c) for r in rows] for c in cols}

    return ray.data.read_text(lines).map_batches(parse, batch_format="numpy").map_batches(expand, batch_format="pandas")


def _read_json_files(files: List[str], parts_content: bool) -> ray.data.Dataset:
    """JSON: line-delimited files are read by Ray, whole-array files by pandas, then all are joined."""
    lines = [f for f in files if not _is_json_array(f)]
    arrays = [f for f in files if _is_json_array(f)]
    parts = []
    if lines:
        # ray.data.read_json handles line-delimited JSON (.jsonl and one-row-per-line .json).
        #
        # override_num_blocks targets one block per input file. Note this is
        # a hint, not a guarantee: Ray Data's streaming executor budgets
        # resources across operators and will backpressure reads
        # ("[backpressured:tasks(ResourceBudget)]") regardless, so read
        # concurrency does not scale indefinitely with file count. At ~200
        # files / 54GB it serialises badly; at a few dozen files it is fine.
        # Keep the *input* sized to what training actually consumes rather
        # than relying on read parallelism to absorb an oversized corpus.
        if parts_content:
            parts.append(_read_jsonl_python(lines))
        else:
            parts.append(ray.data.read_json(lines, override_num_blocks=len(lines) if len(lines) > 1 else None))
    if arrays:  # one array per file is read whole, so prefer one row per line for large data
        import pandas as pd
        for f in arrays:
            parts.append(ray.data.from_pandas(pd.read_json(f, compression="infer")))
    dataset = parts[0]
    for extra in parts[1:]:
        dataset = dataset.union(extra)
    return dataset


def _read_csv_files(files: List[str], separator: str) -> ray.data.Dataset:
    """CSV or TSV: every column is read as text so numbers like 007 keep their zeros."""
    import pandas as pd
    frames = [pd.read_csv(f, sep=separator, compression="infer", dtype=str, keep_default_na=False) for f in files]
    return _from_pandas(pd.concat(frames, ignore_index=True))


def _read_arrow_files(files: List[str]) -> ray.data.Dataset:
    """.arrow and .feather are the Arrow IPC file format (or its stream form)."""
    import pandas as pd
    import pyarrow as pa

    def read_one(path):
        with pa.memory_map(path, "r") as source:
            try:
                return pa.ipc.open_file(source).read_all()
            except pa.ArrowInvalid:
                return pa.ipc.open_stream(source).read_all()
    return _from_pandas(pd.concat([read_one(f).to_pandas() for f in files], ignore_index=True))


def _read_saved_hf_dataset(folder: str) -> ray.data.Dataset:
    """A dataset saved with Hugging Face save_to_disk. It must be one split, not a split dictionary."""
    from datasets import DatasetDict, load_from_disk
    saved = load_from_disk(folder)
    if isinstance(saved, DatasetDict):
        names = list(saved.keys())
        raise ValueError(f"{folder} holds several splits ({', '.join(names)}); point data.train_path / val_path at one split's folder, e.g. {folder}/{names[0]}")
    return ray.data.from_pandas(_decode_structured(saved.to_pandas()))


def _read_files(files: List[str], text_split: str = "file", parts_content: bool = False) -> ray.data.Dataset:
    """Read the files with Ray Data, whatever their format: JSONL, JSON arrays, CSV, TSV, Parquet, Arrow, plain text, a saved Hugging Face dataset."""
    kinds = {f: _kind(f) for f in files}
    bad = [f for f, k in kinds.items() if not k]
    if bad:
        raise ValueError(f"unsupported file(s) {bad[:3]}: expected one of {_ALL_EXTS} (optionally .gz), or a Hugging Face dataset folder")
    found = sorted(set(kinds.values()))
    if len(found) > 1 and not (set(found) <= {"json"}):
        raise ValueError(f"mixed formats in one local dataset path ({', '.join(found)}). Keep one format per path.")
    kind = found[0]
    if kind == "text":
        return _read_text(files, text_split)
    if kind == "parquet":
        return ray.data.read_parquet(files)
    if kind == "json":
        return _read_json_files(files, parts_content)
    if kind in ("csv", "tsv"):
        return _read_csv_files(files, "\t" if kind == "tsv" else ",")
    if kind == "arrow":
        return _read_arrow_files(files)
    if kind == "hf":
        return _read_saved_hf_dataset(files[0])
    raise ValueError(f"no supported files found. Expected one of {_ALL_EXTS}.")


# Path resolution per split

def _path_for_split(cfg, split: Optional[str]) -> str:
    """
    Pick which YAML field to read for a given split.

    Only called on the *raw* path (tokenize CLI, or live tokenisation in
    training). When training from a pre-tokenized cache, we never get here.
    """
    data = cfg.data
    train_path = getattr(data, "train_path", None)
    val_path   = getattr(data, "val_path",   None)
    plain_path = getattr(data, "path",       None)

    if split == "val":
        if not val_path:
            raise ValueError(
                "split='val' requested but data.val_path is not set in config."
            )
        return val_path

    chosen = train_path or plain_path
    if not chosen:
        raise ValueError(
            "data.train_path (or data.path) must be set for the local dataset. "
            "Point it at a data file (JSONL, JSON, CSV, TSV, Parquet, Arrow, plain text), a directory, or a glob."
        )
    return chosen


# Registered builders

@register_raw("local", text_col="text")
def _build_raw(cfg, split: Optional[str] = None) -> ray.data.Dataset:
    """Return the raw (un-tokenized) local dataset for a given split."""
    path = _path_for_split(cfg, split)
    files = _resolve_files(path)

    if not files:
        raise FileNotFoundError(f"No files found for path '{path}'.")

    logger.info(
        f"local dataset: split={split!r} path={path!r} "
        f"-> {len(files)} file(s)"
    )
    opts = getattr(cfg.data, "format_options", None) or {}
    multimodal = bool(set(getattr(cfg.data, "modalities", None) or []) - {"text"})
    return _read_files(files, str(opts.get("text_split", "file")), parts_content=multimodal)


@register("local")
def build(cfg, world_size: int = 1) -> ray.data.Dataset:
    """
    Build the tokenized local dataset for the trainer.

    Two paths:
      * cfg.data.tokenized_path set  → load pre-tokenized parquet from disk
                                       (the normal training case). We never
                                       touch train_path here.
      * cfg.data.tokenized_path None → live tokenisation from train_path
                                       (slow; usually you want the
                                       bhaskera-tokenize CLI instead).
    """
    
    if cfg.data.tokenized_path:
        logger.info(
            f"local dataset: loading pre-tokenized cache "
            f"{cfg.data.tokenized_path!r} (world_size={world_size})"
        )
        return load_tokenized(cfg.data.tokenized_path, cfg, world_size)

    # ── Live tokenisation path: needs raw inputs. ────────────────────────
    return tokenize_dataset(_build_raw(cfg), cfg, "text", world_size=world_size)
