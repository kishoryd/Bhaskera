"""Read training rows from any file type the trainer accepts, so the data tools work on all of them.

    for number, row, raw in iter_rows("data/train.parquet"): ...

``row`` is a dict (or None when the record cannot be read) and ``raw`` is the row as one JSON line, which is what the
tools write out. The types are the ones the trainer reads (``data/datasets/local_chat.py``):

    .jsonl / .ndjson / .json     one row per line, or one JSON array of rows
    .csv / .tsv                  a cell holding a list (``messages``, ``conversations``) as JSON text becomes the list
    .parquet / .arrow / .feather needs ``pyarrow`` (present in the training environment)
    .txt / .md                   each file, paragraph or line becomes {"text": ...}
    any of the above + .gz       read through gzip
    a folder or a glob           every supported file in it, in name order (a README next to data files is ignored)

Nothing here needs Ray, pandas or a GPU; only Parquet and Arrow need ``pyarrow``.
"""
from __future__ import annotations

import csv
import glob as _glob
import gzip
import io
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator, Optional

JSON_EXTS = (".jsonl", ".ndjson", ".json")
CSV_EXTS = (".csv",)
TSV_EXTS = (".tsv",)
PARQUET_EXTS = (".parquet", ".pq")
ARROW_EXTS = (".arrow", ".feather")
TEXT_EXTS = (".txt", ".text", ".md")
STRUCTURED = ("messages", "conversations")          # columns that hold a list; a CSV cell holds it as JSON text
TEXT_SPLITS = ("file", "paragraphs", "lines")
_ARROW_BATCH = 2048                                  # rows converted to Python at a time when reading Parquet / Arrow

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


class RowsError(Exception):
    """A file that cannot be read, in words for the person who gave it."""


def _base(name: str) -> str:
    name = name.lower()
    return name[:-3] if name.endswith(".gz") else name


def kind_of(name: str) -> str:
    """json | csv | tsv | parquet | arrow | text, or '' when the type is not supported."""
    b = _base(str(name))
    for kind, exts in (("json", JSON_EXTS), ("csv", CSV_EXTS), ("tsv", TSV_EXTS), ("parquet", PARQUET_EXTS),
                       ("arrow", ARROW_EXTS), ("text", TEXT_EXTS)):
        if b.endswith(exts):
            return kind
    return ""



_DOC_NAMES = ("readme", "license", "licence", "notice", "changelog", "citation", "authors", "contributing")


def _is_doc(path) -> bool:
    """A dataset's documentation (README.md, LICENSE, a .md card), not data: skipped in a folder that also has data files."""
    from pathlib import Path as _P
    name = _P(str(path)).name.lower()
    return name.endswith(".md") or name.split(".")[0] in _DOC_NAMES

HUB_METADATA = ("dataset_info.json", "dataset_infos.json", "state.json", "dataset_dict.json")


def resolve(path: str | Path) -> list[Path]:
    """The files behind a path: the file itself, every supported file in a folder, or the files a glob matches."""
    p = Path(path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file() and kind_of(f.name) and ".cache" not in f.relative_to(p).parts)
        if any(kind_of(f.name) not in ("text", "json") for f in files):     # Hugging Face's own description files beside the data
            files = [f for f in files if f.name.lower() not in HUB_METADATA]
        if any(kind_of(f.name) != "text" for f in files):       # a downloaded dataset folder has a README.md: not data
            files = [f for f in files if not (kind_of(f.name) == "text" and _is_doc(f))]
            loose = [f.name for f in files if kind_of(f.name) == "text"]
            if loose:                                            # the trainer refuses this mix too: say so here, before the data is cleaned
                raise RowsError(f"{path} mixes plain text files ({', '.join(loose[:3])}) with structured data files: move them to their own folder")
        if not files:
            raise RowsError(f"{path} has no supported files (JSONL, JSON, CSV, TSV, Parquet, Arrow, text; each may end in .gz)")
        return files
    matches = sorted(Path(m) for m in _glob.glob(str(path)) if Path(m).is_file())
    if not matches:
        raise RowsError(f"{path} matched no files")
    return matches


def _open_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace", newline="")
    return open(path, encoding="utf-8", errors="replace", newline="")


def _dump(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, default=str)


def _array_items(f, path: Path, chunk: int = 1 << 20) -> Iterator[Any]:
    """The items of a top-level JSON array, read a chunk at a time: memory holds one item and one chunk, not the whole file.
    ``f`` is positioned just after the opening '['."""
    dec = json.JSONDecoder()
    buf, pos, eof = "", 0, False
    while True:
        while True:                                             # skip spaces and the comma between items, reading more when the buffer runs out
            while pos < len(buf) and (buf[pos].isspace() or buf[pos] == ","):
                pos += 1
            if pos < len(buf) or eof:
                break
            more = f.read(chunk)
            buf, pos, eof = more, 0, not more
        if pos >= len(buf):
            raise RowsError(f"{path.name}: not valid JSON (the array is not closed with ']')")
        if buf[pos] == "]":
            return
        while True:
            try:
                item, end = dec.raw_decode(buf, pos)
                if end == len(buf) and not eof:                 # a number cut by the chunk edge ("12" of "123") decodes too early: read on first
                    raise ValueError("item reaches the end of the buffer")
                break
            except ValueError as e:
                if eof:
                    raise RowsError(f"{path.name}: not valid JSON ({e})")
                more = f.read(chunk)                            # the item continues in the next chunk
                buf, pos, eof = buf[pos:] + more, 0, not more
        yield item
        buf, pos = buf[end:], 0


def _json_rows(path: Path) -> Iterator[tuple[Optional[dict], str]]:
    with _open_text(path) as f:
        head = f.read(1)
        while head and head.isspace():
            head = f.read(1)
        if head == "[":                                       # one JSON array of rows: streamed item by item
            for item in _array_items(f, path):
                yield (item, _dump(item)) if isinstance(item, dict) else (None, str(item))
            return
    with _open_text(path) as f:                               # JSON lines: one line in memory at a time
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            yield (row, line) if isinstance(row, dict) else (None, line)


def _decode_cell(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _delimited_rows(path: Path, delimiter: str) -> Iterator[tuple[Optional[dict], str]]:
    with _open_text(path) as f:
        for record in csv.DictReader(f, delimiter=delimiter):
            row = {k: (_decode_cell(v) if k in STRUCTURED else v) for k, v in record.items() if k is not None}
            yield row, _dump(row)


def _arrow_rows(path: Path, kind: str) -> Iterator[tuple[Optional[dict], str]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise RowsError(f"{path.name}: reading {kind} needs the 'pyarrow' package (it is in the training environment: load the module first)")
    if kind == "parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=_ARROW_BATCH):       # a batch at a time, not the whole file
            for row in batch.to_pylist():
                yield row, _dump(row)
        return
    try:
        reader = pa.ipc.open_file(str(path))
        batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
    except pa.ArrowInvalid:
        batches = iter(pa.ipc.open_stream(str(path)))
    for batch in batches:
        for row in batch.to_pylist():
            yield row, _dump(row)


def split_text(body: str, how: str) -> list[str]:
    """One file's text as documents: the whole file, its blank-line separated paragraphs, or its lines. Empty pieces are dropped."""
    if how == "lines":
        parts = body.splitlines()
    elif how == "paragraphs":
        parts = re.split(r"\n\s*\n", body.replace("\r\n", "\n"))
    else:
        parts = [body]
    return [p.strip() for p in parts if p.strip()]


def _text_rows(path: Path, how: str) -> Iterator[tuple[Optional[dict], str]]:
    with _open_text(path) as f:
        body = f.read()
    for piece in split_text(body, how):
        row = {"text": piece}
        yield row, _dump(row)


def iter_rows(path: str | Path, text_split: str = "paragraphs") -> Iterator[tuple[int, Optional[dict], str]]:
    """(number, row or None, the row as a JSON line) for every record in the file, folder or glob, numbered from 1."""
    if text_split not in TEXT_SPLITS:
        raise RowsError(f"text_split must be one of {', '.join(TEXT_SPLITS)}")
    number = 0
    for f in resolve(path):
        kind = kind_of(f.name)
        if kind == "json":
            gen = _json_rows(f)
        elif kind == "csv":
            gen = _delimited_rows(f, ",")
        elif kind == "tsv":
            gen = _delimited_rows(f, "\t")
        elif kind in ("parquet", "arrow"):
            gen = _arrow_rows(f, kind)
        elif kind == "text":
            gen = _text_rows(f, text_split)
        else:
            raise RowsError(f"{f.name}: this file type is not supported (JSONL, JSON, CSV, TSV, Parquet, Arrow, text; each may end in .gz)")
        for row, raw in gen:
            number += 1
            yield number, row, raw
