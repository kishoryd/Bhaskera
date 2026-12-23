"""Training on several tokenised datasets at once (``data.mix``), each with its own share of the training rows.

    data:
      mix:
        - {path: /data/cache/chat_train,    weight: 70}
        - {path: /data/cache/medical_train, weight: 30}

An epoch has as many rows as all the datasets together. With weights, each dataset fills its share of them: a small one is read
several times, a large one only in part. Without weights every row is read once, so each dataset counts by its size. The rows are
spread evenly: every stretch of the training sees the same shares.

Nothing heavy is imported here: the login-node checks and the dashboard use this file too.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

REPEAT_NOTE = 10            # a dataset read more often than this in one epoch is worth a warning
_NEEDED = ("input_ids", "attention_mask", "labels")


class MixError(ValueError):
    """A mix that cannot be trained on, in words."""


def _get(data: Any, key: str) -> Any:
    return data.get(key) if isinstance(data, dict) else getattr(data, key, None)


def entries(raw: Any) -> list[dict]:
    """[{path, weight}] from data.mix as written in a recipe; weight is None when no dataset has one."""
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        raise MixError("data.mix is a list of datasets, each with a path and a weight")
    out = []
    for i, e in enumerate(raw, 1):
        e = {"path": e} if isinstance(e, str) else e
        if not isinstance(e, dict) or not isinstance(e.get("path"), str) or not e["path"].strip():
            raise MixError(f"data.mix: dataset {i} has no path")
        extra = sorted(set(e) - {"path", "weight"})
        if extra:
            raise MixError(f"data.mix: dataset {i} has an unknown setting {extra[0]!r}; it takes path and weight")
        w = e.get("weight")
        if w is not None:
            try:
                w = float(w)
            except (TypeError, ValueError):
                w = math.nan
            if isinstance(e["weight"], bool) or not math.isfinite(w) or w <= 0:
                raise MixError(f"data.mix: the weight of dataset {i} must be a number above 0, not {e['weight']!r}")
        out.append({"path": e["path"].strip(), "weight": w})
    given = sum(e["weight"] is not None for e in out)
    if given not in (0, len(out)):
        raise MixError("data.mix: give every dataset a weight, or none of them")
    same = [e["path"] for i, e in enumerate(out) if e["path"].rstrip("/") in {x["path"].rstrip("/") for x in out[:i]}]
    if same:
        raise MixError(f"data.mix: {same[0]} is listed twice; give it one larger weight instead")
    return out


def train_paths(data: Any) -> list[str]:
    """The tokenised training folders of a recipe's data section (a dict or the loaded config): one, several or none."""
    mix = entries(_get(data, "mix"))
    if mix:
        return [e["path"] for e in mix]
    one = _get(data, "tokenized_path")
    return [one] if isinstance(one, str) and one else []


def row_groups(path: str) -> list[tuple[str, int, int]]:
    """(file, row group, rows) of a tokenised folder, in the order they are read."""
    import pyarrow.parquet as pq
    out = []
    for f in sorted(Path(path).glob("*.parquet")):
        meta = pq.ParquetFile(str(f), memory_map=False).metadata
        out += [(str(f), g, meta.row_group(g).num_rows) for g in range(meta.num_row_groups)]
    if not sum(n for _, _, n in out):
        raise MixError(f"data.mix: {path} holds no tokenised rows")
    return out


def _columns(path: str) -> list[str]:
    import pyarrow.parquet as pq
    return pq.ParquetFile(str(sorted(Path(path).glob("*.parquet"))[0]), memory_map=False).schema_arrow.names


def _media(path: str) -> Any:
    try:
        return (json.loads((Path(path) / "metadata.json").read_text()).get("format_options") or {}).get("media")
    except (OSError, ValueError, AttributeError):
        return None


def check_together(paths: list[str]) -> None:
    """The datasets must hold the same kind of rows."""
    first = None
    for p in paths:
        if not any(Path(p).glob("*.parquet")):
            raise MixError(f"data.mix: {p} is not a tokenised folder (no Parquet files)")
        have = _columns(p)
        lacking = [c for c in _NEEDED if c not in have]
        if lacking:
            raise MixError(f"data.mix: {p} has no {lacking[0]} column; tokenise that data with ExaAI")
        kind = (set(have) - {"position_ids"}, json.dumps(_media(p), sort_keys=True))
        if first is None:
            first = kind
        elif kind[0] != first[0]:
            raise MixError(f"data.mix: {paths[0]} and {p} hold different kinds of rows (text only and with media cannot be mixed)")
        elif kind[1] != first[1]:
            raise MixError(f"data.mix: {paths[0]} and {p} were tokenised with different picture, video or audio settings")


def plan(mix: list[dict], rows: Optional[list[int]] = None) -> list[dict]:
    """What each dataset gives to one epoch: [{path, weight, rows, take, share, times}]."""
    rows = rows if rows is not None else [sum(n for _, _, n in row_groups(e["path"])) for e in mix]
    total = sum(rows)
    weights = [e["weight"] if e["weight"] is not None else n for e, n in zip(mix, rows)]
    return [{**e, "rows": n, "take": (take := n if e["weight"] is None else max(1, round(total * w / sum(weights)))),
             "share": w / sum(weights), "times": take / n} for e, n, w in zip(mix, rows, weights)]


def describe(steps: list[dict]) -> list[str]:
    """One line per dataset, for logs and checks."""
    out = []
    for s in steps:
        how = "every row once" if s["take"] == s["rows"] else f"each row about {s['times']:.1f} times" if s["times"] > 1 else f"{s['times']:.0%} of its rows"
        out.append(f"{Path(s['path']).name}: {s['share']:.1%} of the training, {s['take']:,} of {s['rows']:,} rows an epoch ({how})"
                   if s["take"] <= s["rows"] else f"{Path(s['path']).name}: {s['share']:.1%} of the training, {s['rows']:,} rows, {how} an epoch")
    return out


def window(rows: int, take: int, part: int, parts: int) -> list[tuple[int, int]]:
    """The [start, stop) row ranges one dataset gives to piece ``part`` of ``parts``. A dataset read in part is read all along its length."""
    first, last = part * take // parts, (part + 1) * take // parts
    n = last - first
    if n <= 0:
        return []
    if take <= rows:
        start = part * rows // parts
        return [(start, start + n)]
    out, at = [], first % rows
    while n > 0:
        stop = min(rows, at + n)
        out.append((at, stop))
        n, at = n - (stop - at), 0
    return out


def read_rows(groups: list[tuple[str, int, int]], start: int, stop: int, columns: list[str]):
    """Rows [start, stop) of a tokenised folder as an Arrow table; only the row groups that hold them are read."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    parts, at = [], 0
    for f, g, n in groups:
        lo, hi = max(start, at), min(stop, at + n)
        if lo < hi:
            t = pq.ParquetFile(f, memory_map=False).read_row_group(g, columns=columns, use_threads=False).select(columns)
            parts.append(t.slice(lo - at, hi - lo))
        at += n
        if at >= stop:
            break
    return pa.concat_tables(parts, promote_options="permissive")


def piece(sources: list[dict], part: int, parts: int, seed: int, columns: list[str]):
    """Piece ``part`` of the mixed epoch: every dataset's share of it, shuffled together the same way every time.
    ``sources``: [{groups, rows, take}]."""
    import numpy as np
    import pyarrow as pa
    tables = [read_rows(s["groups"], a, b, columns) for s in sources for a, b in window(s["rows"], s["take"], part, parts)]
    if not tables:
        return None
    t = pa.concat_tables(tables, promote_options="permissive").combine_chunks()
    return t.take(pa.array(np.random.default_rng([seed, part]).permutation(t.num_rows)))
