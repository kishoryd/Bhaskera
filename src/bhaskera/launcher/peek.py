"""Read records of a data folder in a separate Python process, for the dashboard.

The dashboard's request threads never open Parquet or Arrow files themselves: pyarrow can crash a threaded server process outright,
and that would close the dashboard. Here a crash only fails the one request.

    python -m bhaskera.launcher.peek rows <path> <offset> <count>     a page of records, as JSON
    python -m bhaskera.launcher.peek describe <path>                  {"layout": ..., "rows": ...}
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional


class PeekError(Exception):
    pass


def _size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 2**20 else f"{n / 2**20:.1f} MB"


def _short(x: Any) -> Any:
    if isinstance(x, str):
        return x if len(x) <= 400 else x[:400] + "…"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(str(i) for i in list(x)[:20]) + (", …" if len(x) > 20 else "") + f"]  ({len(x)} items)"
    if isinstance(x, dict):
        if isinstance(x.get("bytes"), (bytes, bytearray)) or (x.keys() <= {"bytes", "path"} and x.get("path")):
            size = len(x["bytes"]) if isinstance(x.get("bytes"), (bytes, bytearray)) else 0
            return f"<file {x.get('path') or ''}{', ' if x.get('path') and size else ''}{_size(size) if size else ''}>".replace("< ", "<")
        return _short(json.dumps(x, ensure_ascii=False, default=str))
    if isinstance(x, (bytes, bytearray)):
        return f"<{_size(len(x))}>"
    return x if x is None or isinstance(x, (int, float, bool)) else str(x)


def page(path: str, start: int, count: int) -> dict:
    """Records start+1 .. start+count of the folder or file, long values cut short."""
    from . import rows_io
    rows: list[dict] = []
    columns: list[str] = []
    more = False
    for number, row, raw in rows_io.iter_rows(path):
        if number <= start:
            continue
        if len(rows) == count:
            more = True
            break
        rows.append({"#": number, "unreadable": _short(raw)} if row is None else {"#": number, **{k: _short(v) for k, v in row.items()}})
        for k in rows[-1]:
            if k not in columns:
                columns.append(k)
    return {"columns": columns, "rows": rows, "more": more}


def _child(args: list[str], timeout: float) -> dict:
    package_root = str(Path(__file__).resolve().parent.parent.parent)      # the folder holding the bhaskera package, nothing else
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (package_root, os.environ.get("PYTHONPATH", "")) if p))
    try:
        out = subprocess.run([sys.executable, "-m", "bhaskera.launcher.peek", *args], capture_output=True, text=True,
                             timeout=timeout, env=env, cwd="/")
    except subprocess.TimeoutExpired:
        raise PeekError("reading the data took too long")
    except OSError as e:
        raise PeekError(f"could not read the data: {e}")
    lines = out.stdout.strip().splitlines()
    try:
        result = json.loads(lines[-1]) if lines else None
    except ValueError:
        result = None
    if not isinstance(result, dict):
        raise PeekError("the data could not be read (the reader stopped unexpectedly)")
    if result.get("error"):
        raise PeekError(result["error"])
    return result


def rows(path: str, start: int, count: int, timeout: float = 120) -> dict:
    return _child(["rows", str(path), str(int(start)), str(int(count))], timeout)


def describe(path: str, timeout: float = 120) -> dict:
    """{"layout", "rows"} of a raw data folder; both None when it cannot be told."""
    try:
        return _child(["describe", str(path)], timeout)
    except PeekError:
        return {"layout": None, "rows": None}


def main(argv: Optional[list[str]] = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    try:
        if a[:1] == ["rows"] and len(a) == 4:
            result = page(a[1], int(a[2]), int(a[3]))
        elif a[:1] == ["describe"] and len(a) == 2:
            from .. import dataversions
            p = Path(a[1])
            result = {"layout": dataversions.layout_of(p), "rows": dataversions._count_rows(p)}
        else:
            result = {"error": "usage: peek rows <path> <offset> <count> | peek describe <path>"}
    except Exception as e:                       # rows_io.RowsError and anything else: one line the page can show
        result = {"error": str(e)[:400]}
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
