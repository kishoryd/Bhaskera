"""Read records of a data folder in a separate Python process, for the dashboard.

The dashboard's request threads never open Parquet or Arrow files themselves: pyarrow can crash a threaded server process outright,
and that would close the dashboard. Here a crash only fails the one request.

    python -m bhaskera.launcher.peek rows <path> <offset> <count>     a page of records, as JSON
    python -m bhaskera.launcher.peek describe <path>                  {"layout": ..., "rows": ...}
    python -m bhaskera.launcher.peek media <path> <row> <column> <out> one picture, sound or video of a record, written to <out>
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


MEDIA_MAX = 64 * 2**20          # larger files are not previewed
MEDIA_EXT = {
    "image": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"},
    "audio": {".mp3", ".wav", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".opus"},
    "video": {".mp4", ".webm", ".mov", ".m4v", ".ogv"},
}
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
        ".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg", ".oga": "audio/ogg", ".m4a": "audio/mp4",
        ".aac": "audio/aac", ".opus": "audio/ogg", ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".m4v": "video/mp4",
        ".ogv": "video/ogg"}


def _sniff(head: bytes) -> Optional[str]:
    """The file type from its first bytes, for media without a usable name."""
    if head[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return ".wav"
    if head[:2] == b"BM":
        return ".bmp"
    if head[:4] == b"fLaC":
        return ".flac"
    if head[:4] == b"OggS":
        return ".ogg"
    if head[:3] == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"
    if head[4:8] == b"ftyp":
        return ".m4a" if head[8:11] == b"M4A" else ".mp4"
    if head[:4] == b"\x1aE\xdf\xa3":
        return ".webm"
    return None


def _ext_kind(ext: str) -> Optional[str]:
    return next((k for k, exts in MEDIA_EXT.items() if ext in exts), None)


def _media_ref(x: Any, depth: int = 0):
    """(kind, embedded bytes or None, file name or None) when a cell holds a picture, a sound or a video; else None.
    Hugging Face stores media as {"bytes": ..., "path": ...}; JSONL rows usually give a path, or a list of paths (the first is shown).
    Chat rows keep media inside the messages, as {"type": "image", "image": <path or bytes>}; the first one found is shown."""
    if depth > 5:
        return None
    if isinstance(x, (list, tuple)):
        for item in list(x)[:64]:
            ref = _media_ref(item, depth + 1)
            if ref:
                return ref
        return None
    if isinstance(x, dict):
        t = x.get("type")
        if t in MEDIA_EXT and t in x:                                   # a part of a chat message
            ref = _media_ref(x[t], depth + 1)
            if not ref and isinstance(x[t], str) and len(x[t]) < 1024 and "\n" not in x[t]:
                ref = (t, None, x[t])                                   # trust the part's type when the name has no known ending
            return ref
        if isinstance(x.get("content"), (list, tuple)):
            return _media_ref(x["content"], depth + 1)
    if isinstance(x, (bytes, bytearray)):
        ext = _sniff(bytes(x[:16])) or ""
        return (_ext_kind(ext), bytes(x), None) if _ext_kind(ext) else None
    data, name = None, None
    if isinstance(x, dict) and (isinstance(x.get("bytes"), (bytes, bytearray)) or isinstance(x.get("path"), str)):
        data = bytes(x["bytes"]) if isinstance(x.get("bytes"), (bytes, bytearray)) else None
        name = x.get("path") if isinstance(x.get("path"), str) else None
    elif isinstance(x, str) and len(x) < 1024 and "\n" not in x:
        name = x
    else:
        return None
    ext = os.path.splitext(name or "")[1].lower()
    if not _ext_kind(ext) and data:
        ext = _sniff(data[:16]) or ""
    kind = _ext_kind(ext)
    return (kind, data, name) if kind else None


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


def _records(path: str):
    """(number, row, raw) of a data file or folder; a folder of pictures per class gives one row per picture."""
    from bhaskera import dataparts
    pics = dataparts.picture_records(path)
    if pics is not None:
        return ((n, r, json.dumps(r)) for n, r in enumerate(pics, 1))
    from . import rows_io
    return rows_io.iter_rows(path)


def page(path: str, start: int, count: int) -> dict:
    """Records start+1 .. start+count of the folder or file, long values cut short."""
    rows: list[dict] = []
    columns: list[str] = []
    more = False
    for number, row, raw in _records(path):
        if number <= start:
            continue
        if len(rows) == count:
            more = True
            break
        rows.append({"#": number, "unreadable": _short(raw)} if row is None else {"#": number, **{k: _short(v) for k, v in row.items()}})
        if row is not None:
            media = {k: ref[0] for k, ref in ((k, _media_ref(v)) for k, v in row.items()) if ref}
            if media:
                rows[-1]["_media"] = media          # columns the page can preview (a picture, a sound or a video)
        for k in rows[-1]:
            if k not in columns and k != "_media":
                columns.append(k)
    return {"columns": columns, "rows": rows, "more": more}


def extract(path: str, number: int, column: str, out: str) -> dict:
    """Write the picture, sound or video in record <number>, column <column>, to <out>. A path in the record is looked up as given
    (absolute) or next to the data files; only files that really are media of a known type, and not too large, are written."""
    from . import rows_io
    cell = None
    for n, row, _raw in _records(path):
        if n == number:
            cell = row.get(column) if isinstance(row, dict) else None
            break
        if n > number:
            break
    ref = _media_ref(cell)
    if not ref:
        return {"error": "there is no picture, sound or video in that cell"}
    kind, data, name = ref
    if data is None:
        base = Path(path)
        dirs = [base if base.is_dir() else base.parent]
        try:
            dirs += [f.parent for f in rows_io.resolve(path)]
        except Exception:
            pass
        from bhaskera import media_paths                 # a path gone stale (the data folder moved) is looked for next to the data
        f = next((Path(c) for c in media_paths.candidates(name, [str(d) for d in dirs]) if os.path.isfile(c)), None)
        if f is None:
            return {"error": f"{name} was not found next to the data"}
        if f.stat().st_size > MEDIA_MAX:
            return {"error": f"{f.name} is {_size(f.stat().st_size)}, too large to preview here"}
        data = f.read_bytes()
    if len(data) > MEDIA_MAX:
        return {"error": f"this file is {_size(len(data))}, too large to preview here"}
    ext = os.path.splitext(name or "")[1].lower()
    sniffed = _sniff(data[:16])
    if sniffed and _ext_kind(sniffed) == kind:
        ext = ext if _ext_kind(ext) == kind else sniffed
    elif kind == "image" and not sniffed:
        return {"error": "the file does not look like a picture"}
    if ext not in MIME:
        return {"error": "this type of file cannot be previewed"}
    Path(out).write_bytes(data)
    return {"kind": kind, "mime": MIME[ext], "size": len(data), "name": os.path.basename(name or "") or f"media{ext}"}


def media(path: str, number: int, column: str, out: str, timeout: float = 120) -> dict:
    return _child(["media", str(path), str(int(number)), str(column), str(out)], timeout)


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
        elif a[:1] == ["media"] and len(a) == 5:
            result = extract(a[1], int(a[2]), a[3], a[4])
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
