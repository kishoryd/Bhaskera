"""Path suggestions for the page's path boxes: typing a path by hand (or copying it from a terminal) is the slow part of a form.

An empty box offers the usual starting folders; a typed path offers what is inside the folder typed so far. Only names are listed, never
file contents, and only what the page's own user can already see. Hidden entries appear only when the typed name starts with a dot.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

DATA_EXT = (".jsonl", ".json", ".csv", ".tsv", ".parquet", ".arrow", ".txt", ".gz", ".jsonl.gz")
MAX_RESULTS = 60
MAX_SCAN = 5000


def starts(kit: Optional[Path], env: dict) -> list[str]:
    """The folders an empty box offers: the run folder, home, scratch and the shared model and data folders, when they exist."""
    user = env.get("USER", "")
    found: list[str] = []
    for p in (str(kit) if kit else "", os.path.expanduser("~"), env.get("SCRATCH", ""), f"/scratch/{user}" if user else "",
              env.get("BHASKERA_DATA", ""), env.get("BHASKERA_MODELS", "")):
        if p and os.path.isdir(p):
            q = os.path.realpath(p).rstrip("/") + "/"
            if q not in found:
                found.append(q)
    return found


def suggest(prefix: str, kind: str, start_dirs: Iterable[str]) -> list[str]:
    """Up to MAX_RESULTS paths that complete ``prefix``: folders end with '/'. ``kind`` is dir (folders only), data (folders and data files)
    or file (folders and every file)."""
    prefix = (prefix or "").strip()
    if not prefix:
        return list(start_dirs)[:MAX_RESULTS]
    shown = prefix
    full = os.path.expanduser(prefix)
    if full.endswith("/"):
        folder, part = full, ""
    else:
        folder, part = os.path.dirname(full) or "/", os.path.basename(full)
    base_shown = shown if shown.endswith("/") else shown[: len(shown) - len(part)]
    dirs, files = [], []
    try:
        with os.scandir(folder) as it:
            for n, e in enumerate(it):
                if n >= MAX_SCAN:
                    break
                name = e.name
                if name.startswith(".") and not part.startswith("."):
                    continue
                if not name.lower().startswith(part.lower()):
                    continue
                try:
                    is_dir = e.is_dir()
                except OSError:
                    continue
                if is_dir:
                    dirs.append(base_shown + name + "/")
                elif kind == "file" or (kind == "data" and name.lower().endswith(DATA_EXT)):
                    files.append(base_shown + name)
    except OSError:
        return []
    return (sorted(dirs, key=str.lower) + sorted(files, key=str.lower))[:MAX_RESULTS]
