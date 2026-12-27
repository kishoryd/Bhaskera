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


def hidden_roots(env: dict) -> list[str]:
    """Folders never offered: where the software is installed (the module's own files, not the user's)."""
    out = []
    home = env.get("BHASKERA_HOME", "")
    for p in (home, os.path.dirname(home.rstrip("/")) if home else "", env.get("BHASKERA_DIR", ""), os.path.dirname(os.path.dirname(home.rstrip("/"))) if home else ""):
        if p and p not in ("/", "/home", "/scratch") and os.path.isabs(p):
            out.append(os.path.realpath(p).rstrip("/") + "/")
    return out


def starts(kit: Optional[Path], env: dict) -> list[str]:
    """The folders an empty box offers: your home folder and your scratch folder, nothing else."""
    from .. import paths
    user = env.get("USER", "")
    prof = paths._profile_runs_folder(env)
    scratch = [env.get("SCRATCH", ""), f"/scratch/{user}" if user else "", str(prof.parent) if prof else ""]
    found: list[str] = []
    home = os.path.realpath(os.path.expanduser("~")).rstrip("/") + "/"
    if os.path.isdir(home):
        found.append(home)
    for p in scratch:
        if p and os.path.isdir(p):
            q = os.path.realpath(p).rstrip("/") + "/"
            if q not in found and not q.startswith(home):
                found.append(q)
                break                                                     # one scratch folder
    return found


def suggest(prefix: str, kind: str, start_dirs: Iterable[str], hide: Iterable[str] = (), shared: Iterable[str] = ()) -> list[str]:
    """Up to MAX_RESULTS paths that complete ``prefix``: folders end with '/'. ``kind`` is dir (folders only), data (folders and data files)
    or file (folders and every file). Folders under ``hide`` are left out, except the ``shared`` folders (models and data offered to
    everyone, often kept next to the install), what is inside them and the folders that lead to them."""
    shared = [os.path.realpath(p).rstrip("/") + "/" for p in shared]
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
                    real = os.path.realpath(os.path.join(folder, name)).rstrip("/") + "/"
                    if any(real.startswith(h) for h in hide) and not any(real.startswith(a) or a.startswith(real) for a in shared):
                        continue                                          # the software's own install folders
                    if not os.access(os.path.join(folder, name), os.R_OK | os.X_OK):
                        continue                                          # someone else's folder you cannot open
                    dirs.append(base_shown + name + "/")
                elif kind == "file" or (kind == "data" and name.lower().endswith(DATA_EXT)):
                    files.append(base_shown + name)
    except OSError:
        return []
    return (sorted(dirs, key=str.lower) + sorted(files, key=str.lower))[:MAX_RESULTS]
