"""Finding a dataset's pictures, sounds and videos again after a folder has moved.

Rows name their media by path. When the data folder is moved or copied, absolute paths in the rows go stale and
relative paths depend on where the job runs. ``find`` keeps the path when the file is there, and otherwise looks for
it next to the data: a relative path inside each search folder, and an absolute one by its last parts (for example
``images/0001.png`` or ``images/vqav2/0001.png`` inside the data folder, or ``pokemon/images/0001.png`` one level up,
where several datasets share media). Nothing here imports more than the standard library, so login-node tools can use it too.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Sequence


def candidates(path: str, roots: Iterable[str]) -> list[str]:
    """Where to look for <path>, most likely first."""
    roots = [str(r) for r in dict.fromkeys(r for r in roots if r)]
    if os.path.isabs(path):
        parts = Path(path).parts[1:]
        out = [path]
        if len(parts) >= 2:
            out += [os.path.join(r, *parts[-2:]) for r in roots]
        if len(parts) >= 3:                                        # media one folder deeper (images/vqav2/0001.jpg)
            out += [os.path.join(r, *parts[-3:]) for r in roots]
            out += [os.path.join(os.path.dirname(r.rstrip("/")), *parts[-3:]) for r in roots]
        return list(dict.fromkeys(out))
    up = [os.path.dirname(r.rstrip("/")) for r in roots]          # a split part in _splits/held or train/: its pictures sit beside the parts
    return list(dict.fromkeys([os.path.join(r, path) for r in roots] + [os.path.join(u, path) for u in up + [os.path.dirname(u) for u in up] if u]))


def find(path: str, roots: Iterable[str] = ()) -> str:
    """The path where the file really is; the path unchanged when it is a URL or cannot be found (so the
    usual 'file not found' error still names what the row asked for)."""
    if not path or "://" in path:
        return path
    path = os.path.expanduser(path)
    if os.path.isfile(path):                         # as given (a relative path: from where the job runs)
        return path
    for c in candidates(path, roots):
        if os.path.isfile(c):
            return c
    return path


def data_folders(paths: Sequence[Optional[str]]) -> list[str]:
    """The folders holding the given data files, folders or globs (remote sources are skipped)."""
    out: list[str] = []
    for p in paths:
        if not p or "://" in str(p):
            continue
        p = os.path.expanduser(str(p))
        if any(ch in p for ch in "*?["):
            out.append(os.path.dirname(p.split("*")[0].split("?")[0].split("[")[0]) or ".")
        elif os.path.isdir(p):
            out.append(p)
        else:
            out.append(os.path.dirname(p) or ".")
    return list(dict.fromkeys(out))


def search_roots(cfg) -> list[str]:
    """Folders to look in for a training config: media_root first, then the folders of the training and validation data."""
    d = getattr(cfg, "data", cfg)
    first = getattr(d, "media_root", None) or getattr(d, "image_root", None)
    return list(dict.fromkeys(([os.path.expanduser(first)] if first else [])
                              + data_folders([getattr(d, "train_path", None), getattr(d, "val_path", None)])))
