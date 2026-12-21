"""Which data a tokenised cache was made from: a fingerprint of the input files, mixed into the cache's name.

The fingerprint is taken from the files' content (SHA-256), with their names relative to the folder given: the same
data finds its cache wherever it is copied, and an edited or replaced file gets a new cache even when its size and
time stay the same. Files up to 64 MiB are read whole; above that the size, the first and last MiB and 16 evenly
spaced 64 KiB pieces are read, so a large corpus is not read in full at every start (after upstream Bhaskera's
source fingerprint).

Caches made before (named from file names, sizes and modification times, legacy_files_signature) are still found.
"""
from __future__ import annotations

import hashlib
import os
from typing import Iterable

_FULL_HASH_MAX = 64 * 1024 * 1024
_MIB = 1024 * 1024
_SAMPLE = 64 * 1024


def _files(paths: Iterable[str]):
    """(name used in the fingerprint, path) for every file; a folder counts every file inside it."""
    for p in sorted(str(x) for x in paths):
        if os.path.isdir(p):
            for dirpath, dirnames, names in os.walk(p):
                dirnames.sort()
                for name in sorted(names):
                    f = os.path.join(dirpath, name)
                    yield os.path.relpath(f, p), f
        else:
            yield os.path.basename(p), p


def content_digest(path: str) -> str:
    size = os.path.getsize(path)
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        if size <= _FULL_HASH_MAX:
            for chunk in iter(lambda: f.read(8 * _MIB), b""):
                h.update(chunk)
        else:
            for off, n in [(0, _MIB), (size - _MIB, _MIB)] + [(size * i // 17, _SAMPLE) for i in range(1, 17)]:
                f.seek(off)
                h.update(f.read(n))
    return h.hexdigest()


def files_signature(paths: Iterable[str]) -> str:
    """16 hex characters for a list of input files and folders, from their content, or '' when there are none."""
    h = hashlib.sha256()
    n = 0
    for name, f in _files(paths):
        h.update(f"{name}|{content_digest(f)}\n".encode())
        n += 1
    return h.hexdigest()[:16] if n else ""


def legacy_files_signature(paths: Iterable[str]) -> str:
    """The fingerprint of older versions: names, sizes and modification times."""
    h = hashlib.sha256()
    n = 0
    for name, f in _files(paths):
        st = os.stat(f)
        h.update(f"{name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
        n += 1
    return h.hexdigest()[:16] if n else ""
