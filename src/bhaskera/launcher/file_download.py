"""Download a dataset version or a model folder from the page to the user's own computer.

The page first asks for a ticket with a normal page request (POST, with the page's header), then opens
``api/files?t=<ticket>`` as a plain link so that the browser saves the file itself. A ticket names one folder the page
lists, works once and only for a short time, so a link from another web site cannot fetch anything.
A folder is sent as an uncompressed .tar, written as it is read (nothing large is held in memory); a single file as it is.
"""
from __future__ import annotations

import os
import re
import secrets
import tarfile
import threading
import time
from pathlib import Path
from typing import BinaryIO, Optional

TICKET_S = 120                     # seconds a ticket stays valid: the browser opens it right away
CHUNK = 2**20                      # bytes per write while sending a single file


class Tickets:
    """One-time tickets for downloads: token -> (path, name, expiry)."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._open: dict[str, tuple[str, str, float]] = {}

    def issue(self, path: str, name: str) -> str:
        """A new ticket for this path; old tickets that ran out are dropped."""
        token = secrets.token_urlsafe(24)
        now = self._clock()
        with self._lock:
            self._open = {t: v for t, v in self._open.items() if v[2] > now}
            self._open[token] = (path, name, now + TICKET_S)
        return token

    def take(self, token: str) -> Optional[tuple[str, str]]:
        """(path, name) for a valid ticket, used up by this call; None for an unknown or old one."""
        with self._lock:
            got = self._open.pop(token or "", None)
        if got is None or got[2] <= self._clock():
            return None
        return got[0], got[1]


def file_name(name: str, path: str) -> str:
    """The name the browser saves: the list name, plus .tar for a folder or the file's own extension."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "download"
    if os.path.isdir(path):
        return safe + ".tar"
    return safe + (Path(path).suffix if not safe.endswith(Path(path).suffix) else "")


def is_hidden(relative: Path) -> bool:
    """Hidden files and folders (.cache, .git) stay behind, as uploads leave them behind."""
    return any(part.startswith(".") for part in relative.parts)


def write_tar(folder: str, out: BinaryIO) -> None:
    """Write the folder to ``out`` as a stream-mode tar, under the folder's own name."""
    root = Path(folder)
    with tarfile.open(fileobj=out, mode="w|") as tar:
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if is_hidden(relative) or not (path.is_file() or path.is_dir()) or path.is_symlink():
                continue
            tar.add(str(path), arcname=str(Path(root.name) / relative), recursive=False)


def write_file(path: str, out: BinaryIO) -> None:
    """Copy one file to ``out`` in pieces."""
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                return
            out.write(block)
