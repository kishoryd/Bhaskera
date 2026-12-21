"""When each stage of a job happened, for the dashboard's Timeline tab.

The job script sets BHASKERA_TIMELINE to a small file next to the job log (logs/timeline_<job id>.tsv). The job script and
the trainer (rank 0) each add one line per stage: the time, a short event name and a detail, separated by tabs. Without the
variable nothing is written, and a write that fails never stops training.
"""
from __future__ import annotations

import os
import time


def mark(event: str, detail: str = "", rank: int = 0) -> None:
    path = os.environ.get("BHASKERA_TIMELINE")
    if not path or rank != 0:
        return
    clean = lambda s: " ".join(str(s).split())          # noqa: E731  one line, no tabs
    try:
        with open(path, "a") as fh:
            fh.write(f"{time.time():.1f}\t{clean(event)}\t{clean(detail)}\n")
    except OSError:
        pass


def read(path) -> list[dict]:
    """The stages recorded in a timeline file, oldest first."""
    out = []
    try:
        with open(path, errors="replace") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2:
                    try:
                        out.append({"t": float(p[0]), "event": p[1], "detail": p[2] if len(p) > 2 else ""})
                    except ValueError:
                        continue
    except OSError:
        return []
    return sorted(out, key=lambda e: e["t"])
