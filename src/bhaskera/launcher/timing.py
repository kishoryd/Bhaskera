"""How long the dashboard's page server takes, for finding lags and gaps.

* Every answer carries a Server-Timing header: ``app`` is the time the page server spent on the request; the page's refresh
  (``/api/state``) also names its parts (``squeue``, ``ended``, ``runs``, ``disk``, ``partitions``, ...). A browser's network panel shows
  them under Timing.
* With ``BHASKERA_TIMING_LOG=<file>`` the page server writes one line per request (time, method, address, status, milliseconds) and one
  line per start-up step (seconds since the process started) to that file. The gaps between the page's refreshes show there as well.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

_lock = threading.Lock()


def _process_start() -> float:
    """When this process started (from /proc), so the start-up steps include Python's own start; else the time this module was loaded."""
    try:
        ticks = int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[19])
        boot = next(float(l.split()[1]) for l in open("/proc/stat") if l.startswith("btime"))
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return time.time()


STARTED = _process_start()


def log_file() -> str:
    return os.environ.get("BHASKERA_TIMING_LOG", "").strip()


def write(line: str, now: Optional[float] = None) -> None:
    """One line in the timing log, when there is one. Never fails the request that wrote it."""
    path = log_file()
    if not path:
        return
    now = time.time() if now is None else now
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)) + f".{int(now % 1 * 1000):03d}"
    try:
        with _lock, open(path, "a") as f:
            f.write(f"{stamp} {line}\n")
    except OSError:
        pass


def startup(step: str) -> None:
    """A start-up step reached: seconds since the process started."""
    write(f"start {step} {time.time() - STARTED:.2f}s")


def header(app_ms: float, parts: Optional[dict] = None) -> str:
    """The Server-Timing header: the named parts first (when given), then the page server's own time as ``app``."""
    items = [f"{k};dur={float(v):.1f}" for k, v in (parts or {}).items() if k != "total" and isinstance(v, (int, float)) and v > 0]
    return ", ".join(items + [f"app;dur={app_ms:.1f}"])
