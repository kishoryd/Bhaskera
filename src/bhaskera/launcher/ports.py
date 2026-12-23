"""Ports on a login node that many people share.

The dashboard needs two ports on the login node (one for its page, one for MLflow) and you reach them from your laptop with an ssh tunnel.
Two things used to go wrong when several users were on the same login node:

  * MLflow always used port 5000, so the second person got "port already in use".
  * The other ports were worked out from the user id (20000 + uid % 10000). Two users whose ids differ by 10000 got the same port,
    and a port that some other program already used was not noticed.

Now every user gets a port of their own, and it stays the same from one run to the next, so the tunnel command you type does not change:

  1. the port saved in ~/.bhaskera/ports.json, if it is free
  2. else the port worked out from your user id, if it is free
  3. else the next free port after it (the new port is saved and a note says so)

A port counts as "yours" while the process that was started on it is still alive: then it is kept, and the caller tells you that the dashboard
is already running instead of starting a second one on a different port.
"""
from __future__ import annotations

import json
import os
import socket
from typing import Optional

from bhaskera import paths

SEARCH = 200                     # how many ports after the preferred one are tried


def _file():
    return paths.state_dir() / "ports.json"


def _load() -> dict:
    try:
        data = json.loads(_file().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data: dict) -> None:
    try:
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text(json.dumps(data, indent=1))
    except OSError:
        pass                     # not being able to remember a port only costs a different command next time


def is_free(port: int) -> bool:
    """True when nothing on this machine is listening on the port.

    SO_REUSEADDR, as the page's own server uses: right after a page stops, the browser's recent connections linger in TIME_WAIT on its
    port for about a minute. Without it they made the port look taken although nothing listened, and a restarted page moved away from
    the port its tunnel command forwards to. A port that something really listens on is still refused."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _holder(port: int) -> Optional[int]:
    """The pid of this user's process that listens on the port, or None (not ours, nobody, or ss is not available)."""
    import subprocess
    try:
        out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    import re
    m = re.search(r"pid=(\d+)", out)
    return int(m.group(1)) if m else None


def _owner(pid: int) -> int:
    return os.stat(f"/proc/{pid}").st_uid


def _cmdline(pid: int) -> bytes:
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return f.read()


def own_dashboard(port: int, pid: Optional[int] = None) -> bool:
    """Whether a dashboard, or a session connected to one, of this same user listens on the port."""
    pid = pid or _holder(port)
    try:
        return bool(pid) and _owner(pid) == os.getuid() and any(name in _cmdline(pid) for name in (b"bhaskera-dashboard", b"bhaskera.launcher.dashboard"))
    except OSError:
        return False


def free_own_dashboard(port: int, wait: float = 6.0) -> bool:
    """Free ``port`` when it is held by an old dashboard of this same user (one whose terminal was closed and that is still running).

    Without this the new dashboard moved to another port, and the tunnel command typed before still pointed at the old one: the browser
    got "channel open failed: Connection refused" for ever. Only a dashboard of this user that nobody uses is stopped."""
    import time
    pid = _holder(port)
    if not pid or pid == os.getpid():
        return is_free(port)
    try:
        if not own_dashboard(port, pid):
            return False
        from . import join
        if join.in_use(join.ping(port)):         # other people may be working on it
            return False
        os.kill(pid, 15)
    except OSError:
        return False
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if is_free(port):
            return True
        time.sleep(0.3)
    return False


def preferred(base: int) -> int:
    """The port worked out from the user id: the same for one user, usually different between users."""
    return base + os.getuid() % 10000


def _alive(entry: dict) -> bool:
    """True when the process that was started on this port still runs on this machine."""
    pid = entry.get("pid")
    if not pid or entry.get("host") != socket.gethostname():
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def current(name: str, base: int) -> int:
    """The port this user is meant to use for ``name`` (no check whether it is free). Used to print the tunnel command."""
    saved = _load().get(name) or {}
    return int(saved.get("port") or preferred(base))


def claim(name: str, base: int) -> tuple[int, str]:
    """Pick the port to listen on. Returns (port, a note to show, or an empty string when nothing needs saying)."""
    data = _load()
    saved = data.get(name) or {}
    want = int(saved.get("port") or preferred(base))
    if saved and _alive(saved):
        return want, ""                                   # your own dashboard still runs there
    candidates = [want] + [p for p in range(preferred(base), preferred(base) + SEARCH) if p != want]
    for port in candidates:
        if port < 1024 or port > 65535:
            continue
        if is_free(port) or (port == want and free_own_dashboard(port)):
            note = "" if port == want else f"port {want} on this login node is used by something else, so {port} is used instead"
            data[name] = {"port": port, "pid": saved.get("pid") if port == want else None, "host": saved.get("host")}
            _save(data)
            return port, note
    return want, ""                                       # nothing free in the range: the caller's own error message explains


def pin(name: str, port: int) -> None:
    """Make ``port`` the port of ``name`` from now on (the one a tunnel command that was typed already forwards to)."""
    data = _load()
    data[name] = {"port": port, "pid": None, "host": None}
    _save(data)


def pin_if_new(name: str, port: int) -> None:
    """``pin``, unless the port is that already: the note of which process listens there is kept."""
    if current(name, 0) != port or not _load().get(name):
        pin(name, port)


def remember(name: str, port: int, pid: Optional[int] = None) -> None:
    """Keep the port (and the process listening on it) for the next run."""
    data = _load()
    data[name] = {"port": port, "pid": pid or os.getpid(), "host": socket.gethostname()}
    _save(data)
