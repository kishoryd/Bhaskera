"""Run a helper server (the page's MLflow) only for as long as the process that started it lives.

    python -m bhaskera.launcher.childwatch <parent pid> -- <command ...>

The command runs in this watcher's process group. When the parent is gone (closed, killed, or its SSH session dropped), or the
watcher is told to stop, the whole group is stopped: the server and every worker it started. Without this a page that was not
closed cleanly left its MLflow and its workers running on the login node for weeks.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_group(pgid: int, grace: float = 8.0) -> None:
    """SIGTERM to the group, then SIGKILL to whatever is left. The caller must not be in the group, or must not mind ending."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return
    end = time.time() + grace
    while time.time() < end:
        try:
            os.killpg(pgid, 0)
        except OSError:
            return
        time.sleep(0.3)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def main(argv=None, poll: float = 3.0) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) < 3 or "--" not in a:
        print("usage: python -m bhaskera.launcher.childwatch <parent pid> -- <command ...>", file=sys.stderr)
        return 2
    parent, cmd = int(a[0]), a[a.index("--") + 1:]
    if os.getpgrp() != os.getpid():
        try:
            os.setsid()
        except OSError:
            pass
    child = subprocess.Popen(cmd)
    done = []

    def stop(*_):
        if done:
            return
        done.append(1)
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(s, signal.SIG_IGN)            # the group signal below reaches this watcher too
        if os.getpgrp() == os.getpid():
            stop_group(os.getpgrp())
        else:
            child.terminate()
        os._exit(0)

    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, stop)
    while child.poll() is None:
        if not alive(parent):
            stop()
        time.sleep(poll)
    return child.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
