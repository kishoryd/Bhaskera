"""Free the shared memory (/dev/shm) a job leaves behind on a node.

Processes that are killed (a cancelled or failed job, a time limit) cannot remove their shared-memory files, and
those files keep the node's memory until the staff clear them: the next job on the node starts with less memory.

The job scripts run the per-node part of a job through this wrapper:

    srun ... python -m bhaskera.launcher.shmclean -- ray symmetric-run ...

It runs the command, passes Slurm's stop signal on to it, and when the command ends (however it ends) removes the
files in /dev/shm that belong to this user, were made since the command started, and that no process still has open or
mapped. Nothing of other users, nothing older than the step, nothing in use; and nothing at all while another job of
the same user runs on the node, because its files could not be told apart. BHASKERA_SHM_CLEAN=0 turns it off.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time

ROOT = "/dev/shm"


def _in_use(uid: int) -> set[str]:
    """Paths under /dev/shm that a process of this user has open or mapped."""
    used: set[str] = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        base = f"/proc/{pid}"
        try:
            if os.stat(base).st_uid != uid:
                continue
        except OSError:
            continue
        try:
            for fd in os.listdir(f"{base}/fd"):
                try:
                    t = os.readlink(f"{base}/fd/{fd}")
                except OSError:
                    continue
                if t.startswith(ROOT + "/"):
                    used.add(t.split(" (deleted)")[0])
        except OSError:
            pass
        try:
            with open(f"{base}/maps") as fh:
                for line in fh:
                    i = line.find(ROOT + "/")
                    if i >= 0:
                        used.add(line[i:].strip().split(" (deleted)")[0])
        except OSError:
            pass
    return used


def clean(since: float, root: str = ROOT, uid: int | None = None) -> tuple[int, int, int]:
    """Remove this user's files in ``root`` made since ``since`` and not in use. Returns (removed, bytes, kept in use)."""
    uid = os.getuid() if uid is None else uid
    used = _in_use(uid) if root == ROOT else set()
    removed = size = kept = 0
    try:
        entries = list(os.scandir(root))
    except OSError:
        return 0, 0, 0
    for e in entries:
        try:
            st = e.stat(follow_symlinks=False)
        except OSError:
            continue
        if st.st_uid != uid or not e.is_file(follow_symlinks=False) or st.st_mtime < since:
            continue
        if e.path in used:
            kept += 1
            continue
        try:
            os.unlink(e.path)
            removed += 1
            size += st.st_blocks * 512
        except OSError:
            pass
    return removed, size, kept


def others_here() -> str:
    """Why cleaning would be unsafe: another running job of this user on this node (its files look like ours), or
    "" when there is none. When that cannot be checked, it counts as unsafe."""
    job = os.environ.get("SLURM_JOB_ID", "")
    try:
        out = subprocess.run(["squeue", "-h", "-u", str(os.getuid()), "-w", socket.gethostname(), "-t", "RUNNING", "-o", "%i"],
                             capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "the queue could not be read"
    if out.returncode != 0:
        return "the queue could not be read"
    other = [i for i in out.stdout.split() if i.split("_")[0] != job]
    return f"job {other[0]} of yours also runs on this node" if other else ""


def run(cmd: list[str]) -> int:
    since = time.time() - 2
    child = subprocess.Popen(cmd)

    def forward(sig, _frame):
        try:
            child.send_signal(sig)
        except OSError:
            pass
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(s, forward)
    rc = child.wait()
    why_not = others_here() if os.environ.get("BHASKERA_SHM_CLEAN", "1") != "0" else "off"
    if why_not and why_not != "off":
        print(f"=== shared memory (/dev/shm) on {socket.gethostname()} not cleared: {why_not} ===", flush=True)
    if not why_not:
        removed = size = 0
        for attempt in range(4):              # Ray's workers can outlive the command by a few seconds
            r, b, kept = clean(since)
            removed += r; size += b
            if not kept:
                break
            time.sleep(3)
        if removed:
            print(f"=== freed {size / 2**20:.0f} MB of shared memory (/dev/shm) on {socket.gethostname()}: "
                  f"{removed} file(s) this job left ===", flush=True)
    return rc if rc >= 0 else 128 - rc


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        sys.exit("usage: python -m bhaskera.launcher.shmclean -- <command> [args...]")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
