"""The page's MLflow stops with the page, and servers left by earlier pages are cleared."""
from __future__ import annotations

import os
import subprocess
import sys
import time

from bhaskera.launcher import childwatch, dashboard

PY = sys.executable
SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ENV = {**os.environ, "PYTHONPATH": SRC}


def _gone(pid, t=15.0):
    end = time.time() + t
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:                                                   # a zombie whose parent has not reaped it counts as gone
            if open(f"/proc/{pid}/stat").read().split(")")[1].split()[0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.2)
    return False


def test_server_and_its_workers_stop_when_the_page_dies(tmp_path):
    pidfile = tmp_path / "pids"
    # the "page": starts the watcher, which starts a "server" with a worker of its own, then the page is killed
    page = subprocess.Popen([PY, "-c", f"""
import subprocess, sys, time, os
w = subprocess.Popen([sys.executable, '-m', 'bhaskera.launcher.childwatch', str(os.getpid()), '--', sys.executable, '-c',
    "import subprocess,sys,time; k=subprocess.Popen([sys.executable,'-c','import time; time.sleep(300)']); open({str(pidfile)!r},'w').write(str(k.pid)); time.sleep(300)"],
    start_new_session=True)
open({str(pidfile)!r} + '.w','w').write(str(w.pid))
time.sleep(300)
"""], env=ENV)
    end = time.time() + 20
    while time.time() < end and not (pidfile.exists() and pidfile.read_text()):
        time.sleep(0.2)
    worker, watcher = int(pidfile.read_text()), int((tmp_path / "pids.w").read_text())
    assert childwatch.alive(worker)
    page.kill(); page.wait()
    assert _gone(worker), "the server's worker outlived the page"
    assert _gone(watcher)


def test_sweep_stops_only_servers_whose_page_is_gone(tmp_path):
    dead = subprocess.Popen([PY, "-c", "pass"]); dead.wait()
    node = dashboard._this_node()
    orphan = subprocess.Popen([PY, "-c", "import time; time.sleep(300)", f"/x/sockets/{node}-mlflow-{dead.pid}.sock"], start_new_session=True)
    live = subprocess.Popen([PY, "-c", "import time; time.sleep(300)", f"/x/sockets/{node}-mlflow-{os.getpid()}.sock"], start_new_session=True)
    other = subprocess.Popen([PY, "-c", "import time; time.sleep(300)", f"/x/sockets/othernode-mlflow-{dead.pid}.sock"], start_new_session=True)
    try:
        time.sleep(0.5)
        assert dashboard.sweep_orphan_mlflow() >= 1
        assert orphan.wait(timeout=10) is not None
        assert live.poll() is None, "a server whose page is still open is left alone"
        assert other.poll() is None, "servers of pages on other nodes are left alone"
    finally:
        for p in (orphan, live, other):
            p.kill(); p.wait()


def test_mlflow_runs_one_worker():
    cmd, _ = dashboard.mlflow_ui_command("mlflow", __import__("pathlib").Path("/tmp/s"), [], cached=False)
    assert cmd[cmd.index("--workers") + 1] == "1"
