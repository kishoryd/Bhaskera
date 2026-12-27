"""mlflow_exec.py: `mlflow ui` serves in its own process, with MLflow loaded once, instead of starting a second process."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

import pytest

from bhaskera.launcher import mlflow_exec


def _fake_mlflow(monkeypatch, server_cmd):
    """An MLflow whose `ui` command calls _exec_cmd with server_cmd, as the real one does once the server is prepared."""
    seen = {}
    server = types.ModuleType("mlflow.server")

    def _exec_cmd(cmd, extra_env=None, **kw):       # what MLflow would do: a child process
        raise AssertionError("started a second process")
    server._exec_cmd = _exec_cmd
    server.is_running_as_server = True

    class Cli:
        def main(self, args, prog_name):
            seen["args"] = args
            server._exec_cmd(server_cmd, extra_env={"A": 1}, capture_output=False, synchronous=False)
    cli = types.ModuleType("mlflow.cli")
    cli.cli = Cli()
    monkeypatch.setitem(sys.modules, "mlflow", types.ModuleType("mlflow"))
    monkeypatch.setitem(sys.modules, "mlflow.server", server)
    monkeypatch.setitem(sys.modules, "mlflow.cli", cli)
    monkeypatch.setattr(mlflow_exec.os, "execve", lambda path, argv, env: seen.update(path=path, argv=argv, env=env))
    monkeypatch.setattr(mlflow_exec, "_run_uvicorn", lambda args: seen.update(uvicorn=list(args), env_then=dict(os.environ)))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.delenv("A", raising=False)
    return seen, server


def test_mlflow_ui_serves_in_the_same_process(monkeypatch):
    cmd = [sys.executable, "-m", "uvicorn", "--uds", "/s.sock", "--workers", "1", "app"]
    seen, _ = _fake_mlflow(monkeypatch, cmd)
    mlflow_exec.main(["--backend-store-uri", "file:///x", "--workers", "1"])
    assert seen["args"] == ["ui", "--backend-store-uri", "file:///x", "--workers", "1"]
    assert seen["uvicorn"] == ["--uds", "/s.sock", "--workers", "1", "app"] and "path" not in seen
    assert seen["env_then"]["A"] == "1"                  # MLflow's settings in the environment before the app loads
    assert sys.argv[1:] == cmd[3:]


@pytest.mark.parametrize("cmd", [
    ["/py", "-m", "uvicorn", "--uds", "/s.sock", "--workers", "1", "app"],            # another Python
    [sys.executable, "-m", "uvicorn", "--uds", "/s.sock", "--workers", "4", "app"],   # several worker processes
    [sys.executable, "-m", "gunicorn", "app"],                                          # another server
])
def test_otherwise_the_process_becomes_the_server(monkeypatch, cmd):
    seen, _ = _fake_mlflow(monkeypatch, cmd)
    mlflow_exec.main(["--backend-store-uri", "file:///x"])
    assert seen["path"] == cmd[0] and seen["argv"] == cmd and "uvicorn" not in seen
    assert seen["env"]["A"] == "1" and "PATH" in seen["env"]       # MLflow's settings on top of ours


def test_falls_back_to_exec_if_it_cannot_serve_here(monkeypatch, capsys):
    cmd = [sys.executable, "-m", "uvicorn", "--workers", "1", "app"]
    seen, _ = _fake_mlflow(monkeypatch, cmd)

    def broken():
        raise RuntimeError("no")
    monkeypatch.setattr(mlflow_exec, "_like_a_fresh_server", broken)
    mlflow_exec.main([])
    assert seen["argv"] == cmd and "uvicorn" not in seen
    assert "cannot serve in this process" in capsys.readouterr().err


def test_security_checks_are_added_first_like_in_a_fresh_server(monkeypatch):
    """mlflow.server adds its Flask security hooks only when loaded inside a server; loaded by the command, they are added
    before serving, ahead of MLflow's own hooks, with the settings then in the environment."""
    def mine_before():
        pass

    def mine_after(r):
        return r

    def check_host():
        pass

    def headers(r):
        return r
    app = types.SimpleNamespace(before_request_funcs={None: [mine_before]}, after_request_funcs={None: [mine_after]})
    security = types.ModuleType("mlflow.server.security")
    security.init_security_middleware = lambda a: (a.before_request_funcs[None].append(check_host),
                                                   a.after_request_funcs[None].append(headers))
    server = types.ModuleType("mlflow.server")
    server.app, server.security, server.is_running_as_server = app, security, None
    monkeypatch.setitem(sys.modules, "mlflow.server", server)
    monkeypatch.setitem(sys.modules, "mlflow.server.security", security)
    mlflow_exec._like_a_fresh_server()
    assert app.before_request_funcs[None] == [check_host, mine_before]
    assert app.after_request_funcs[None] == [headers, mine_after]
    assert server.is_running_as_server is True
    mlflow_exec._like_a_fresh_server()                  # already a server: nothing added twice
    assert app.before_request_funcs[None] == [check_host, mine_before]


def test_run_cache_warms_once_in_the_serving_process(monkeypatch):
    from bhaskera.launcher import mlflow_cache
    started = []
    monkeypatch.setattr(mlflow_cache, "_WARMING", None)
    monkeypatch.setattr(mlflow_cache, "_background", lambda cache, store: started.append(store))
    monkeypatch.setenv("BHASKERA_MLFLOW_STORE", "/store")
    monkeypatch.setitem(sys.modules, "bhaskera.launcher.mlflow_cache", mlflow_cache)
    monkeypatch.setattr(mlflow_cache, "CACHE", object(), raising=False)
    mlflow_exec._warm_cache()
    mlflow_cache._WARMING.join(5)
    mlflow_exec._warm_cache()
    assert started == ["/store"]


def test_real_mlflow_serves_from_the_command_process(tmp_path):
    """With the installed MLflow: the page's MLflow command answers on its socket, is still the same program (no exec, no
    second process), keeps MLflow's host check, and stops promptly when told to."""
    pytest.importorskip("mlflow")
    pytest.importorskip("uvicorn")
    from bhaskera.launcher import dashboard, ray_hub
    exe = shutil.which("mlflow", path=os.path.dirname(sys.executable)) or os.path.join(os.path.dirname(sys.executable), "mlflow")
    with tempfile.TemporaryDirectory(prefix="bx") as d:            # a short path: socket paths are limited to about 100 bytes
        sock = os.path.join(d, "m.sock")
        cmd, env = dashboard.mlflow_ui_command(exe, tmp_path / "store", ["--uvicorn-opts", f"--uds {sock}"])
        if cmd[:3] != [sys.executable, "-m", "bhaskera.launcher.mlflow_exec"]:
            pytest.skip("MLflow is not installed beside this Python")
        src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(mlflow_exec.__file__))))
        env["PYTHONPATH"] = os.pathsep.join(p for p in (env.get("PYTHONPATH", ""), src) if p)
        env["BHASKERA_MLFLOW_CACHE_FILE"] = str(tmp_path / "cache.json")
        log = open(tmp_path / "log", "w")
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            status, deadline = None, time.time() + 180
            while time.time() < deadline and proc.poll() is None:
                try:
                    c = ray_hub.connection(sock, timeout=5)
                    c.request("GET", "/", headers={"Host": "localhost:5000"})
                    status = c.getresponse().status
                    break
                except OSError:
                    time.sleep(0.25)
            assert status == 200, (tmp_path / "log").read_text()[-3000:]
            cmdline = open(f"/proc/{proc.pid}/cmdline", "rb").read().split(b"\0")
            assert b"bhaskera.launcher.mlflow_exec" in cmdline               # not replaced by a second program
            kids = open(f"/proc/{proc.pid}/task/{proc.pid}/children").read().split() \
                if os.path.exists(f"/proc/{proc.pid}/task/{proc.pid}/children") else []
            assert kids == []                                                 # and no second process
            c = ray_hub.connection(sock, timeout=5)
            c.request("GET", "/", headers={"Host": "evil.example.com"})
            assert c.getresponse().status in (400, 403)                       # MLflow's host check is on
            t = time.time()
            proc.terminate()
            proc.wait(15)
            assert time.time() - t < 6                                        # stops at once when the page's watcher asks
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
