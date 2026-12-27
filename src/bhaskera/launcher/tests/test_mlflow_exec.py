"""mlflow_exec.py: `mlflow ui` becomes its web server instead of starting it as a second process."""
from __future__ import annotations

import sys
import types

from bhaskera.launcher import mlflow_exec


def test_mlflow_ui_becomes_the_server(monkeypatch):
    seen = {}
    server = types.ModuleType("mlflow.server")

    def _exec_cmd(cmd, extra_env=None, **kw):       # what MLflow would do: a child process
        raise AssertionError("started a second process")
    server._exec_cmd = _exec_cmd

    class Cli:
        def main(self, args, prog_name):
            seen["args"] = args
            server._exec_cmd(["/py", "-m", "uvicorn", "--uds", "/s.sock", "app"], extra_env={"A": 1},
                             capture_output=False, synchronous=False)
    cli = types.ModuleType("mlflow.cli")
    cli.cli = Cli()
    monkeypatch.setitem(sys.modules, "mlflow", types.ModuleType("mlflow"))
    monkeypatch.setitem(sys.modules, "mlflow.server", server)
    monkeypatch.setitem(sys.modules, "mlflow.cli", cli)
    monkeypatch.setattr(mlflow_exec.os, "execve", lambda path, argv, env: seen.update(path=path, argv=argv, env=env))
    mlflow_exec.main(["--backend-store-uri", "file:///x", "--workers", "1"])
    assert seen["args"] == ["ui", "--backend-store-uri", "file:///x", "--workers", "1"]
    assert seen["path"] == "/py" and seen["argv"] == ["/py", "-m", "uvicorn", "--uds", "/s.sock", "app"]
    assert seen["env"]["A"] == "1" and "PATH" in seen["env"]       # MLflow's settings on top of ours
