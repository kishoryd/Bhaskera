"""`mlflow ui` in one process instead of two.

MLflow's own command prepares the server (the store, its security settings, the app to serve), then starts uvicorn as a second
Python process and waits beside it until it ends. Both processes hold all of MLflow, about 200 MB each, and the waiting one does
nothing. Here the command runs as usual up to that point and then becomes the server itself (exec), so only one is left.

    python -m bhaskera.launcher.mlflow_exec <the options of mlflow ui>

With an MLflow that starts its server some other way this runs MLflow's command unchanged.
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Sequence


def become(cmd: Sequence[str], extra_env: Optional[dict] = None, **_ignored) -> None:
    """In place of MLflow's _exec_cmd: turn this process into the server command, with MLflow's settings in its environment."""
    env = {**os.environ, **{k: str(v) for k, v in (extra_env or {}).items()}}
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(cmd[0], list(cmd), env)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import mlflow.server as server
    from mlflow.cli import cli
    if callable(getattr(server, "_exec_cmd", None)):
        server._exec_cmd = become
    cli.main(args=["ui", *(sys.argv[1:] if argv is None else argv)], prog_name="mlflow")


if __name__ == "__main__":
    main()
