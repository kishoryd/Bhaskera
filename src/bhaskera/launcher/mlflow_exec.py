"""`mlflow ui` in one process instead of two, with MLflow loaded once.

MLflow's own command prepares the server (the store, its security settings, the app to serve), then starts uvicorn as a second
Python process and waits beside it until it ends. Both processes hold all of MLflow, about 200 MB each, and the second one loads
MLflow again, which takes about 5 s on a busy login node. Here the command runs as usual up to that point and then runs uvicorn
itself, in the same process, with MLflow already loaded. When that cannot be done (more than one worker, another program), the
process becomes the server command instead (exec), so there is still only one.

    python -m bhaskera.launcher.mlflow_exec <the options of mlflow ui>

With an MLflow that starts its server some other way this runs MLflow's command unchanged.
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Sequence


def _serve_here(cmd: Sequence[str]) -> bool:
    """True for `<this python> -m uvicorn ... --workers 1 <app>`: uvicorn can then run in this process."""
    cmd = list(cmd)
    if len(cmd) < 4 or cmd[1:3] != ["-m", "uvicorn"]:
        return False
    if os.path.realpath(cmd[0]) != os.path.realpath(sys.executable):
        return False
    workers = [cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--workers"]
    return workers[-1:] == ["1"] and "--reload" not in cmd


def _like_a_fresh_server() -> None:
    """Do what a new server process does when it loads MLflow. mlflow.server adds its security checks to the Flask app only
    when it is loaded inside a server (uvicorn already loaded, or the store named in the environment). Here the command loaded
    it first, so add them now, with the settings the command has put in the environment, and ahead of MLflow's own request
    hooks, the order a new process would have."""
    server = sys.modules.get("mlflow.server")
    if server is None or getattr(server, "is_running_as_server", True):
        return
    from mlflow.server import security
    app = server.app
    before = list(app.before_request_funcs.get(None, []))
    after = list(app.after_request_funcs.get(None, []))
    security.init_security_middleware(app)
    for funcs, old in ((app.before_request_funcs, before), (app.after_request_funcs, after)):
        added = [f for f in funcs.get(None, []) if f not in old]
        if added:
            funcs[None] = added + old
    server.is_running_as_server = True


def _warm_cache() -> None:
    """The run cache (mlflow_cache.py) warms up only in the server process, and this process is now the server."""
    cache = sys.modules.get("bhaskera.launcher.mlflow_cache")
    if cache is not None and callable(getattr(cache, "warm_in_background", None)):
        cache.warm_in_background()


def _run_uvicorn(args: Sequence[str]) -> None:
    from uvicorn.main import main as uvicorn_cli
    uvicorn_cli.main(args=list(args), prog_name="uvicorn")       # serves until stopped, then exits


def become(cmd: Sequence[str], extra_env: Optional[dict] = None, **_ignored) -> None:
    """In place of MLflow's _exec_cmd: run the server command in this process, with MLflow's settings in its environment."""
    extra = {k: str(v) for k, v in (extra_env or {}).items()}
    if _serve_here(cmd):
        try:
            os.environ.update(extra)
            _like_a_fresh_server()
            _warm_cache()
        except Exception as e:                  # never worse than before: start the server as its own program
            print(f"mlflow_exec: cannot serve in this process ({e}); starting the server command instead", file=sys.stderr)
        else:
            sys.argv = [cmd[0], *cmd[3:]]
            return _run_uvicorn(cmd[3:])
    env = {**os.environ, **extra}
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
