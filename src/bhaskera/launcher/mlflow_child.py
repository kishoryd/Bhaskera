"""Changes to the MLflow store that the dashboard asks for, made by a short-lived Python process.

Loading MLflow takes about 120 MB (it brings pandas, numpy, scipy and a web framework with it), and Python does not give that memory
back. The page server runs for hours on a shared login node, so it never imports MLflow: it reads runs and registered models straight
from the store's files, and the few changes it makes (hide a model version, delete runs, mark the runs of ended jobs as killed) run here.

    python -m bhaskera.launcher.mlflow_child '{"store": "<folder>", "op": "delete_runs", "runs": ["<run id>", ...]}'

It prints one line of JSON: {"ok": true, ...} or {"ok": false, "error": "..."}.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence


class MlflowChildError(Exception):
    """The change could not be made; the text says why."""


def call(store: str, op: str, timeout: float = 180, **args) -> dict:
    """Make one change in a child process and return its answer (MlflowChildError when it fails)."""
    request = json.dumps({"store": str(store), "op": op, **args})
    here = str(Path(__file__).resolve().parents[2])                  # the folder holding this bhaskera package: the child uses the same code
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (here, os.environ.get("PYTHONPATH", "")) if p)}
    try:
        p = subprocess.run([sys.executable, "-m", "bhaskera.launcher.mlflow_child", request], capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        raise MlflowChildError(f"MLflow did not finish within {int(timeout)} seconds") from e
    lines = p.stdout.strip().splitlines()
    try:
        out = json.loads(lines[-1]) if lines else None
    except ValueError:
        out = None
    if not isinstance(out, dict):
        err = p.stderr.strip().splitlines()
        raise MlflowChildError((err[-1] if err else "MLflow gave no answer")[:300])
    if not out.get("ok"):
        raise MlflowChildError(str(out.get("error") or "MLflow refused the change")[:300])
    return out


def _each(runs, do) -> dict:
    done, failed = [], {}
    for run in runs:
        try:
            do(run)
            done.append(run)
        except Exception as e:      # one bad run does not stop the others
            failed[run] = str(e)[:120]
    return {"ok": True, "done": done, "failed": failed}


def handle(request: dict) -> dict:
    from . import register
    client = register.make_client(request["store"])
    op = request.get("op")
    if op == "tag_version":
        client.set_model_version_tag(request["name"], str(request["version"]), request["key"], request["value"])
        return {"ok": True}
    if op == "delete_runs":
        return _each(request["runs"], client.delete_run)
    if op == "terminate_runs":
        return _each(request["runs"], lambda run: client.set_terminated(run, status="KILLED"))
    return {"ok": False, "error": f"unknown change {op!r}"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        out = handle(json.loads(argv[0]))
    except Exception as e:
        out = {"ok": False, "error": str(e)[:300]}
    print(json.dumps(out), flush=True)
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
