"""Code tests: does the model write programs that pass tests? Base and tuned model are compared on the same tasks (pass@1, greedy).

    python -m bhaskera.launcher.codetests run --tasks configs/eval/code_tasks_sample.jsonl --url http://localhost:8000 --allow-run-code
    python -m bhaskera.launcher.codetests run --tasks tasks.jsonl --answers answers.jsonl --allow-run-code --out codetests/

A task is one row of any file the data tools read. Two layouts:

* write a program:   ``{"id": "sum-list", "prompt": "Write a function total(xs) that returns the sum of a list.", "tests": "assert total([1,2]) == 3"}``
  the model's answer (the first python code block, or the whole answer) is run, then ``tests``.
* complete a function (HumanEval style): ``{"task_id": ..., "prompt": "def f(x):\\n    \\"\\"\\"...\\"\\"\\"\\n", "entry_point": "f", "test": "def check(candidate): ..."}``
  the answer continues the prompt; the program is prompt + answer + test + ``check(f)``.

**This runs code written by a model.** Each program runs in its own process in an empty folder with a time limit, a memory limit and
a guard that switches off deleting files, starting programs and the network. That is a good defence against mistakes, not a security
boundary against hostile code, so run it in a job that has nothing to lose, and only with ``--allow-run-code``.
Answers come from the chat server of the tuned model (``--url``; the base answer is the same server with the adapter off), from two
servers, or from a file with ``id``, ``base`` and ``tuned`` fields.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from . import llm_client, rows_io

GUARD = r'''
import builtins, os, shutil, socket, subprocess, sys
def _blocked(*a, **k): raise PermissionError("blocked in the code-test sandbox")
for _n in ("remove", "removedirs", "rmdir", "unlink", "rename", "renames", "replace", "chmod", "chown", "system", "kill", "fork", "forkpty", "killpg", "popen",
           "execv", "execve", "execl", "execlp", "execvp", "setuid", "chdir"):
    if hasattr(os, _n): setattr(os, _n, _blocked)
shutil.rmtree = shutil.move = shutil.copy = shutil.copytree = _blocked
subprocess.Popen = subprocess.run = subprocess.call = subprocess.check_output = _blocked
socket.socket = socket.create_connection = socket.getaddrinfo = _blocked
for _m in ("ctypes", "_ctypes", "_socket", "posix", "_posixsubprocess", "multiprocessing"):
    sys.modules[_m] = None                  # layered with the kernel isolation below; on its own this is not a security boundary
'''

# Kernel isolation (Linux user namespaces, no root needed): a private network with no interface up, a private process tree (a timeout kills
# everything; the parent's /proc is not visible), and empty in-memory folders over the places a user can write or keep secrets (home, /scratch,
# /tmp, /var/tmp, /dev/shm), with the Python install bound back read-only. The program then runs in a second, nested user namespace, where those
# mounts are locked: it cannot unmount them to reach the real files.
ISOLATE = r'''
set -e
hide="$1"; keep="$2"; shift 2
mount -t tmpfs -o size=16m tmpfs /mnt 2>/dev/null || true
i=0; for k in $keep; do mkdir -p /mnt/k$i; mount --rbind "$k" /mnt/k$i; i=$((i+1)); done
for h in $hide; do [ -d "$h" ] && mount -t tmpfs -o size=64m,mode=0700 tmpfs "$h"; done
i=0; for k in $keep; do mkdir -p "$k" 2>/dev/null || true; if [ -d "$k" ]; then mount --rbind /mnt/k$i "$k"; mount -o remount,bind,ro "$k" 2>/dev/null || true; fi; i=$((i+1)); done
mkdir -p /tmp/run && cd /tmp/run
exec unshare --user --mount "$@"
'''


def isolation_available() -> bool:
    """True when this node lets an ordinary user create the namespaces the sandbox needs (checked once per process)."""
    global _ISOLATION
    if _ISOLATION is None:
        import shutil as _sh
        try:
            _ISOLATION = bool(_sh.which("unshare")) and subprocess.run(
                ["unshare", "--user", "--map-root-user", "--net", "--mount", "--pid", "--fork", "true"], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            _ISOLATION = False
    return _ISOLATION


_ISOLATION: Optional[bool] = None


def _symlinked_folders_to_interpreter(python: str) -> list[str]:
    """Every symlink on the way from `python` to the real interpreter, folders included.

    A virtual environment's python often points through a symlinked folder (for example uv's cpython-3.12 -> cpython-3.12.13).
    Once the home folder is hidden that link is gone, and the interpreter cannot start, so the link itself is kept too.
    """
    links: list[str] = []
    path = python
    for _ in range(20):                                   # a chain of links, with a limit in case it loops
        parts = path.split(os.sep)
        for depth in range(2, len(parts) + 1):
            prefix = os.sep.join(parts[:depth])
            if os.path.islink(prefix) and prefix not in links:
                links.append(prefix)
        if not os.path.islink(path):
            break
        target = os.readlink(path)
        path = target if os.path.isabs(target) else os.path.normpath(os.path.join(os.path.dirname(path), target))
    return links


def _isolated_command(python: str) -> list[str]:
    home = os.path.realpath(os.path.expanduser("~"))
    hide = [d for d in dict.fromkeys([home, "/home", "/scratch", "/tmp", "/var/tmp", "/dev/shm"]) if os.path.isdir(d)]
    under_hidden = lambda path: any(path.startswith(h.rstrip("/") + "/") for h in hide)
    keep = sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(python)))
                   if under_hidden(os.path.realpath(p))})
    # Folder links (not the python file itself) are kept at their own path, not resolved.
    keep += [link for link in _symlinked_folders_to_interpreter(python)
             if os.path.isdir(link) and under_hidden(os.path.realpath(link)) and link not in keep]
    keep = [k for k in keep if not any(k != o and k.startswith(o + "/") for o in keep)]     # parents only
    return ["unshare", "--user", "--map-root-user", "--net", "--mount", "--pid", "--fork", "--kill-child", "--mount-proc",
            "bash", "-c", ISOLATE, "isolate", " ".join(hide), " ".join(keep), python, "-I", "-"]

SYSTEM = "You write correct, self-contained Python. Reply with one ```python code block and nothing else."


class CodeTestError(Exception):
    """A problem the user can fix, in words."""


def extract_code(answer: str) -> str:
    """The first python code block of an answer, else the answer itself."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S | re.I)
    return (m.group(1) if m else answer).strip("\n")


def load_tasks(path: str, limit: int = 0) -> list[dict]:
    tasks = []
    for n, (_i, row, _raw) in enumerate(rows_io.iter_rows(path), 1):
        if row is None:
            continue
        tid = str(row.get("id") or row.get("task_id") or f"task-{n}")
        prompt = str(row.get("prompt") or "").lstrip("\n")
        if row.get("entry_point") and row.get("test"):
            tasks.append({"id": tid, "kind": "complete", "prompt": prompt, "entry_point": str(row["entry_point"]), "test": str(row["test"])})
        elif row.get("tests") or row.get("test"):
            tasks.append({"id": tid, "kind": "write", "prompt": prompt, "test": str(row.get("tests") or row.get("test"))})
        else:
            raise CodeTestError(f"task {tid} has no tests (give 'tests', or 'test' with 'entry_point')")
        for k in ("base", "tuned"):
            if k in row:
                tasks[-1][k] = str(row[k])
        if limit and len(tasks) >= limit:
            break
    if not tasks:
        raise CodeTestError(f"no tasks in {path}")
    return tasks


def program_for(task: dict, answer: str) -> str:
    if task["kind"] == "complete":
        body = answer
        if f"def {task['entry_point']}" in answer:                      # the model repeated the whole function: use its version
            body = extract_code(answer)
            return f"{body}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
        head = task["prompt"] if task["prompt"].endswith("\n") else task["prompt"] + "\n"
        return f"{head}{extract_code(body) if '```' in body else body}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    return f"{extract_code(answer)}\n\n{task['test']}\n"


def _own_processes() -> int:
    """Threads of this user on the node: RLIMIT_NPROC counts every thread of every process (on a shared account, other people's too)."""
    uid, n = os.getuid(), 0
    try:
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    if os.stat(f"/proc/{d}").st_uid == uid:
                        n += len(os.listdir(f"/proc/{d}/task"))
                except OSError:
                    pass
    except OSError:
        return 0
    return n


def _limits(timeout: int, memory_mb: int):
    nproc = _own_processes() + 48            # room for the sandbox's own helpers and a little more; a fork bomb stops here and dies with the timeout
    def apply():
        import resource
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (timeout + 1, timeout + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
    return apply


def run_program(code: str, timeout: int = 10, memory_mb: int = 2048, isolate: Optional[bool] = None) -> dict:
    """Run ``code`` in an empty folder: {'passed': bool, 'error': last line of the error, 'seconds': ..., 'isolated': bool}.

    With ``isolate`` (default: whenever the node allows it) the program runs in Linux namespaces as described at ISOLATE. Without it, only the
    Python-level guard and resource limits apply, which a determined program can get around: ``BHASKERA_CODETEST_ISOLATION=required`` then refuses
    to run anything."""
    import time
    if isolate is None:
        isolate = isolation_available()
    if not isolate and os.environ.get("BHASKERA_CODETEST_ISOLATION") == "required":
        raise CodeTestError("this node cannot isolate the programs (Linux user namespaces are not available) and BHASKERA_CODETEST_ISOLATION=required")
    with tempfile.TemporaryDirectory(prefix="codetest-") as tmp:
        program = GUARD + "\n" + code
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp/run" if isolate else tmp, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        out_path, err_path = Path(tmp) / "stdout", Path(tmp) / "stderr"
        if isolate:
            cmd, cwd = _isolated_command(sys.executable), tmp
        else:
            f = Path(tmp) / "main.py"
            f.write_text(program)
            cmd, cwd = [sys.executable, "-I", str(f)], tmp
        started = time.monotonic()
        with open(out_path, "w") as out, open(err_path, "w") as err:          # files, not pipes: RLIMIT_FSIZE caps what a program can print
            try:
                proc = subprocess.run(cmd, cwd=cwd, env=env, input=program if isolate else None, stdout=out, stderr=err, text=True, timeout=timeout + (5 if isolate else 0),
                                      preexec_fn=_limits(timeout, memory_mb) if os.name == "posix" else None)
            except subprocess.TimeoutExpired:
                return {"passed": False, "error": f"timed out after {timeout} s", "seconds": float(timeout), "isolated": isolate}
        with open(err_path, errors="replace") as f:
            f.seek(max(0, err_path.stat().st_size - 4000))
            tail = f.read()
        last = (tail.strip().splitlines() or [""])[-1][:300]
        if proc.returncode in (-9, -24, 137, 152) and not last:                 # SIGKILL / SIGXCPU: the CPU-time limit
            last = f"stopped at the CPU-time limit ({timeout} s)"
        return {"passed": proc.returncode == 0, "error": "" if proc.returncode == 0 else (last or f"exit code {proc.returncode}"),
                "seconds": round(time.monotonic() - started, 2), "isolated": isolate}


def get_answers(tasks: list[dict], *, url: str = "", tuned_url: str = "", base_url: str = "", max_tokens: int = 768, model: str = "",
                progress=lambda *_: None) -> list[dict]:
    for i, t in enumerate(tasks):
        if "tuned" in t and "base" in t:
            continue
        ask = t["prompt"] if t["kind"] == "write" else f"Complete this Python function. Reply with the code only.\n\n{t['prompt']}"
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ask}]
        if url:
            t["tuned"] = llm_client.chat(url, msgs, model=model, max_tokens=max_tokens, use_adapter=True)
            t["base"] = llm_client.chat(url, msgs, model=model, max_tokens=max_tokens, use_adapter=False)
        elif tuned_url and base_url:
            t["tuned"] = llm_client.chat(tuned_url, msgs, model=model, max_tokens=max_tokens)
            t["base"] = llm_client.chat(base_url, msgs, model=model, max_tokens=max_tokens)
        else:
            raise CodeTestError("answers come from --url, from --tuned-url with --base-url, or from an --answers file")
        progress(f"answers {i + 1}/{len(tasks)}")
    return tasks


def run(tasks: list[dict], timeout: int = 10, memory_mb: int = 2048, progress=lambda *_: None) -> dict:
    rows = []
    for i, t in enumerate(tasks):
        row = {"id": t["id"], "prompt": t["prompt"]}
        for side in ("base", "tuned"):
            res = run_program(program_for(t, t[side]), timeout, memory_mb)
            row[side] = {"passed": res["passed"], "error": res["error"], "answer": t[side]}
        rows.append(row)
        progress(f"tested {i + 1}/{len(tasks)}")
    return {"rows": rows, "summary": summarise(rows)}


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    base = sum(1 for r in rows if r["base"]["passed"])
    tuned = sum(1 for r in rows if r["tuned"]["passed"])
    gained = [r["id"] for r in rows if r["tuned"]["passed"] and not r["base"]["passed"]]
    lost = [r["id"] for r in rows if r["base"]["passed"] and not r["tuned"]["passed"]]
    return {"tasks": n, "base_passed": base, "tuned_passed": tuned, "base_pass_at_1": base / n if n else None,
            "tuned_pass_at_1": tuned / n if n else None, "delta": (tuned - base) / n if n else None, "gained": gained, "lost": lost}


def verdict_text(s: dict) -> str:
    return (f"pass@1: tuned {s['tuned_passed']}/{s['tasks']} ({s['tuned_pass_at_1']:.0%}) vs base {s['base_passed']}/{s['tasks']} "
            f"({s['base_pass_at_1']:.0%}), difference {s['delta']:+.0%}"
            + (f"; newly solved: {', '.join(s['gained'][:8])}" if s["gained"] else "") + (f"; no longer solved: {', '.join(s['lost'][:8])}" if s["lost"] else ""))


def write_outputs(result: dict, out: str | Path) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in result["rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(result["summary"], indent=1))
    s = result["summary"]
    lines = ["# Code tests", "", verdict_text(s), ""]
    failed = [r for r in result["rows"] if not r["tuned"]["passed"]][:10]
    if failed:
        lines += ["## Tasks the tuned model failed", ""] + [f"- **{r['id']}**: {r['tuned']['error'] or 'wrong result'}" for r in failed]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return ["results.jsonl", "summary.json", "report.md"]


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Code tests: base against tuned model.", formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tasks", required=True, help="JSONL file of code tasks with their tests")
    r.add_argument("--url", default="", help="chat server to test (one model)")
    r.add_argument("--tuned-url", default="", help="chat server of the tuned model")
    r.add_argument("--base-url", default="", help="chat server of the base model")
    r.add_argument("--answers", help="a file with id, base and tuned fields instead of servers")
    r.add_argument("--allow-run-code", action="store_true", help="confirm that code written by a model may be run here")
    r.add_argument("--timeout", type=int, default=10, help="seconds per program")
    r.add_argument("--memory-mb", type=int, default=2048, help="memory limit for each program, in MB (default 2048)")
    r.add_argument("--limit", type=int, default=0, help="test only the first N tasks (0: all)")
    r.add_argument("--max-tokens", type=int, default=768, help="longest answer the model may write (default 768)")
    r.add_argument("--out", default="codetests", help="folder for the report (default codetests)")
    r.add_argument("--mlflow-run", help="MLflow run to store the scores with")
    a = p.parse_args(argv)
    if not a.allow_run_code:
        print("error: this runs code written by a model. Run it in a job with nothing to lose, and add --allow-run-code to confirm.")
        return 1
    try:
        tasks = load_tasks(a.tasks, a.limit)
        if a.answers:
            have = {str(row.get("id") or row.get("task_id")): row for _n, row, _r in rows_io.iter_rows(a.answers) if row}
            for t in tasks:
                row = have.get(t["id"])
                if not row or "base" not in row or "tuned" not in row:
                    raise CodeTestError(f"--answers has no base and tuned answer for task {t['id']}")
                t["base"], t["tuned"] = str(row["base"]), str(row["tuned"])
        else:
            get_answers(tasks, url=a.url, tuned_url=a.tuned_url, base_url=a.base_url, max_tokens=a.max_tokens, progress=lambda m: print(m, flush=True))
        result = run(tasks, a.timeout, a.memory_mb, progress=lambda m: print(m, flush=True))
    except (CodeTestError, llm_client.ClientError, rows_io.RowsError) as e:
        print(f"error: {e}")
        return 1
    files = write_outputs(result, a.out)
    print("\n" + verdict_text(result["summary"]))
    print(f"wrote {', '.join(str(Path(a.out) / f) for f in files)}")
    if a.mlflow_run:
        from .evaluate import _store_default
        from .register import make_client
        c = make_client(_store_default())
        s = result["summary"]
        for k in ("base_pass_at_1", "tuned_pass_at_1", "delta"):
            c.log_metric(a.mlflow_run, f"code_{k}", float(s[k]))
        c.log_artifacts(a.mlflow_run, a.out, "code_tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
