"""Restart a training job by itself after a node fault, from its last checkpoint.

``train.sbatch`` calls this when the training exits with an error:

    python -m bhaskera.launcher.autorestart decide --log <job log> --config <recipe> --job <job id> --restarts <n> [--map nodes.json]

It reads the job log (the same causes as ``diagnose``) and decides:

* a fault of the **hardware** (a GPU error or a missing GPU, a node's network, a node failure reported by Slurm): the nodes named are put
  on the list of faulty nodes and the job is submitted again, keeping away from them. ``resubmit`` replays the job's own submit line (Slurm
  keeps it) with the nodes added to ``--exclude``; the new job continues from the newest complete checkpoint (model, optimizer, schedule and data
  position), so at most the steps since the last checkpoint are lost. (Slurm cannot be told to avoid nodes after ``scontrol requeue``
  once the job's script has been stopped, so ``requeue`` is only the fallback when resubmitting is not possible);
* anything else (out of memory, a full disk, a wrong recipe, the time limit): not restarted, because the same thing would happen again.

A restart is refused after ``--max-restarts`` (default 2, ``BHASKERA_MAX_RESTARTS``) and when the job restarted before without
saving a new checkpoint in between (a fault that comes back at once is not a node problem). With checkpoints turned off or none saved
yet, one restart is allowed, from the beginning. ``BHASKERA_AUTO_RESTART=0`` turns it off.

``python -m bhaskera.launcher.autorestart resubmit --job <id> --exclude a,b --restarts <n>`` prints the new job's id.

The first line printed is machine-readable: ``requeue <nodes to avoid, comma separated or ->`` or ``stop -``; the rest explains in words.
"""
from __future__ import annotations

from bhaskera import paths

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

from . import bad_nodes, diagnose, resume

DEFAULT_MAX = 2


def failed_hosts(text: str, limit: int = 2) -> list[str]:
    """Nodes the log names as the ones that failed (``srun: error: <node>: task N: Exited``, ``ON <node> CANCELLED``). When many nodes are named, the
    one at fault cannot be told (every task of the job exits after the first failure), so none is returned."""
    import re
    hosts = {m.group(1) for m in re.finditer(r"srun: error: ([\w.-]+): task \d+", text)}
    hosts |= {m.group(1) for m in re.finditer(r"\bON ([\w.-]+) CANCELLED", text)}
    return sorted(hosts) if 0 < len(hosts) <= limit else []


def save_dir_of(config: str) -> tuple[str, bool]:
    """(checkpoint folder of a recipe, checkpoints enabled). The folder is relative to where the job was submitted."""
    try:
        import yaml
        raw = yaml.safe_load(Path(config).read_text()) or {}
    except Exception:
        return "", True
    ck = raw.get("checkpoint") or {}
    return str(ck.get("save_dir") or ""), ck.get("enabled") is not False


def _state_file(job: str, state_dir: Optional[Path]) -> Path:
    """Remembered per chain of restarts (the first job's id), so a replacement job inherits what its predecessor saw."""
    return (state_dir or paths.state_dir()) / f"restarts-{os.environ.get('BHASKERA_RESTART_CHAIN') or job}.json"


def _nodes_to_avoid(hardware: list, log_text: str, remember: bool) -> list[str]:
    """The nodes a restart should stay away from: the hosts the findings name, else the ones the log shows failing.
    With remember=True they are also added to the list of bad nodes that the dashboard and later jobs see."""
    exclude = sorted({f.host for f in hardware if f.host})
    if hardware and not exclude:
        exclude = failed_hosts(log_text)
        if remember:
            for host in exclude:
                bad_nodes.add(host, hardware[0].title)
    elif remember:
        for f in hardware:
            if f.host:
                bad_nodes.add(f.host, f.title)
    return exclude


def _saved_steps(config: str, submit_dir: Optional[str]) -> list[int]:
    """The checkpoint steps the run has saved so far (none when checkpoints are off or the recipe is not given)."""
    save_dir, enabled = save_dir_of(config) if config else ("", True)
    if save_dir and not Path(save_dir).is_absolute():
        save_dir = str(Path(submit_dir or os.getcwd()) / save_dir)
    return resume.checkpoint_steps(save_dir) if (save_dir and enabled) else []


def _reason_not_to_restart(hardware: list, others: list, restarts: int, max_restarts: int) -> Optional[str]:
    """Why a restart makes no sense from the findings alone, or None. A restart only helps against a hardware fault."""
    if os.environ.get("BHASKERA_AUTO_RESTART", "1") == "0":
        return "automatic restart is turned off (BHASKERA_AUTO_RESTART=0)"
    if not hardware:
        what = ", ".join(f.title for f in others) or "no hardware fault found in the log"
        return f"not restarted: {what}; the same thing would happen again, so it needs a change first"
    if others and any(f.kind in ("gpu-oom", "host-oom", "disk") for f in others):
        return "not restarted: the log also shows " + ", ".join(f.title for f in others) + ", which a restart would not fix"
    if restarts >= max_restarts:
        return (f"not restarted: the job was already restarted {restarts} time(s), the limit; resume it by hand once the cause is clear "
                f"(./submit.sh resume --run <run id>)")
    return None


def decide(log_text: str, *, config: str = "", job: str = "0", restarts: int = 0, max_restarts: int = DEFAULT_MAX, ip_map: Optional[dict] = None,
           submit_dir: Optional[str] = None, state_dir: Optional[Path] = None, remember: bool = True) -> dict:
    """{'action': 'requeue'|'stop', 'exclude': [nodes], 'why': text, 'findings': [...], 'step': latest checkpoint step or None}."""
    findings = diagnose.diagnose(log_text, ip_map or {})
    hardware = [f for f in findings if f.hardware]
    others = [f for f in findings if not f.hardware]
    exclude = _nodes_to_avoid(hardware, log_text, remember)
    steps = _saved_steps(config, submit_dir)
    step = steps[-1] if steps else None
    out = {"action": "stop", "exclude": exclude, "findings": [f.kind for f in findings], "step": step, "why": ""}

    why_not = _reason_not_to_restart(hardware, others, restarts, max_restarts)
    if why_not:
        out["why"] = why_not
        return out

    # a restart that saved nothing new since the last one is not a one-off node fault
    state_file = _state_file(job, state_dir)
    try:
        last = json.loads(state_file.read_text())
    except (OSError, ValueError):
        last = {}
    if restarts > 0 and last.get("step") == step:
        out["why"] = "not restarted: it already restarted once and saved no new checkpoint since, so this is not a one-off node fault"
        return out
    if not steps and restarts >= 1:
        out["why"] = "not restarted again: there is no checkpoint to continue from, so another restart would begin from step 0"
        return out
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps({"step": step, "restarts": restarts + 1}))
    except OSError:
        pass
    where = f"from step {step}" if step is not None else "from the beginning (no checkpoint saved yet)"
    nodes = f"; keeping away from {', '.join(exclude)}" if exclude else ""
    out["action"] = "requeue"
    out["why"] = f"{', '.join(f.title for f in hardware)}: restarting the job {where}{nodes} (restart {restarts + 1} of {max_restarts})"
    return out


def decide_serve(log_text: str, *, restarts: int = 0, max_restarts: int = DEFAULT_MAX, remember: bool = True) -> dict:
    """The same answer for a chat server started with --auto-restart. One that was answering is started again whatever stopped it; one that never
    came up only after a hardware fault, because anything else would happen again."""
    findings = diagnose.diagnose(log_text, {})
    hardware = [f for f in findings if f.hardware]
    out = {"action": "stop", "exclude": _nodes_to_avoid(hardware, log_text, remember) if hardware else [], "findings": [f.kind for f in findings], "step": None, "why": ""}
    what = ", ".join(f.title for f in hardware or findings) or "the server stopped by itself"
    if restarts >= max_restarts:
        out["why"] = f"not restarted: the server was already restarted {restarts} time(s), the limit"
    elif not hardware and "=== serving on " not in log_text:
        out["why"] = f"not restarted: {what} before it answered anything; the same thing would happen again, so it needs a change first"
    else:
        out["action"] = "requeue"
        out["why"] = f"{what}: starting the server again (restart {restarts + 1} of {max_restarts})"
    return out


def replacement_command(show_line: str, exclude: list[str], restarts: int, chain: str, time_limit: str = "") -> tuple[list[str], str]:
    """(sbatch command, working folder) that submits the job described by ``scontrol show job -o`` again, away from ``exclude``."""
    m = re.search(r"\bSubmitLine=(.*?) WorkDir=(\S+)", show_line)
    if not m:
        raise ValueError("Slurm did not report the job's submit line")
    tokens = shlex.split(m.group(1))
    if not tokens or os.path.basename(tokens[0]) != "sbatch":
        raise ValueError(f"the job was not submitted with sbatch ({tokens[:1]})")
    kept, old, i = [tokens[0]], [], 1
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--exclude="):
            old += t.split("=", 1)[1].split(","); i += 1
        elif t in ("--exclude", "-x") and i + 1 < len(tokens):
            old += tokens[i + 1].split(","); i += 2
        elif time_limit and t.startswith("--time="):
            i += 1
        elif t.startswith("--export=") or t == "--parsable":
            i += 1
        else:
            kept.append(t); i += 1
    merged = sorted({h for h in old + list(exclude) if h})
    head = ["sbatch", "--parsable", f"--export=ALL,BHASKERA_RESTARTS={restarts + 1},BHASKERA_RESTART_CHAIN={chain}"]
    if time_limit:
        head.append(f"--time={time_limit}")
    if merged:
        head.append("--exclude=" + ",".join(merged))
    return head + kept[1:], m.group(2)


def resubmit(job: str, exclude: list[str], restarts: int, runner=None, time_limit: str = "") -> str:
    """Submit the job again with ``exclude`` added to its excluded nodes; returns the new job id. Raises ValueError with the reason."""
    run = runner or subprocess.run
    shown = run(["scontrol", "show", "job", "-o", str(job)], capture_output=True, text=True)
    if shown.returncode != 0 or not shown.stdout.strip():
        raise ValueError("scontrol could not describe the job: " + (shown.stderr or "").strip()[:200])
    cmd, workdir = replacement_command(shown.stdout, exclude, restarts, os.environ.get("BHASKERA_RESTART_CHAIN") or str(job), time_limit)
    sub = run(cmd, capture_output=True, text=True, cwd=workdir)
    new = (sub.stdout or "").strip().split(";")[0]
    if sub.returncode != 0 or not new.isdigit():
        raise ValueError("sbatch refused the new job: " + ((sub.stderr or sub.stdout) or "").strip()[:300])
    return new


def line(d: dict) -> str:
    return f"{d['action']} {','.join(d['exclude']) or '-'}"


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Decide whether a failed job is restarted by itself.")
    sub = p.add_subparsers(dest="action", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--log", required=True, help="the failed job's log file")
    d.add_argument("--config", default="", help="the recipe the job ran")
    d.add_argument("--serve", action="store_true", help="the job was a chat server")
    d.add_argument("--job", default="0", help="Slurm job id")
    d.add_argument("--restarts", type=int, default=int(os.environ.get("BHASKERA_RESTARTS") or os.environ.get("SLURM_RESTART_COUNT") or 0), help="restarts so far in this chain")
    d.add_argument("--max-restarts", type=int, default=int(os.environ.get("BHASKERA_MAX_RESTARTS", DEFAULT_MAX)), help="most restarts in a row (default 2)")
    d.add_argument("--map", help="JSON file {infiniband address: node}, written by the node check")
    d.add_argument("--submit-dir", default=os.environ.get("SLURM_SUBMIT_DIR", ""), help="folder the job was submitted from")
    r = sub.add_parser("resubmit", help="submit the job again, away from the nodes named; prints the new job id")
    r.add_argument("--job", required=True, help="Slurm job id")
    r.add_argument("--exclude", default="", help="nodes to keep the new job off, comma separated")
    r.add_argument("--restarts", type=int, default=int(os.environ.get("BHASKERA_RESTARTS") or os.environ.get("SLURM_RESTART_COUNT") or 0), help="restarts so far in this chain")
    r.add_argument("--time", default="", help="time limit of the new job (default: the same as before)")
    a = p.parse_args(argv)
    if a.action == "resubmit":
        try:
            print(resubmit(a.job, [h for h in a.exclude.split(",") if h and h != "-"], a.restarts, time_limit=a.time))
            return 0
        except ValueError as e:
            print(f"cannot resubmit: {e}", file=sys.stderr)
            return 1
    ip_map = {}
    if a.map:
        try:
            ip_map = json.load(open(a.map))
        except (OSError, ValueError):
            pass
    try:
        text = Path(a.log).read_text(errors="replace")
    except OSError as e:
        print("stop -")
        print(f"not restarted: cannot read {a.log}: {e}", file=sys.stderr)
        return 0
    result = decide_serve(text, restarts=a.restarts, max_restarts=a.max_restarts) if a.serve else decide(text, config=a.config, job=a.job, restarts=a.restarts, max_restarts=a.max_restarts, ip_map=ip_map, submit_dir=a.submit_dir or None)
    print(line(result))
    print("=== auto restart: " + result["why"] + " ===", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
