"""What the ExaAI dashboard shows: your jobs with live training numbers, their nodes, recent MLflow runs,
partition limits and faulty nodes.

Everything is read from places that already exist (Slurm, the job log, the Ray Dashboard of each running job, the
MLflow file store, the list of faulty nodes), so the page costs the jobs nothing. The slow parts are cached for a few
seconds. All outside calls are passed in, which keeps this module testable without a cluster.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .. import diskguard, paths
from . import fullmodel

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
RAY_PREFIX = re.compile(r"^\((?:RayTrainWorker|TrainController|raylet|PlacementGroupCleaner)[^)]*\)\s*")
STATUS_NAMES = {"1": "RUNNING", "2": "SCHEDULED", "3": "FINISHED", "4": "FAILED", "5": "KILLED"}
LOG_TAIL_BYTES = 96 * 1024
LOG_HEAD_BYTES = 48 * 1024


# What Ray prints on every node while a job's nodes shut down: the agents' command lines (thousands of "" each), the grace-period notes,
# the state dumps and the nodes losing touch with each other. Harmless, but on many nodes it buries the real end of the log.
RAY_SHUTDOWN = re.compile(r'^\s*""|^\[state-dump\]|scripts\.py:\d+ -- (Send termination request|Stopped only \d+ out of|You can also use `--force`)'
                          r'|\(raylet\) (ray_syncer\S*: (Connection to the node was broken|Failed to (read|send) a message)|memory_monitor_utils\.cc:\d+: Got negative used memory)')


def clean(text: str) -> str:
    """The text without colour codes, without Ray's '(RayTrainWorker pid=…)' prefixes and without Ray's shutdown messages."""
    return "\n".join(RAY_PREFIX.sub("", line) for line in ANSI.sub("", text).splitlines() if not RAY_SHUTDOWN.search(line))


def parse_duration(text: str) -> Optional[int]:
    """Slurm times ('1-00:00:00', '12:30:05', '7:44') in seconds; None for UNLIMITED or anything unreadable."""
    text = (text or "").strip()
    if not text or text.upper() in ("UNLIMITED", "INFINITE", "N/A", "NOT_SET"):
        return None
    try:
        days = 0
        if "-" in text:
            d, text = text.split("-", 1)
            days = int(d)
        parts = [int(p) for p in text.split(":")]
    except ValueError:
        return None
    while len(parts) < 3:
        parts.insert(0, 0)
    return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def _num(line: str, name: str) -> Optional[float]:
    m = re.search(rf"\b{re.escape(name)}=([0-9.]+(?:[eE][+-]?\d+)?)", line)
    return float(m.group(1)) if m else None


def parse_training(text: str) -> dict:
    """The newest training numbers in a (cleaned) piece of job log: step, loss, speed, MFU and the last evaluation."""
    out: dict[str, Any] = {}
    for line in reversed(text.splitlines()):
        if "step" in line and "loss=" in line and "tok/s=" in line and "step" not in out:
            m = re.search(r"\[epoch (\d+)\]\[step (\d+)\]", line)
            if not m:
                continue
            out.update(epoch=int(m.group(1)), step=int(m.group(2)), loss=_num(line, "loss"), lr=_num(line, "lr"),
                       grad_norm=_num(line, "grad_norm"), tok_s=_num(line, "tok/s"), mfu=_num(line, "MFU"),
                       step_s=_num(line, "step_s"))
        if "eval_loss=" in line and "eval_loss" not in out:
            out["eval_loss"] = _num(line, "eval_loss")
            out["eval_acc"] = _num(line, "eval_acc")
        if "step" in out and "eval_loss" in out:
            break
    return out


_PHASES = {"distributed init": "connecting the GPUs", "build_model": "loading the model", "load model": "loading the model", "load_model": "loading the model", "wrap_model": "preparing the model for the GPUs",
           "resume checkpoint": "looking for a checkpoint to resume", "first batch + first step": "running the first step",
           "data": "loading the data", "load data": "loading the data", "build dataloader": "loading the data"}


def job_stage(text: str) -> dict:
    """Which stage a training job is in, from the newest marker in its (cleaned) log: setup (with what it is doing), training, or
    finishing. Empty when the log says nothing yet."""
    for line in reversed(text.splitlines()):
        l = line.strip()
        if not l:
            continue
        if "=== training exit code" in l or "Training finished" in l or "=== restarted as job" in l or "=== stopped before training" in l:
            return {"stage": "finishing", "label": "finishing"}
        if re.search(r"\[epoch \d+\]\[step \d+\].*loss=", l):
            return {"stage": "training", "label": "training"}
        if "Checkpoint saved" in l:
            return {"stage": "training", "label": "saving a checkpoint"}
        m = re.search(r"\[startup\] '[^']*' took \d+s; now '([^']+)'", l)
        if m:
            return {"stage": "setup", "label": _PHASES.get(m.group(1), m.group(1))}
        if "Loading checkpoint shards" in l:
            return {"stage": "setup", "label": "loading the model"}
        if re.search(r"=== all \d+ nodes are healthy|=== charts:|Started a local Ray|Ray runtime started|symmetric-run", l):
            return {"stage": "setup", "label": "starting Ray on the nodes"}
        if l.startswith("=== node check") or "PROBLEM:" in l:
            return {"stage": "setup", "label": "checking the nodes"}
        if l.startswith("=== bhaskera: job"):
            return {"stage": "setup", "label": "starting"}
    return {}


def config_path_from_log(head: str) -> Optional[str]:
    """The recipe a job runs, from the line the launcher prints at the start of the log."""
    m = (re.search(r"'--config',\s*'([^']+)'", head) or re.search(r"--config\s+(\S+\.ya?ml)", head)
         or re.search(r"^=== bhaskera: job \d+.*?, config (\S+\.ya?ml) ===", head, re.M))      # the job script's first line: there even when it stopped before training
    return m.group(1) if m else None


def max_steps_of(recipe: Path) -> Optional[int]:
    """training.max_steps of a recipe file (read without a YAML library: the key is on a line of its own)."""
    try:
        text = recipe.read_text()
    except OSError:
        return None
    block = re.search(r"^training:\s*\n((?:[ \t]+.*\n|\n)+)", text, re.M)
    m = re.search(r"^[ \t]+max_steps:\s*(\d+)", block.group(1) if block else text, re.M)
    return int(m.group(1)) if m else None


def progress_and_eta(step: Optional[int], max_steps: Optional[int], step_s: Optional[float]) -> tuple[Optional[float], Optional[int]]:
    """(fraction done, seconds left) when they can be told."""
    if not step or not max_steps or max_steps <= 0:
        return None, None
    frac = min(1.0, step / max_steps)
    eta = int(max(0, max_steps - step) * step_s) if step_s else None
    return frac, eta


def parse_squeue(text: str) -> list[dict]:
    """From `squeue -h -o '%i|%j|%T|%P|%D|%N|%l|%M|%r|%k|%V|%S'` (the last field, Slurm's start estimate, may be missing)."""
    jobs = []
    for line in text.splitlines():
        p = line.rstrip("\n").split("|")
        if len(p) < 11:
            continue
        jobs.append({"id": p[0], "name": p[1], "state": p[2], "partition": p[3], "node_count": int(p[4] or 0),
                     "node_list": p[5], "limit_s": parse_duration(p[6]), "elapsed_s": parse_duration(p[7]) or 0,
                     "reason": "" if p[8] in ("None", "") else p[8], "bhaskera": p[9].strip() == "bhaskera",
                     "kind": {"bhaskera": "train", "bhaskera-serve": "serve", "bhaskera-eval": "eval"}.get(p[9].strip(), "other"),
                     "submitted": p[10],
                     "start_est": p[11].strip() if len(p) > 11 and p[2] == "PENDING" and p[11].strip() not in ("", "N/A", "Unknown") else ""})
    return jobs


DATA_JOB_PREFIXES = ("bhaskera-tool-data_tools", "bhaskera-tokenize")
DATA_ACTIONS = {"clean": "Cleaning", "split": "Splitting", "tokenize": "Tokenizing"}


def _option(args: list, flag: str) -> str:
    """The value after ``flag`` in a command's arguments, or ""."""
    if flag in args and args.index(flag) + 1 < len(args):
        return str(args[args.index(flag) + 1])
    return ""


def data_task(args: list) -> Optional[dict]:
    """What a data job started from the page does, from its submit.sh arguments: action, source file and the name it registers."""
    if len(args) >= 2 and args[0] == "tokenize":
        return {"action": "tokenize", "label": DATA_ACTIONS["tokenize"], "source": os.path.basename(str(args[1])), "name": ""}
    if len(args) >= 4 and args[0] == "tool" and args[1] == "data_tools":
        action = str(args[2])
        return {"action": action, "label": DATA_ACTIONS.get(action, "Preparing"), "source": os.path.basename(str(args[3]).rstrip("/")),
                "name": _option(args, "--register")}
    return None


def launched_jobs(folder: Optional[Path]) -> dict:
    """{job id: submit.sh arguments} of the jobs the page started in this run folder."""
    if folder is None:
        return {}
    try:
        data = json.loads((Path(folder) / ".bhaskera" / "launched.json").read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v.get("args") or [] for k, v in data.items() if isinstance(v, dict)}


def share_name(job_id: str, runner=subprocess.run) -> Optional[str]:
    """The name a chat server was started under for people with an API key ("" for one without), from the command that submitted the job.
    None when Slurm cannot say yet. Known while the model still loads, before the server announces itself to the gateway."""
    try:
        line = runner(["sacct", "-X", "-n", "-P", "-j", str(job_id), "-o", "SubmitLine"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"\s--share[ =](\S+)", line)
    return m.group(1) if m else ("" if line else None)


def _gres_type(gres: str) -> str:
    """The GPU type a sinfo GRES string names, "gpu:a100:8" -> "A100"; empty for a plain "gpu:2"."""
    for item in re.split(r",(?![^(]*\))", gres or ""):
        parts = item.split("(")[0].split(":")
        if parts[0] == "gpu" and len(parts) == 3 and not parts[1].isdigit():
            return parts[1].upper()
    return ""


def _gres_gpus(gres: str) -> int:
    """GPUs per node from a sinfo GRES string such as "gpu:2", "gpu:a100:8(S:0-1)" or "gpu:2,shard:4"."""
    for item in re.split(r",(?![^(]*\))", gres or ""):
        item = item.split("(")[0]
        if item.startswith("gpu:"):
            n = item.rsplit(":", 1)[-1]
            if n.isdigit():
                return int(n)
    return 0


def parse_sinfo_gpus(text: str) -> list[dict]:
    """Free and total GPUs per partition, from `sinfo -h -o '%R|%a|%F|%G'` (one line per partition and node type).

    Free counts the GPUs of idle nodes only: a node another job holds part of is counted as busy, since most jobs ask for whole nodes.
    A partition whose nodes differ is marked mixed: GPUs per node is the smallest count (a job asking for it fits every node) and
    gpu_name lists each type."""
    parts: dict[str, dict] = {}
    for line in text.splitlines():
        p = line.strip().split("|")
        if len(p) < 4:
            continue
        name, avail, counts, gres = p[0], p[1], p[2], p[3]
        try:
            alloc, idle, other, total = (int(x) for x in counts.split("/"))
        except ValueError:
            continue
        gpn = _gres_gpus(gres)
        row = parts.setdefault(name, {"partition": name, "up": avail == "up", "gpus_per_node": gpn, "free_nodes": 0, "busy_nodes": 0,
                                      "down_nodes": 0, "nodes": 0, "free_gpus": 0, "gpus": 0, "gpu_name": _gres_type(gres)})
        row["free_nodes"] += idle; row["busy_nodes"] += alloc; row["down_nodes"] += other; row["nodes"] += total
        row["free_gpus"] += idle * gpn; row["gpus"] += total * gpn
        if gpn != row["gpus_per_node"] or (_gres_type(gres) and row["gpu_name"] and _gres_type(gres) not in row["gpu_name"].split("/")):
            row["mixed"] = True
        row["gpus_per_node"] = min(row["gpus_per_node"], gpn) if row["gpus_per_node"] and gpn else max(row["gpus_per_node"], gpn)
        t = _gres_type(gres)
        if t and t not in row["gpu_name"].split("/"):
            row["gpu_name"] = f"{row['gpu_name']}/{t}" if row["gpu_name"] else t
    return [r for r in parts.values() if r["gpus"]]


# Only idle is free: sinfo counts reserved and planned nodes as idle, but they are held.
_FREE = {"idle"}
_HELD = {"resv", "reserved"}
_BUSY = {"alloc", "mix", "comp", "completing", "allocated", "mixed", "drng", "draining", "plnd", "planned"}


def parse_sinfo_nodes(text: str) -> dict:
    """Node names by partition and state, from `sinfo -h -N -o '%N|%R|%t'`: {partition: {"free": [...], "reserved": [...], "busy": [...], "down": [...]}}.
    Free is idle only; reserved nodes are "reserved"; mixed, draining and planned count as busy; every other state is down."""
    out: dict[str, dict] = {}
    for line in text.splitlines():
        p = line.strip().split("|")
        if len(p) < 3 or not p[0]:
            continue
        st = p[2].strip().rstrip("*~#!%$@^-+").lower()
        kind = "free" if st in _FREE else "reserved" if st in _HELD else "busy" if st in _BUSY else "down"
        names = out.setdefault(p[1].strip(), {"free": [], "reserved": [], "busy": [], "down": []})[kind]
        if p[0] not in names:
            names.append(p[0])
    for groups in out.values():
        for names in groups.values():
            names.sort(key=lambda n: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)])
    return out


def expand_hostlist(text: str) -> list[str]:
    """Slurm's short form to names: cbcn[0001-0003,0007],gpu5 -> cbcn0001 cbcn0002 cbcn0003 cbcn0007 gpu5 (zero padding kept)."""
    out, depth, cur, parts = [], 0, "", []
    for ch in text.strip():
        if ch == "," and depth == 0:
            parts.append(cur); cur = ""
            continue
        depth += ch == "["; depth -= ch == "]"
        cur += ch
    if cur:
        parts.append(cur)
    for part in parts:
        m = re.fullmatch(r"([^\[]*)\[([^\]]+)\](.*)", part)
        if not m:
            out.append(part)
            continue
        head, body, tail = m.groups()
        for r in body.split(","):
            a, _, b = r.partition("-")
            if b and a.isdigit() and b.isdigit():
                out.extend(f"{head}{str(i).zfill(len(a))}{tail}" for i in range(int(a), int(b) + 1))
            else:
                out.append(head + a + tail)
    return out


def grouped_to_nodes(text: str) -> str:
    """`sinfo -h -o '%R|%t|%N'` (one line per partition and state, fast) as the per-node lines parse_sinfo_nodes reads.
    `sinfo -N` gives the same, but takes about a minute on a large cluster."""
    lines = []
    for line in text.splitlines():
        p = line.strip().split("|")
        if len(p) >= 3 and p[2].strip():
            lines.extend(f"{n}|{p[0].strip()}|{p[1].strip()}" for n in expand_hostlist(p[2]))
    return "\n".join(lines)


_GPU_CACHE: list = [0.0, None]
GPU_CACHE_S = 15.0


def gpu_availability() -> dict:
    """What the GPU partitions have free, kept for GPU_CACHE_S seconds: every open page asks every 30 s and sinfo on a busy
    login node takes about half a second, so several pages or tabs share one answer."""
    import time
    now = time.monotonic()
    if _GPU_CACHE[1] is not None and now - _GPU_CACHE[0] < GPU_CACHE_S:
        return _GPU_CACHE[1]
    out = _gpu_availability_now()
    _GPU_CACHE[0], _GPU_CACHE[1] = now, out
    return out


def _gpu_availability_now() -> dict:
    """What the GPU partitions of the cluster have free right now (empty when sinfo is not there)."""
    try:
        out = subprocess.run(["sinfo", "-h", "-o", "%R|%a|%F|%G"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return {"partitions": [], "error": "sinfo is not available here"}
    rows = sorted(parse_sinfo_gpus(out), key=lambda r: (-r["free_gpus"], r["partition"]))
    try:
        from . import cluster_profile
        prof = cluster_profile.current()
        name, rules = prof.gpu_name, sorted(prof.partitions, key=lambda r: r.max_nodes)
    except Exception:
        name, rules = "", []
    sizes, low = {}, 1
    for rule in rules:                               # a job goes to the first partition that fits, so each one takes a range of sizes
        sizes.setdefault(rule.name, (low, rule.max_nodes))
        low = rule.max_nodes + 1
    for r in rows:
        r["gpu_name"] = r.get("gpu_name") or name
        if r["partition"] in sizes:
            r["min_nodes"], r["max_nodes"] = sizes[r["partition"]]
    try:
        names = parse_sinfo_nodes(grouped_to_nodes(subprocess.run(["sinfo", "-h", "-o", "%R|%t|%N"], capture_output=True, text=True, timeout=30).stdout))
    except (OSError, subprocess.SubprocessError):
        names = {}
    for r in rows:
        if r["partition"] in names:
            nn = r["node_names"] = names[r["partition"]]
            # %F counts reserved and planned nodes as idle; the node states say what they really are
            r["free_nodes"], r["reserved_nodes"] = len(nn["free"]), len(nn["reserved"])
            r["busy_nodes"], r["down_nodes"] = len(nn["busy"]), len(nn["down"])
            r["free_gpus"] = r["free_nodes"] * (r.get("gpus_per_node") or 0)
    return {"partitions": rows, "free_gpus": sum(r["free_gpus"] for r in rows if r["up"])}


def _last_value(path: Path) -> Optional[float]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 400))
            lines = f.read().decode(errors="replace").strip().splitlines()
        return float(lines[-1].split()[1]) if lines else None
    except (OSError, ValueError, IndexError):
        return None


def _energy_kwh(path: Path) -> Optional[tuple[float, float]]:
    """(kWh, average kW) a run used on its GPUs, from the summed GPU power it logged (a line per reading: ms, watts, step).

    The area under the power curve between the first and the last reading. GPUs only: no CPUs, fans or network."""
    try:
        pts = []
        for line in path.read_text().splitlines():
            a = line.split()
            if len(a) >= 2:
                pts.append((int(a[0]) / 1000.0, float(a[1])))
    except (OSError, ValueError):
        return None
    if len(pts) < 2:
        return None
    pts.sort()
    joules = sum((t2 - t1) * (w1 + w2) / 2.0 for (t1, w1), (t2, w2) in zip(pts, pts[1:]))
    span = pts[-1][0] - pts[0][0]
    if span <= 0 or joules <= 0:
        return None
    return joules / 3.6e6, joules / span / 1000.0


def _min_value(path: Path) -> Optional[float]:
    try:
        values = [float(l.split()[1]) for l in path.read_text().splitlines() if l.strip()]
        return min(values) if values else None
    except (OSError, ValueError, IndexError):
        return None


def _meta(path: Path) -> dict:
    out = {}
    try:
        for line in path.read_text().splitlines():
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip().strip("'\"")
    except OSError:
        pass
    return out


def _tag(run: Path, name: str) -> str:
    try:
        return (run / "tags" / name).read_text().strip()
    except OSError:
        return ""


def _base_model(run: Path) -> str:
    """The model a run trained, as its folder or hub name ends (Qwen3-14B), from the logged config."""
    try:
        name = (run / "params" / "model.name").read_text().strip()
    except OSError:
        return ""
    return name.rstrip("/").rsplit("/", 1)[-1]


STALE_AFTER_S = 20 * 60


def _experiment_names(store: Path) -> dict:
    """{experiment folder: its name} of an MLflow file store."""
    names = {}
    for meta in store.glob("*/meta.yaml"):
        names[meta.parent.name] = _meta(meta).get("name", "")
    return names


def is_bhaskera_run(run: Path, experiments: dict) -> bool:
    """Whether ExaAI made the run: it carries the tag ``framework: bhaskera`` (written by every run since the tag exists), or it is filed
    in an experiment whose name starts with ``bhaskera`` (the default experiment of ExaAI's older runs). Runs of other tools are not ours."""
    return _tag(run, "framework") == "bhaskera" or experiments.get(run.parent.name, "").lower().startswith("bhaskera")


def _lm_eval_deltas(metrics: Path) -> dict:
    """{task_metric: change} of the benchmark comparison stored by bhaskera.launcher.evaluate (files lmeval_*_delta)."""
    out = {}
    try:
        for entry in os.scandir(metrics):
            if entry.name.startswith("lmeval_") and entry.name.endswith("_delta"):
                value = _last_value(Path(entry.path))
                if value is not None:
                    out[entry.name[len("lmeval_"):-len("_delta")]] = value
    except OSError:
        pass
    return out


def _lm_eval_scores(metrics: Path) -> dict:
    """{task_metric: {base, tuned, noise, sig}} stored by bhaskera.launcher.evaluate (files lmeval_*_base, _tuned and _noise).
    sig: whether the change is bigger than twice its error margin (None when the test gave no margin)."""
    out: dict = {}
    try:
        for entry in os.scandir(metrics):
            if entry.name.startswith("lmeval_"):
                for side in ("base", "tuned", "noise"):
                    if entry.name.endswith("_" + side):
                        value = _last_value(Path(entry.path))
                        if value is not None:
                            out.setdefault(entry.name[len("lmeval_"):-len(side) - 1], {})[side] = value
    except OSError:
        pass
    for x in out.values():
        both = x.get("base") is not None and x.get("tuned") is not None
        x["sig"] = abs(x["tuned"] - x["base"]) > 2 * x["noise"] if both and x.get("noise") is not None else None
    return {k: x for k, x in out.items() if "base" in x or "tuned" in x}


def _newest_mtime(metrics: Path, fallback: Path) -> float:
    """When a run last wrote a number (older versions never closed their runs, so 'running' can be a long time ago)."""
    newest = 0.0
    try:
        for entry in os.scandir(metrics):
            newest = max(newest, entry.stat().st_mtime)
    except OSError:
        pass
    if not newest:
        try:
            newest = fallback.stat().st_mtime
        except OSError:
            pass
    return newest


def recent_runs(store: str | Path, limit: int = 40, now: Optional[float] = None) -> list[dict]:
    """The newest runs in an MLflow file store, read from the small files of each run (fast with hundreds of runs)."""
    store = Path(store)
    now = time.time() if now is None else now
    metas = []
    for meta in store.glob("*/*/meta.yaml"):
        try:
            metas.append((meta.stat().st_mtime, meta))
        except OSError:
            continue
    metas.sort(reverse=True)
    runs = []
    experiments = _experiment_names(store)
    for _mtime, meta in metas:
        if len(runs) >= limit:
            break
        info = _meta(meta)
        if info.get("lifecycle_stage") == "deleted" or not info.get("run_name"):
            continue
        run = meta.parent
        if not is_bhaskera_run(run, experiments):
            continue
        try:
            started = int(info.get("start_time", "0")) / 1000.0
            ended = int(info["end_time"]) / 1000.0 if info.get("end_time", "null") not in ("null", "") else None
        except ValueError:
            started, ended = 0.0, None
        status = STATUS_NAMES.get(info.get("status", ""), "UNKNOWN")
        metrics = run / "metrics"
        stale = status == "RUNNING" and now - _newest_mtime(metrics, meta) > STALE_AFTER_S
        adapter = (run / "artifacts" / "adapter" / "adapter_config.json").exists()
        power = metrics / "system" / "cluster_gpu_power_w_sum"      # system/ since runs keep hardware readings apart
        energy = _energy_kwh(power if power.is_file() else metrics / "cluster_gpu_power_w_sum")
        runs.append({
            "energy_kwh": round(energy[0], 3) if energy else None, "avg_kw": round(energy[1], 2) if energy else None,
            "has_adapter": adapter, "has_model": adapter or (status != "RUNNING" and bool(fullmodel.steps(run))), "lm_eval": _lm_eval_deltas(metrics), "lm_scores": _lm_eval_scores(metrics),
            "run_id": run.name, "experiment_id": run.parent.name, "name": info["run_name"], "status": status,
            "started": started, "duration_s": int((ended or now) - started) if started else None, "stale": stale,
            "job": _tag(run, "slurm_job"), "group": _tag(run, "group"), "model": _base_model(run),
            "dataset": ({"name": _tag(run, "dataset.name"), "version": _tag(run, "dataset.version"), "status": _tag(run, "dataset.status")}
                        if _tag(run, "dataset.name") else None),
            "loss": _last_value(metrics / "loss"), "eval_loss": _min_value(metrics / "eval_loss"),
            "eval_acc": _last_value(metrics / "eval_accuracy"), "mfu": _last_value(metrics / "throughput_mfu_pct"),
        })
    return runs


def fetch_serve_health(port: int, timeout: float = 3.0) -> Optional[dict]:
    """/health of a chat server (reached through the hub's ssh link), or None when it does not answer."""
    try:
        from .ray_hub import connection
        conn = connection(port, timeout=timeout)
        conn.request("GET", "/health", headers={"Host": "localhost"})
        resp = conn.getresponse()
        return json.loads(resp.read()) if resp.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def fetch_ray_nodes(port: int, timeout: float = 3.0) -> list[dict]:
    """The nodes of a job with their GPU load, from the job's Ray Dashboard (reached through the hub's ssh link)."""
    try:
        from .ray_hub import connection
        conn = connection(port, timeout=timeout)
        conn.request("GET", "/nodes?view=summary", headers={"Host": "localhost:8265"})
        resp = conn.getresponse()
        if resp.status != 200:
            return []
        rows = json.loads(resp.read())["data"]["summary"]
    except (OSError, ValueError, KeyError, http.client.HTTPException):
        return []
    nodes = []
    for n in rows:
        gpus = [{"util": g.get("utilizationGpu"), "mem_used": g.get("memoryUsed"), "mem_total": g.get("memoryTotal")}
                for g in n.get("gpus") or []]
        nodes.append({"host": n.get("hostname", "?"), "alive": (n.get("raylet") or {}).get("state", "ALIVE") == "ALIVE",
                      "cpu": n.get("cpu"), "gpus": gpus})
    return sorted(nodes, key=lambda n: n["host"])


def read_head_tail(path: Path) -> tuple[str, str]:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(LOG_HEAD_BYTES).decode(errors="replace")
            f.seek(max(0, size - LOG_TAIL_BYTES))
            tail = f.read().decode(errors="replace")
        return head, tail
    except OSError:
        return "", ""


def scontrol_job(job_id: str) -> dict:
    """User, log file and working folder of a job, from `scontrol show job`."""
    try:
        out = subprocess.run(["scontrol", "show", "job", job_id], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    fields = dict(re.findall(r"(\w+)=(\S+)", out))
    return {"user": fields.get("UserId", "").split("(")[0], "stdout": fields.get("StdOut", ""), "stderr": fields.get("StdErr", ""),
            "workdir": fields.get("WorkDir", "")}


class StateBuilder:
    """Collects everything the page shows into one dict. Slow lookups are cached for ``ttl`` seconds."""

    def __init__(self, hub, store: str, user: str, *, list_jobs: Optional[Callable[[], list[dict]]] = None,
                 job_files: Callable[[str], dict] = scontrol_job, ray_nodes: Callable[[int], list[dict]] = fetch_ray_nodes,
                 serve_health: Callable[[int], Optional[dict]] = fetch_serve_health,
                 bad_nodes: Optional[Callable[[], dict]] = None, partitions: Optional[Callable[[list[str]], list[dict]]] = None,
                 version: str = "", docs_url: str = "", ttl: float = 8.0, clock: Callable[[], float] = time.time,
                 list_ended: Optional[Callable[[], list[dict]]] = None):
        self.hub, self.store, self.user = hub, store, user
        self._list_jobs, self._job_files, self._ray_nodes = list_jobs or squeue_jobs, job_files, ray_nodes
        self._serve_health = serve_health
        self._list_ended = list_ended or EndedHistory()
        self._bad_nodes = bad_nodes or _load_bad_nodes
        self._partitions = partitions or partition_status
        self.version, self.docs_url, self.ttl, self._clock = version, docs_url, ttl, clock
        self._cache: dict[str, tuple[float, Any]] = {}
        self._shares: dict[str, str] = {}
        self._lock = threading.Lock()
        self._busy: dict[str, threading.Event] = {}      # lookups under way: a second caller waits for the first instead of asking again
        self._timing = threading.local()                 # how long each part of the build in this thread took (ms)

    def forget(self, *keys: str) -> None:
        """Drop remembered answers (all of them when none is named), so the next refresh reads the store again."""
        with self._lock:
            for k in keys or list(self._cache):
                self._cache.pop(k, None)

    def _cached(self, key: str, ttl: float, make: Callable[[], Any]) -> Any:
        """The remembered answer while it is younger than ttl, else a new one. Requests that arrive while one is being made wait for it
        rather than asking Slurm or the disk again (the page refreshes every few seconds, and refreshes can overlap)."""
        while True:
            now = self._clock()
            with self._lock:
                hit = self._cache.get(key)
                if hit and now - hit[0] < ttl:
                    return hit[1]
                busy = self._busy.get(key)
                if busy is None:
                    busy = self._busy[key] = threading.Event()
                    break
            busy.wait(120)                               # someone else is making it; then read what they made
        try:
            value = self._timed(key, make)
            with self._lock:
                self._cache[key] = (now, value)
            return value
        finally:
            with self._lock:
                self._busy.pop(key, None)
            busy.set()

    def _in_background(self, key: str, ttl: float, make: Callable[[], Any], default: Any, wait: float = 1.0) -> Any:
        """Like _cached, but never holds up the page: an old answer is returned at once while a new one is made in a thread. With no answer
        yet, wait up to ``wait`` seconds for the first one, then return ``default`` (the next refresh has it)."""
        now = self._clock()
        with self._lock:
            hit = self._cache.get(key)
            stale = not hit or now - hit[0] >= ttl
            busy = self._busy.get(key)
            start = stale and busy is None
            if start:
                busy = self._busy[key] = threading.Event()
        if start:
            threading.Thread(target=self._fill, args=(key, make, busy), name=f"state-{key}", daemon=True).start()
        if hit:
            return hit[1]
        if busy is not None and wait > 0:
            busy.wait(wait)
        with self._lock:
            hit = self._cache.get(key)
        return hit[1] if hit else default

    def _fill(self, key: str, make: Callable[[], Any], busy: threading.Event) -> None:
        try:
            value = self._timed(key, make)
            with self._lock:
                self._cache[key] = (self._clock(), value)
        except Exception:                                # the old answer stays; the next refresh tries again
            pass
        finally:
            with self._lock:
                self._busy.pop(key, None)
            busy.set()

    def prefetch(self) -> None:
        """Start the slow lookups now (when the page starts), so the first visit does not wait for them."""
        self._in_background("ended", 30.0, self._ended, [], wait=0)

    def _timed(self, key: str, make: Callable[[], Any]) -> Any:
        t = time.perf_counter()
        try:
            return make()
        finally:
            parts = getattr(self._timing, "parts", None)
            if parts is not None:
                name = key.split(":")[0]
                parts[name] = parts.get(name, 0.0) + (time.perf_counter() - t) * 1000

    def _job_detail(self, job: dict, link) -> dict:
        """Live numbers of one running job: training line from the log, progress, and the load of its nodes."""
        detail: dict[str, Any] = {}
        files = self._cached(f"files:{job['id']}", 60.0, lambda: self._job_files(job["id"]))
        if files.get("stdout"):
            head, tail = self._cached(f"log:{job['id']}", self.ttl, lambda: read_head_tail(Path(files["stdout"])))
            detail["train"] = parse_training(clean(tail))
            detail["train"].update({"stage_" + k: v for k, v in job_stage(clean(tail)).items()})
            config = config_path_from_log(head)
            if config:
                recipe = Path(config) if os.path.isabs(config) else Path(files.get("workdir", ".")) / config
                max_steps = self._cached(f"steps:{job['id']}", 300.0, lambda: max_steps_of(recipe))
                t = detail["train"]
                t["max_steps"] = max_steps
                t["progress"], t["eta_s"] = progress_and_eta(t.get("step"), max_steps, t.get("step_s"))
        if link is not None:
            detail["nodes"] = self._cached(f"nodes:{job['id']}", self.ttl, lambda: self._ray_nodes(link.ray_port))
        return detail

    def _credits(self) -> Optional[dict]:
        try:
            from . import credits
            return credits.current()
        except Exception:                                # the ring is a nice-to-have: never let it break the page
            return None

    def _share_of(self, job_id: str) -> str:
        """Never changes while a job lives, so Slurm is asked until it answers and then no more."""
        if job_id not in self._shares:
            from . import share
            name = next((e["share"] for e in share.endpoints() if e["id"] == job_id), None)
            if name is None:
                name = self._cached(f"share:{job_id}", 20.0, lambda: share_name(job_id))
            if name is None:
                return ""
            self._shares[job_id] = name
        return self._shares[job_id]

    def build(self) -> dict:
        """Everything the page shows. ``timing`` says how many milliseconds each part took in this build (0 when it was remembered),
        and the page server sends the same numbers as a Server-Timing header, so a browser's network panel shows them."""
        self._timing.parts = parts = {}
        t0 = time.perf_counter()
        try:
            out = self._build()
        finally:
            self._timing.parts = None
        out["timing"] = {**{k: round(v, 1) for k, v in parts.items()}, "total": round((time.perf_counter() - t0) * 1000, 1)}
        return out

    def _build(self) -> dict:
        jobs = self._cached("squeue", 4.0, self._list_jobs)
        links = {l.job_id: l for l in self.hub.links()}
        runs = self._cached("runs", 15.0, lambda: recent_runs(self.store))
        active = {j["id"] for j in jobs}
        for r in runs:                                   # a run of a job that is still queued or running is not stalled
            if r["stale"] and r["job"] in active:
                r["stale"] = False
        by_job = {r["job"]: r for r in runs if r["job"]}
        out_jobs = []
        for job in jobs:
            item = dict(job)
            link = links.get(job["id"])
            item["linked"] = link is not None
            item["run"] = by_job.get(job["id"])
            if job.get("kind") == "serve":
                item["share"] = self._share_of(job["id"])
            if job["name"].startswith(DATA_JOB_PREFIXES):
                started = self._cached("launched", 4.0, lambda: launched_jobs(paths.run_folder()))
                item["data_task"] = data_task(started.get(job["id"], []))
            if job["state"] in ("RUNNING", "COMPLETING") and job.get("kind") == "serve":
                health = self._cached(f"serve:{job['id']}", self.ttl, lambda port=link.serve_port: self._serve_health(port)) if link and link.serve_port else None
                item["serve"] = {"ready": bool(health), **(health or {})}
            elif job["state"] in ("RUNNING", "COMPLETING"):
                item.update(self._job_detail(job, link))
            out_jobs.append(item)
        nodes = [n for j in out_jobs for n in j.get("nodes", [])]
        utils = [g["util"] for n in nodes for g in n["gpus"] if g.get("util") is not None]
        running = [j for j in out_jobs if j["state"] == "RUNNING"]
        bad = self._bad_nodes()
        from . import cluster_profile
        profile = cluster_profile.current()
        known = sorted({j["partition"] for j in jobs} | {r.name for r in profile.partitions})
        seen_gpus = [len(n["gpus"]) for n in nodes if n.get("gpus")]
        per_node = profile.gpus_per_node or (max(seen_gpus) if seen_gpus else None)
        return {
            "now": self._clock(), "user": self.user, "version": self.version,
            "docs_url": self.docs_url or profile.docs_url, "cluster": profile.name, "gpus_per_node": per_node,
            "jobs": out_jobs,
            "ended": self._in_background("ended", 30.0, self._ended, []),
            "runs": runs,
            "disk": self._cached("disk", 30.0, lambda: diskguard.run_folder_status(paths.run_folder())),
            "workdir": str(paths.run_folder() or ""),
            "workdirs": [str(p) for p in self._cached("workdirs", 30.0, paths.remembered)],
            "bad_nodes": [{"host": h, "since": t, "reason": why} for h, (t, why) in sorted(bad.items())],
            "partitions": self._in_background("partitions", 30.0, lambda: self._partitions(known), []),
            "credits": self._cached("credits", 300.0, self._credits),
            "totals": {"running": len(running), "queued": sum(1 for j in out_jobs if j["state"] == "PENDING"),
                       "nodes": sum(j["node_count"] for j in running),
                       "gpus": per_node * sum(j["node_count"] for j in running) if per_node else None,
                       "gpu_util": round(sum(utils) / len(utils)) if utils else None},
        }

    def _ended(self) -> list[dict]:
        """Every ended job (see _history_hours), with the reason for those that did not complete (read once from their logs)."""
        out = []
        hidden = hidden_jobs()
        for job in [j for j in self._list_ended() if j["id"] not in hidden]:
            item = dict(job)
            log = ended_log(job)
            item["log"] = str(log) if log else ""
            if job["state"] != "COMPLETED" and log:
                try:
                    st = log.stat()
                    key = (str(log), st.st_size, st.st_mtime)
                except OSError:
                    key = None
                if key is None or key not in _REASONS:
                    _head, tail = read_head_tail(log)
                    reason = failure_reason(tail)
                    if key is None:
                        item["reason"] = reason
                        out.append(item)
                        continue
                    _REASONS[key] = reason
                item["reason"] = _REASONS[key]
            out.append(item)
        return out

    def _log_files(self, job_id: str) -> Optional[dict]:
        """The log files of one of this user's jobs (running, or ended in the last day); None if there are none or they are someone else's."""
        if not re.fullmatch(r"\d+", job_id or ""):
            return None
        files = self._job_files(job_id)
        if not files.get("stdout"):                       # Slurm has forgotten it: an ended job of this user's, from sacct
            ended = next((j for j in self._cached("ended", 30.0, self._ended) if j["id"] == job_id), None)
            if ended and ended.get("log"):
                files = {"stdout": ended["log"], "user": self.user}
        if not files.get("stdout") or files.get("user") != self.user:
            return None
        return files

    def log_path(self, job_id: str) -> Optional[Path]:
        """The whole log file of one of this user's jobs, for "View full log" (sent in pieces, never read whole)."""
        files = self._log_files(job_id)
        p = Path(files["stdout"]) if files else None
        return p if p is not None and p.is_file() else None

    def log(self, job_id: str, lines: int = 300) -> dict:
        """The end of the log of one of this user's jobs, running or ended in the last day."""
        if not re.fullmatch(r"\d+", job_id or ""):
            return {"error": "bad job id"}
        files = self._log_files(job_id)
        if not files:
            return {"error": "no log for this job"}
        _head, tail = read_head_tail(Path(files["stdout"]))
        rows = clean(tail).splitlines()
        rows = [r for r in rows if r.strip()][-max(10, min(lines, 1000)):]
        return {"job": job_id, "lines": rows, "path": str(files["stdout"]), "err_path": str(files.get("stderr") or "")}


ENDED_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}
_TASKS = ("train", "serve", "eval", "judge", "tokenize", "tool")


def _hidden_file() -> Path:
    from .. import paths
    return paths.state_dir() / "hidden_jobs.json"


def hidden_jobs() -> set:
    """Ended jobs the user took off the Jobs page (their logs and results stay)."""
    try:
        data = json.loads(_hidden_file().read_text())
        return {str(i) for i in data} if isinstance(data, list) else set()
    except (OSError, ValueError):
        return set()


def hide_jobs(ids: list) -> int:
    """Take ended jobs off the Jobs page. Kept per user; only the newest 2000 ids are remembered."""
    keep = [i for i in json.loads(_hidden_file().read_text())] if _hidden_file().is_file() else []
    new = [i for i in dict.fromkeys(str(i) for i in ids) if i.isdigit() and i not in set(map(str, keep))]
    keep = (list(map(str, keep)) + new)[-2000:]
    f = _hidden_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(keep))
    tmp.replace(f)
    return len(new)


def parse_sacct(text: str, run_folder: str = "") -> list[dict]:
    """Ended jobs from ``sacct -X -n -P -o JobID,JobName,State,ExitCode,End,WorkDir,Partition,NNodes,Elapsed`` (Elapsed may be missing): the ExaAI jobs only, i.e. those named
    bhaskera-<task>-... or started from the run folder. Newest first."""
    out = []
    for line in text.splitlines():
        f = line.split("|")
        if len(f) < 8 or not f[0].isdigit():
            continue
        jid, name, state, code, end, workdir, part, nodes = f[:8]
        state = state.split()[0] if state else ""
        if state not in ENDED_STATES or name == "bhaskera-probe":
            continue
        if not (name.startswith("bhaskera-") or (run_folder and workdir.rstrip("/") == run_folder.rstrip("/"))):
            continue
        kind = next((t for t in _TASKS if name.startswith(f"bhaskera-{t}")), "train")
        ran = parse_duration(f[8]) if len(f) > 8 and f[8].strip() else None      # how long it ran; 0 for a job cancelled before it started
        when = lambda i, f=f: f[i].strip() if len(f) > i and f[i].strip() not in ("", "Unknown", "None") else ""      # noqa: E731
        out.append({"id": jid, "name": name, "state": state, "exit_code": code, "end": end, "workdir": workdir, "partition": part,
                    "node_count": int(nodes) if nodes.isdigit() else 0, "kind": kind, "elapsed_s": ran or None,
                    "submitted": when(9), "started": when(10)})
    return sorted(out, key=lambda j: int(j["id"]), reverse=True)


def _history_hours() -> Optional[int]:
    """How far back the page lists ended jobs: every job Slurm still knows (None), or $BHASKERA_JOB_HISTORY_DAYS days when set."""
    v = os.environ.get("BHASKERA_JOB_HISTORY_DAYS", "").strip().lower()
    if not v or v == "all":
        return None
    try:
        return max(1, int(float(v) * 24))
    except ValueError:
        return None


_REASONS: dict = {}      # (log path, size, mtime) -> failure reason: an ended job's log does not change, so it is read once


_SACCT_FIELDS = "JobID,JobName,State,ExitCode,End,WorkDir,Partition,NNodes,Elapsed,Submit,Start"


def _sacct_rows(start: str, timeout: float) -> list[dict]:
    """The ended ExaAI jobs of this user from ``sacct -S <start>``; raises when sacct fails or takes too long. A shared account can have
    hundreds of thousands of jobs, so the lines are read as they come and only ExaAI's are kept (never the whole answer at once)."""
    rf = paths.run_folder()
    keep: list[str] = []
    with subprocess.Popen(["sacct", "-X", "-n", "-P", "-u", os.environ.get("USER", ""), "-S", start, "-o", _SACCT_FIELDS],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as p:
        timer = threading.Timer(timeout, p.kill)
        timer.start()
        try:
            for line in p.stdout:                       # cheap test first: most lines of a shared account are other work
                if "bhaskera-" in line or (rf and str(rf) in line):
                    keep.append(line)
        finally:
            timer.cancel()
        if p.wait() != 0:
            raise subprocess.SubprocessError(f"sacct ended with {p.returncode}")
    return parse_sacct("".join(keep), str(rf) if rf else "")


def sacct_ended(hours: Optional[int] = None, since: Optional[str] = None, timeout: float = 30) -> list[dict]:
    """Ended ExaAI jobs: those that ended after ``since`` (a Slurm time such as 2026-12-27T13:05:00), else in the last ``hours``, else as
    far back as _history_hours() says (no limit: everything Slurm's accounting still holds). An empty list when sacct fails."""
    if since is None:
        hours = _history_hours() if hours is None else hours
        since = f"now-{hours}hours" if hours else "2000-01-01"
    try:
        return _sacct_rows(since, timeout)
    except (OSError, subprocess.SubprocessError):
        return []


class EndedHistory:
    """Every ended ExaAI job of this user, kept up to date cheaply. The whole history is read once (on a shared account that can be
    hundreds of thousands of jobs and take ten seconds or more); after that only the jobs that ended since the last look are asked for,
    which takes a few milliseconds. A job's line never changes once it has ended, so the two together are the whole history."""

    def __init__(self, rows: Optional[Callable[[str, float], list[dict]]] = None, clock: Callable[[], float] = time.time,
                 margin_s: float = 900.0):
        self._rows, self._clock, self._margin = rows or _sacct_rows, clock, margin_s
        self._jobs: Optional[dict[str, dict]] = None
        self._since = 0.0
        self._lock = threading.Lock()

    def __call__(self) -> list[dict]:
        with self._lock:                                 # one look at a time; a second caller gets the answer of the first
            now = self._clock()
            try:
                if self._jobs is None:
                    hours = _history_hours()
                    got = self._rows(f"now-{hours}hours" if hours else "2000-01-01", 300.0)
                    self._jobs = {}
                else:                                    # a margin, so a job that ended while we last looked is not missed
                    got = self._rows(time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self._since - self._margin)), 30.0)
            except (OSError, subprocess.SubprocessError):
                return sorted((self._jobs or {}).values(), key=lambda j: int(j["id"]), reverse=True)    # try again next time
            self._jobs.update((j["id"], j) for j in got)
            self._since = now
            return sorted(self._jobs.values(), key=lambda j: int(j["id"]), reverse=True)


def ended_log(job: dict) -> Optional[Path]:
    """The log of an ended job: <its folder>/logs/<job name>_<id>.out, as the job scripts name it."""
    if not job.get("workdir"):
        return None
    p = Path(job["workdir"]) / "logs" / f"{job['name']}_{job['id']}.out"
    return p if p.is_file() else None


def failure_reason(text: str) -> list[str]:
    """What the job log says about why it stopped, in a few lines: the "why the job failed" section, the node check's verdict,
    or the last error line."""
    lines = [l.rstrip() for l in clean(text).splitlines()]
    for i, l in enumerate(lines):
        if l.startswith("=== why the job failed"):
            body = []
            for x in lines[i + 1:]:
                if x.startswith("==="):
                    if "auto restart" in x:
                        body.append(x.strip("= ").strip())
                    break
                if x.strip():
                    body.append(x.strip())
            return body[:6]
    stop = [i for i, l in enumerate(lines) if l.startswith("=== stopped before training")]
    if stop:
        i = stop[-1]
        start = max((k for k in range(i) if lines[k].startswith("=== node check")), default=max(0, i - 8))
        picked = [x.strip() for x in lines[start + 1:i + 1] if "PROBLEM" in x or x.startswith("===") or x.startswith("    ")]
        return [x.strip("= ").strip() for x in picked][:8]
    errs = [l.strip() for l in lines if re.search(r"(Error|error:|FAILED|Killed|CANCELLED)", l)]
    return errs[-2:]


def squeue_jobs() -> list[dict]:
    fmt = "%i|%j|%T|%P|%D|%N|%l|%M|%r|%k|%V|%S"
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-t", "R,PD,CG", "-o", fmt],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_squeue(out)


def _load_bad_nodes() -> dict:
    from . import bad_nodes
    return bad_nodes.load()


def partition_status(partitions: list[str]) -> list[dict]:
    """Per-partition limits and this user's use of them (see qos.py)."""
    from . import qos
    out = []
    for name in partitions:
        try:
            limits = qos.limits_for(name)
            running, submitted = qos.user_jobs(name)
        except Exception:
            continue
        out.append({"partition": name, "running": running, "submitted": submitted, "max_running": limits.max_running,
                    "max_submitted": limits.max_submitted, "max_hours": limits.max_hours})
    return out
