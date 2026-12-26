"""More or fewer copies of a shared model, by hand or by itself when the traffic changes.

A copy is one more chat-server job for the same shared name: it is the first job submitted again (same model, options,
GPUs and time limit) and announces itself under the same name, so the gateway sends it its share of the requests.
Only copies added here are ever stopped here; the job someone started by hand stays.

Settings live in the share folder (scale.json): for each shared name, whether it scales by itself, the fewest and most
copies, and the copies this module added. The gateway calls ``tick()`` while it runs, so automatic scaling needs it.
  bhaskera-gateway scale                          what each shared model has and is allowed
  bhaskera-gateway scale <name> --add | --remove  one copy more or less, now
  bhaskera-gateway scale <name> --auto on --min 1 --max 4
"""
from __future__ import annotations

import contextlib
import json
import subprocess
import time
from typing import Optional

from . import share

FILE = "scale.json"
TICK_S = 30                         # how often the gateway lets automatic scaling look
UP_WAITING = 4                      # requests waiting per ready copy that call for one more copy
UP_FIRST_WORD_S = 10.0              # or this slow a first word for the slowest 5 % in the last 15 minutes
UP_FOR_S = 60                       # ... seen for this long, not a single burst
DOWN_IDLE_S = 900                   # no request at all for this long: one copy fewer
COOLDOWN_S = 600                    # after a change, wait this long (a new copy takes minutes to load)
MOST_COPIES = 32
_last_tick = [0.0]


def _path():
    return share.root() / FILE


def load() -> dict:
    """{name: {"auto": bool, "min": int, "max": int, "added": [job ids], "changed": t, "busy_since": t, "idle_since": t}}."""
    try:
        data = json.loads(_path().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data: dict) -> None:
    share._write(_path(), json.dumps(data, indent=1, sort_keys=True))


def settings(data: dict, name: str) -> dict:
    """The settings of one shared name, with the defaults filled in."""
    s = data.setdefault(name, {})
    s.setdefault("auto", False)
    s.setdefault("min", 1)
    s.setdefault("max", 4)
    s.setdefault("added", [])
    return s


def _run(cmd: list[str], runner=None, **kw) -> subprocess.CompletedProcess:
    return (runner or subprocess.run)(cmd, capture_output=True, text=True, **kw)


def _queued(jobs: list[str], runner=None) -> set[str]:
    """The jobs among ``jobs`` that Slurm still has (waiting or running)."""
    if not jobs:
        return set()
    try:
        r = _run(["squeue", "-h", "-o", "%i", "-j", ",".join(jobs)], runner)
    except OSError:                                  # no Slurm commands here: keep counting them rather than forget them
        return set(jobs)
    if r.returncode and "invalid job id" not in (r.stderr or "").lower():
        return set(jobs)                             # Slurm did not answer: nothing is known to have ended
    return {x.strip() for x in (r.stdout or "").split() if x.strip()}


def servers(name: str, now: Optional[float] = None) -> list[dict]:
    """The chat servers of one shared name, as the gateway last saw them."""
    from . import monitor
    return [s for s in monitor._servers(time.time() if now is None else now) if s["share"] == name]


def _source_job(name: str, srv: list[dict], added: list[str]) -> str:
    """The job a new copy is made from: the one started by hand if it still runs, else any running copy."""
    jobs = [s["job"] for s in srv if str(s["job"]).isdigit()]
    first = [j for j in jobs if j not in added]
    if not (first or jobs):
        raise share.ShareError(f"{name} has no running chat-server job to copy: start one first (Inference, or ./submit.sh serve)")
    return sorted(first or jobs, key=int)[0]


def copy_command(show_line: str, source: str) -> tuple[list[str], str]:
    """(sbatch command, folder) that submits the job described by ``scontrol show job -o`` once more."""
    from . import autorestart
    cmd, workdir = autorestart.replacement_command(show_line, [], -1, source)
    cmd = [c for c in cmd if not c.startswith("--export=")]
    return cmd[:2] + [f"--export=ALL,BHASKERA_COPY_OF={source}"] + cmd[2:], workdir


def add(name: str, why: str = "by hand", runner=None, now: Optional[float] = None) -> str:
    """Submit one more copy of ``name``; returns the new job id."""
    now = time.time() if now is None else now
    data = load()
    s = settings(data, name)
    srv = servers(name, now)
    alive = _queued(s["added"], runner)
    s["added"] = [j for j in s["added"] if j in alive]
    copies = len({x["job"] for x in srv} | set(s["added"]))
    if copies >= s["max"]:
        raise share.ShareError(f"{name} already has {copies} copies, the most allowed ({s['max']}); raise it with --max")
    source = _source_job(name, srv, s["added"])
    shown = _run(["scontrol", "show", "job", "-o", source], runner)
    if shown.returncode or not shown.stdout.strip():
        raise share.ShareError(f"Slurm could not describe job {source}: {(shown.stderr or '').strip()[:200]}")
    try:
        cmd, workdir = copy_command(shown.stdout, source)
    except ValueError as e:
        raise share.ShareError(f"job {source} cannot be copied: {e}") from e
    sub = _run(cmd, runner, cwd=workdir)
    new = (sub.stdout or "").strip().split(";")[0]
    if sub.returncode or not new.isdigit():
        raise share.ShareError("sbatch refused the copy: " + ((sub.stderr or sub.stdout) or "").strip()[:300])
    s["added"].append(new)
    s["changed"] = now
    save(data)
    share.audit("scale_add", share=name, job=new, source=source, why=why)
    return new


def remove(name: str, why: str = "by hand", runner=None, now: Optional[float] = None) -> str:
    """Stop the newest copy that was added here; returns its job id."""
    now = time.time() if now is None else now
    data = load()
    s = settings(data, name)
    alive = _queued(s["added"], runner)
    s["added"] = [j for j in s["added"] if j in alive]
    if not s["added"]:
        save(data)
        raise share.ShareError(f"{name} has no copy added by scaling; a job started by hand is stopped from Jobs")
    copies = len({x["job"] for x in servers(name, now)} | set(s["added"]))
    if copies <= s["min"]:
        raise share.ShareError(f"{name} has {copies} copies, the fewest allowed ({s['min']}); lower it with --min")
    job = sorted(s["added"], key=int)[-1]
    r = _run(["scancel", job], runner)
    if r.returncode:
        raise share.ShareError(f"scancel {job} failed: {(r.stderr or '').strip()[:200]}")
    s["added"].remove(job)
    s["changed"] = now
    save(data)
    share.audit("scale_remove", share=name, job=job, why=why)
    return job


def configure(name: str, auto: Optional[bool] = None, low: Optional[int] = None, high: Optional[int] = None) -> dict:
    """Change whether ``name`` scales by itself and its fewest and most copies."""
    share.check_name(name)
    data = load()
    s = settings(data, name)
    if auto is not None:
        s["auto"] = bool(auto)
    if low is not None:
        s["min"] = int(low)
    if high is not None:
        s["max"] = int(high)
    if not 1 <= s["min"] <= s["max"] <= MOST_COPIES:
        raise share.ShareError(f"copies: need 1 <= fewest <= most <= {MOST_COPIES} (now {s['min']} and {s['max']})")
    save(data)
    share.audit("scale_settings", share=name, auto=s["auto"], min=s["min"], max=s["max"])
    return s


def _since(began: Optional[float], now: float) -> float:
    """When a state began: the time already kept, or now."""
    return now if began is None else began


def decide(s: dict, srv: list[dict], first_slow: Optional[float], now: float) -> tuple[str, str]:
    """("add" | "remove" | "", why) for one shared name. Pure: the state it keeps goes into ``s``."""
    ready = [x for x in srv if x.get("up")]
    waiting = sum(x.get("waiting") or 0 for x in srv)
    working = sum((x.get("running") or x.get("active") or 0) for x in srv) + waiting
    copies = len({x["job"] for x in srv} | set(s.get("added", [])))
    loading = copies - len(ready)
    busy = bool(ready) and (waiting / len(ready) >= UP_WAITING or (first_slow or 0) >= UP_FIRST_WORD_S)
    s["busy_since"] = _since(s.get("busy_since"), now) if busy else None
    s["idle_since"] = _since(s.get("idle_since"), now) if working == 0 else None
    if s.get("changed") is not None and now - s["changed"] < COOLDOWN_S:
        return "", "waiting after the last change"
    if busy and now - s["busy_since"] >= UP_FOR_S and copies < s["max"] and loading == 0:
        reason = f"{waiting} requests wait for {len(ready)} copies" if waiting else f"first word takes {first_slow:.0f} s"
        return "add", reason
    if s["idle_since"] is not None and now - s["idle_since"] >= DOWN_IDLE_S and copies > s["min"] and s.get("added"):
        return "remove", f"no request for {round((now - s['idle_since']) / 60)} minutes"
    return "", ""


def tick(now: Optional[float] = None, runner=None) -> list[str]:
    """One look at every name that scales by itself (called by the gateway). Returns what it did, for its log."""
    from . import monitor
    now = time.time() if now is None else now
    if now - _last_tick[0] < TICK_S:
        return []
    _last_tick[0] = now
    data, done = load(), []
    for name, s in data.items():
        if not s.get("auto"):
            continue
        srv = servers(name, now)
        alive = _queued(s.get("added", []), runner)
        s["added"] = [j for j in s.get("added", []) if j in alive]      # copies that ended are no longer counted
        first_slow = monitor.report("live", model=name, last=0, now=now)["total"].get("first_slow")
        action, why = decide(settings(data, name), srv, first_slow, now)
        save(data)
        if not action:
            continue
        with contextlib.suppress(share.ShareError):
            job = (add if action == "add" else remove)(name, why=f"automatic: {why}", runner=runner, now=now)
            done.append(f"{name}: {'added' if action == 'add' else 'stopped'} copy {job} ({why})")
    return done


def overview(now: Optional[float] = None) -> list[dict]:
    """Every shared name with a server or settings: copies now, settings, and the copies added here."""
    now = time.time() if now is None else now
    data = load()
    names = sorted({s["share"] for s in _all_servers(now)} | set(data))
    out = []
    for name in names:
        s = settings(data, name)
        srv = servers(name, now)
        out.append({"name": name, "copies": len({x["job"] for x in srv} | set(s["added"])), "ready": sum(1 for x in srv if x.get("up")),
                    "waiting": sum(x.get("waiting") or 0 for x in srv), "auto": s["auto"], "min": s["min"], "max": s["max"],
                    "added": list(s["added"])})
    return out


LIVE_FIELDS = ("requests", "failed", "users", "first_typical", "first_slow", "tpot_typical", "tpot_slow")


def overview_with_live(now: Optional[float] = None) -> list[dict]:
    """overview() plus each name's last 15 minutes: requests, people, first word and time per token."""
    from . import monitor
    now = time.time() if now is None else now
    live = {m["name"]: m for m in monitor.report("live", last=0, now=now)["models"]}
    empty = dict.fromkeys(LIVE_FIELDS)
    return [{**o, "live": {k: live.get(o["name"], empty).get(k) for k in LIVE_FIELDS}} for o in overview(now)]


def _all_servers(now: float) -> list[dict]:
    from . import monitor
    return monitor._servers(now)
