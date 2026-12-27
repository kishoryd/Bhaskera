"""
bhaskera.launcher.dashboard
===========================
``bhaskera-dashboard`` / ``bhaskera-start`` — start the MLflow UI on the
login node and tell you the exact ``ssh -L`` tunnel command to run on your
laptop.  No Prometheus, no Grafana, no Docker, no root.

Design
------
* The training process (GPU node) pushes metrics to a file-backed MLflow
  store under ``$HOME/mlflow-runs``.  Login nodes share ``$HOME`` with
  compute nodes on most HPC clusters, so the UI reads live data without
  any network plumbing.
* Config persists to ``~/.bhaskera/mlflow-ui.json`` so subsequent runs
  need zero arguments.
* Subcommands: ``start`` (default), ``stop``, ``status``, ``tunnel``, and ``ray`` (the commands for
  the Ray Dashboard of a running job).

Typical workflow
----------------
::

    # On the login node — once:
    bhaskera-dashboard

    # From your laptop:
    ssh -L 5000:localhost:5000 ldls-iiitd@<login-node>
    open http://localhost:5000

    # Or use the exact command the tool prints.
"""
from __future__ import annotations

from bhaskera import paths

import argparse
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from bhaskera import downloads
from bhaskera.launcher import join, launch, ports, ray_hub, share, timing

logger = logging.getLogger("bhaskera.dashboard")


_DEFAULT_PORT       = 5000
_CONFIG_DIR         = paths.state_dir()
_CONFIG_PATH        = _CONFIG_DIR / "mlflow-ui.json"
_PID_FILE           = _CONFIG_DIR / "mlflow-ui.pid"
_LOG_FILE           = _CONFIG_DIR / "mlflow-ui.log"
_DEFAULT_STORE      = paths.mlflow_store()


@dataclass
class DashboardConfig:
    """Everything bhaskera-dashboard needs to start the MLflow UI.

    Saved to ``~/.bhaskera/mlflow-ui.json`` after the first run so
    subsequent invocations need zero arguments.
    """
    store:      str  = _DEFAULT_STORE
    port:       int  = _DEFAULT_PORT
    host:       str  = "127.0.0.1"   # MLflow has no login: keep it on this machine; the SSH tunnel connects locally
    login_node: str  = ""      # e.g. login08.cluster.example.edu
    user:       str  = ""      # remote SSH user, if different from $USER
    login_port: int  = 0       # SSH port of the login address, 0 for the default (22)


    @classmethod
    def load(cls) -> "DashboardConfig":
        if _CONFIG_PATH.exists():
            try:
                return cls(**json.loads(_CONFIG_PATH.read_text()))
            except Exception as e:
                logger.debug(f"Could not read saved config: {e}")
        return cls()

    def save(self) -> None:
        _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        _CONFIG_PATH.write_text(json.dumps(asdict(self), indent=2))


def _read_pid() -> Optional[int]:
    try:
        return int(_PID_FILE.read_text().strip())
    except Exception:
        return None


def _write_pid(pid: int) -> None:
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _PID_FILE.write_text(str(pid))


def _clear_pid() -> None:
    _PID_FILE.unlink(missing_ok=True)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _check_can_start(cfg: DashboardConfig) -> Path:
    """Stop with a plain message if MLflow cannot be started; return the (created) store folder."""
    if cfg.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: MLflow has no login and will listen on {cfg.host}: anyone who can reach this machine can read "
              "and delete your runs. Use --host 127.0.0.1 and the SSH tunnel instead.")
    if not shutil.which("mlflow"):
        _die(
            "mlflow not found on PATH.\n"
            "Install it with:  pip install mlflow\n"
            "Then re-run:      bhaskera-dashboard"
        )
    store_path = Path(cfg.store)
    try:
        store_path.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _die(f"Cannot create MLflow store directory {cfg.store!r}: {e}")
    return store_path


def _launch_mlflow(cfg: DashboardConfig, store_path: Path) -> "subprocess.Popen":
    """Run `mlflow ui` in its own session so it keeps running after this command ends."""
    if cfg.port == _DEFAULT_PORT:
        # 5000 is the same for everyone, so the second user on a login node could not start. Use a port of your own, and keep it.
        cfg.port, note = ports.claim("mlflow", 40000)
        if note:
            print(f"note: {note}.")
    cmd = [
        "mlflow", "ui",
        "--backend-store-uri", f"file://{store_path.resolve()}",
        "--host", cfg.host,
        "--port", str(cfg.port),
    ]
    _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log_fd = open(_LOG_FILE, "a")
    # MLflow >= 3 refuses a file:// store unless this is set (the training jobs set it in
    # prod_train.sbatch; the UI must too, or every page request fails).
    env = {**os.environ, "MLFLOW_ALLOW_FILE_STORE": os.environ.get("MLFLOW_ALLOW_FILE_STORE", "true")}
    return subprocess.Popen(cmd, stdout=log_fd, stderr=log_fd, env=env, start_new_session=True)


def _print_started(cfg: DashboardConfig, pid: int, show_tunnel: bool) -> None:
    print("─" * 60)
    print("  MLflow UI started")
    print(f"  PID   : {pid}")
    print(f"  Store : {cfg.store}")
    print(f"  Port  : {cfg.port}  (on {socket.gethostname()})")
    print(f"  Log   : {_LOG_FILE}")
    print()
    if show_tunnel:
        _print_tunnel(cfg)
    print("─" * 60)
    print()
    if show_tunnel:
        print("Stop with:  bhaskera-dashboard stop")
        print()


def cmd_start(cfg: DashboardConfig, show_tunnel: bool = True) -> None:
    """Start the MLflow UI as a detached background process. ``show_tunnel`` False when the dashboard links MLflow itself."""
    pid = _read_pid()
    if pid and _pid_alive(pid):
        print(f"MLflow UI is already running (PID {pid}). Use 'bhaskera-dashboard status'.")
        if show_tunnel:
            _print_tunnel(cfg)
        return
    store_path = _check_can_start(cfg)
    proc = _launch_mlflow(cfg, store_path)
    _write_pid(proc.pid)
    ports.remember("mlflow", cfg.port, proc.pid)
    time.sleep(1.5)
    if not _pid_alive(proc.pid):
        _die(
            f"MLflow UI exited immediately. Check the log:\n  {_LOG_FILE}\n"
            "Common cause: port already in use. Try --port <other_port>."
        )
    _print_started(cfg, proc.pid, show_tunnel)


def cmd_stop() -> None:
    """Kill the background MLflow UI process."""
    pid = _read_pid()
    if not pid:
        print("No MLflow UI PID recorded — nothing to stop.")
        return
    if not _pid_alive(pid):
        print(f"PID {pid} is no longer running. Clearing stale record.")
        _clear_pid()
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(10):
        time.sleep(0.3)
        if not _pid_alive(pid):
            break
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _clear_pid()
    print(f"MLflow UI (PID {pid}) stopped.")


def cmd_status(cfg: DashboardConfig) -> None:
    """Print whether the MLflow UI is running and the store details."""
    pid = _read_pid()
    if pid and _pid_alive(pid):
        print(f"  Status : RUNNING  (PID {pid})")
    elif pid:
        print(f"  Status : STOPPED  (stale PID {pid})")
    else:
        print("  Status : NOT STARTED")
    print(f"  Store  : {cfg.store}")
    print(f"  Port   : {cfg.port}")
    print(f"  Log    : {_LOG_FILE}")
    _print_tunnel(cfg)


def cmd_tunnel(cfg: DashboardConfig) -> None:
    """Print the ssh -L tunnel command (and optionally open it)."""
    _print_tunnel(cfg, verbose=True)


def login_hint(cfg: DashboardConfig) -> str:
    """A warning when the address to log in with is only a guess (the name of the node we are on), which is what you get in a
    shell that never loaded the module, for example inside screen or tmux. An empty string when the address is known."""
    if cfg.login_node or os.environ.get("BHASKERA_LOGIN_HOST"):
        return ""
    return ("Note: this shell does not know the address you use to log in to the cluster, so the command above uses the name of this\n"
            f"login node ({socket.gethostname()}), which a laptop usually cannot reach. Load the module in this shell first\n"
            "(module load bhaskera), or give the address once, for example:  bhaskera-dashboard --login-node login.cluster.example.org\n"
            "It is remembered, so the command is the same in every shell afterwards.")


def ssh_target(cfg: DashboardConfig) -> str:
    """`user@host` to log in to from a laptop: the saved config first, then $BHASKERA_LOGIN_HOST (set by the
    module) and $USER, and the name of the node we are on as a last resort."""
    user = cfg.user or os.environ.get("USER", "")
    host = cfg.login_node or os.environ.get("BHASKERA_LOGIN_HOST", "") or socket.gethostname()
    return f"{user}@{host}" if user else host


def ssh_options(cfg: DashboardConfig) -> str:
    """`-p <port> ` when logging in to the cluster needs a non-default SSH port, otherwise an empty string."""
    port = cfg.login_port
    if not port:
        try:
            port = int(os.environ.get("BHASKERA_LOGIN_PORT", "0") or 0)
        except ValueError:
            port = 0
    return f"-p {port} " if port else ""


def _this_node() -> str:
    return socket.gethostname().split(".")[0]


def tunnel_command(cfg: DashboardConfig, local_port: int, remote_port: int, node: str = "", remote: str = "",
                   also: tuple[tuple[int, int], ...] = ()) -> str:
    """The ssh command to run on a laptop so that ``localhost:<local_port>`` reaches ``<remote_port>`` on ``node``.

    The cluster's address may hand out a different login node each time, so a service that lives on one login node is reached in
    two hops: log in, then ssh on to that node. (``ssh -J`` is not used: the login nodes refuse to forward to other machines.)
    With no ``node``, or when the address already is that node, one hop is enough. ``remote`` is a command to run on the node.
    ``also`` lists more (laptop port, node port) pairs for the same connection."""
    forwards = ((local_port, remote_port), *also)
    target = ssh_target(cfg)
    opts = ssh_options(cfg)
    if not node or node == target.rpartition("@")[2].split(".")[0]:
        cmd = f"ssh {opts}{'-t ' if remote else ''}{' '.join(f'-L {a}:localhost:{b}' for a, b in forwards)} {target}"
        return cmd + (f" \"{remote}\"" if remote else "")
    # The middle hop is a socket file in your home folder that only you can open (a port there could be opened by every user of that node).
    def hop(port: int) -> str:
        return f"{os.path.expanduser('~')}/.bhaskera/sockets/hop-{port}.sock"
    first = " ".join(f"-L {a}:{hop(b)}" for a, b in forwards)
    second = " ".join(f"-L {hop(b)}:localhost:{b}" for _, b in forwards)
    inner = (f"mkdir -p -m 700 ~/.bhaskera/sockets && ssh -t -t -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes {second} {node}"
             + (f" \\\"{remote}\\\"" if remote else ""))
    return f"ssh {opts}-t -t {first} {target} \"{inner}\""


def _print_tunnel(cfg: DashboardConfig, *, verbose: bool = False) -> None:
    local_url  = f"http://localhost:{cfg.port}"
    # the page runs on this login node, so the tunnel must end on this node (the address alone may land on another one)
    tunnel_cmd = tunnel_command(cfg, cfg.port, cfg.port, node=_this_node())

    if verbose:
        print()
    print("  From your laptop (leave it open):")
    print(f"    {tunnel_cmd}")
    print(f"    then open {local_url}")
    if verbose:
        print()


# Ray Dashboard of a job: find the job, wait for its nodes, and forward its first node's dashboard to a fixed
# login-node port (from the user id), so the laptop command never changes.

_LAPTOP_PORT = 8265                 # the one address on the laptop: http://localhost:8265
_JOB_COMMENT = "bhaskera"           # submit.sh puts this in the Slurm job comment


def _slurm(cmd: list[str]) -> str:
    """Output of a Slurm command, or an empty string when it is unavailable or fails."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def hub_port() -> int:
    """Login-node port of the hub: the same every time for one user, different between users that share a login node
    (see ports.py for what happens when the port is taken)."""
    return ports.current("hub", 20000)


def mlflow_port(cfg: DashboardConfig) -> int:
    """Login-node port of the MLflow UI: the saved or chosen port, else one of your own (like the Ray ports),
    so that users who share a login node do not collide."""
    if cfg.port and cfg.port != _DEFAULT_PORT:
        return cfg.port
    return ports.current("mlflow", 40000)


def _active_job_ids() -> Optional[set[str]]:
    """Ids of this user's Slurm jobs that are not finished, or None when Slurm cannot be asked."""
    try:
        r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return set(r.stdout.split()) if r.returncode == 0 else None


def _unfinished_runs(store: Path) -> list[tuple[str, str]]:
    """(run id, Slurm job id) of every run in the file store that is still marked RUNNING. Reads only the
    small status files, so it stays fast with hundreds of runs."""
    found = []
    for meta in store.glob("*/*/meta.yaml"):
        try:
            if "\nstatus: 1\n" not in meta.read_text():
                continue
            job = (meta.parent / "tags" / "slurm_job").read_text().strip()
        except OSError:
            continue
        if job:
            found.append((meta.parent.name, job))
    return found


def close_orphan_runs(cfg: DashboardConfig) -> int:
    """Mark runs that still say RUNNING although their Slurm job has ended (killed, time limit, node failure)
    as KILLED. Their curves were saved while the job ran; this only fixes the label. Returns the count."""
    store = Path(cfg.store)
    if not store.is_dir():
        return 0
    unfinished = _unfinished_runs(store)
    if not unfinished:
        return 0
    active = _active_job_ids()
    if active is None:
        return 0
    dead = [run for run, job in unfinished if job not in active]
    if not dead:
        return 0
    try:                     # in a short-lived process: the page itself never loads MLflow (mlflow_child.py)
        from . import mlflow_child
        return len(mlflow_child.call(str(store.resolve()), "terminate_runs", runs=dead).get("done", []))
    except Exception as e:  # never block the dashboard over a label
        logging.getLogger(__name__).debug("close_orphan_runs: %s", e)
        return 0


def mlflow_page_state(port: int, fetch=None) -> Optional[bool]:
    """What answers on a port: None when nothing does, True for a working MLflow page, False for anything else (for example an
    old MLflow whose web files were removed, which answers with 'Unable to display MLflow UI')."""
    import urllib.error
    import urllib.request
    try:
        if fetch is not None:
            status, body = fetch(port)
        else:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=4) as r:
                status, body = r.status, r.read(4000)
    except urllib.error.HTTPError as e:
        return False if e.code >= 500 else True
    except (urllib.error.URLError, OSError, TimeoutError):
        return None
    return status == 200 and b"Unable to display MLflow UI" not in body


def ensure_mlflow(cfg: DashboardConfig) -> None:
    """Start the MLflow UI on this login node unless it already runs. A failure only costs the MLflow page."""
    if cfg.port and cfg.port != _DEFAULT_PORT:
        pass                         # a port the user asked for
    else:
        cfg.port, note = ports.claim("mlflow", 40000)
        if note:
            print(f"note: {note}.")
    cfg.host = "127.0.0.1"          # never keep a saved non-loopback host
    closed = close_orphan_runs(cfg)
    if closed:
        print(f"{closed} MLflow run(s) of finished jobs were still marked running; marked as killed.")
    pid = _read_pid()
    broken = mlflow_page_state(cfg.port) is False
    if pid and _pid_alive(pid) and not broken:
        print(f"MLflow is running on {socket.gethostname()}, port {cfg.port}.")
        return
    if broken:
        # something answers on the port but is not a working MLflow (an old one started from a source checkout, whose web files are
        # missing, or one whose files were removed): leave it alone, forget it, and start a fresh one on a free port
        old = cfg.port
        cfg.port = ray_hub.free_port()
        if pid and _pid_alive(pid):
            _clear_pid()
        print(f"The MLflow page on port {old} of {socket.gethostname()} does not work (it is probably an old MLflow whose web files are "
              f"missing); starting a new one on port {cfg.port}.")
    try:
        cmd_start(cfg, show_tunnel=False)
    except SystemExit:
        print("MLflow could not be started here; run 'bhaskera-dashboard start --port <free port>' to see why.")


def my_jobs() -> list[dict]:
    """The current user's running and pending jobs."""
    fmt = "%i|%j|%T|%N|%r|%k"
    rows = []
    for line in _slurm(["squeue", "-h", "-u", os.environ.get("USER", ""), "-t", "R,PD", "-o", fmt]).splitlines():
        parts = line.rstrip("\n").split("|")
        if len(parts) >= 6:
            rows.append({"id": parts[0], "name": parts[1], "state": parts[2], "nodes": parts[3],
                         "reason": parts[4], "comment": parts[5].strip()})
    return rows


_SERVE_COMMENT = "bhaskera-serve"     # submit.sh eval/serve put these in the Slurm job comment
_KINDS = {_JOB_COMMENT: "train", _SERVE_COMMENT: "serve"}


def hub_jobs(jobs: list[dict], job_id: Optional[str] = None) -> list[dict]:
    """The jobs to link: every running ExaAI training job and chat server (those started with submit.sh carry a Slurm
    comment), or just the one asked for with --job, which may be any running job. Each gets a ``kind``."""
    running = [j for j in jobs if j["state"] == "RUNNING" and j["nodes"]]
    if job_id:
        return [{**j, "kind": _KINDS.get(j["comment"], "train")} for j in running if j["id"] == job_id]
    return [{**j, "kind": _KINDS[j["comment"]]} for j in running if j["comment"] in _KINDS]


def head_node(node_list: str) -> str:
    """First node of a job: the one that runs the Ray head and its dashboard."""
    hosts = _slurm(["scontrol", "show", "hostnames", node_list]).split()
    if hosts:
        return hosts[0]
    if "[" in node_list:                      # scontrol unavailable: read 'cbgpu[0241-0245]' ourselves
        prefix, inside = node_list.split("[", 1)
        first = inside.split(",")[0].split("-")[0].rstrip("]")
        return prefix + first
    return node_list.split(",")[0]


def internet_node(env: Optional[dict] = None) -> str:
    """A login node that has internet, to run the page on: one of ``download_hosts`` in the cluster profile. Which one depends on your user
    id, so people spread over the nodes but each person always gets the same one. An empty string when the profile names none."""
    hosts = downloads.download_hosts(env)
    return hosts[os.getuid() % len(hosts)] if hosts else ""


# A folder name that can go inside the quoted remote commands as it is (anything else is left out; the remembered folder still applies).
_SAFE_PATH = re.compile(r"/[A-Za-z0-9_./+-]*")


def hop_to_internet_node(args: list[str]) -> None:
    """If this login node has no internet, continue on one that has (same command, same terminal). The page needs internet to download
    models and datasets, and the address you log in with may hand out any login node. ``--stay`` turns this off."""
    import shlex
    # --hub-port means the laptop's command started this page and its tunnel ends on this node: moving would break it.
    if os.environ.get("BHASKERA_HOPPED") == "1" or "--stay" in args or "--hub-port" in args or downloads.internet_ok():
        return
    host, module = internet_node(), os.environ.get("BHASKERA_MODULE", "")
    if not host or host == _this_node():
        print(f"Note: {_this_node()} has no internet, so downloads from this page will not work from here.")
        return
    if not module:
        print(f"Note: {_this_node()} has no internet. Start the page on {host} instead (ssh {host}), or load the module first so it can move there for you.")
        return
    try:
        reachable = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", host, "true"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        reachable = False
    if not reachable:
        print(f"Note: {_this_node()} has no internet and {host} could not be reached from here, so downloads will not work. Continuing here.")
        return
    print(f"{_this_node()} has no internet. Moving to {host}, which has ('--stay' keeps you here).", flush=True)
    run = paths.run_folder()
    if run and "--workdir" not in args and _SAFE_PATH.fullmatch(str(run)):
        args = [*args, "--workdir", str(run)]               # the new shell starts in the home folder; keep working in this run folder
    remote = f"bash -lc 'module --ignore_cache load {module} && BHASKERA_HOPPED=1 bhaskera-dashboard {shlex.join(args)}'"
    os.execvp("ssh", ["ssh", "-t", "-t", host, remote])


def _remote_command(port: Optional[int] = None, api: Optional[int] = None) -> str:
    """What the laptop runs on the login node: load the module, or call this tool by its full path when the
    copy in use was installed by the user and there is no module. ``port`` is the page's port that the tunnel in the same command
    forwards to: the page is started on exactly that port, so a command typed earlier can never point at a port nobody listens on."""
    module = os.environ.get("BHASKERA_MODULE", "")
    extra = (f" --hub-port {port}" if port else "") + (f" --api-port {api}" if api else "")
    run = paths.run_folder()
    if run and _SAFE_PATH.fullmatch(str(run)):
        extra += f" --workdir {run}"           # the laptop's shell starts in the home folder: open the page on this run folder

    if module:
        return f"bash -lc 'module load {module} && bhaskera-dashboard ray{extra}'"
    tool = shutil.which("bhaskera-dashboard") or "bhaskera-dashboard"
    return f"bash -lc '{tool} ray{extra}'"


def api_port() -> int:
    """Login-node port of your own where a session passes programs on to the gateway, whichever login node that runs on (see join.py)."""
    return ports.current("api", 10000)


def api_forwards(local_port: int) -> tuple[tuple[int, int], ...]:
    """The gateway for API keys, so that programs on the laptop reach it through the dashboard's tunnel."""
    if local_port == share.GATEWAY_PORT:                       # the page was given that port on the laptop
        return ()
    return ((share.GATEWAY_PORT, api_port()),)


def laptop_command(cfg: DashboardConfig, local_port: int = _LAPTOP_PORT, node: str = "") -> str:
    """The one command to run on a laptop: it logs in and runs this tool, which does the rest. With ``node`` (for example ``login01``),
    the page is started on that login node, whichever one the address would have handed out (see ``tunnel_command``)."""
    also = api_forwards(local_port)
    return tunnel_command(cfg, local_port, hub_port(), node=node, remote=_remote_command(hub_port(), also[0][1] if also else None), also=also)


def ssh_config_block(cfg: DashboardConfig, local_port: int = _LAPTOP_PORT) -> str:
    """A `~/.ssh/config` entry for the laptop, so that `ssh bhaskera-ray` replaces the long command."""
    target = ssh_target(cfg)
    user, _, host = target.rpartition("@")
    lines = ["Host bhaskera-ray", f"    HostName {host}"]
    if user:
        lines.append(f"    User {user}")
    opts = ssh_options(cfg).split()
    if opts:
        lines.append(f"    Port {opts[1]}")
    also = api_forwards(local_port)
    lines += [*(f"    LocalForward {a} localhost:{b}" for a, b in ((local_port, hub_port()), *also)),
              f"    RemoteCommand {_remote_command(hub_port(), also[0][1] if also else None)}",
              "    RequestTTY yes", "    ServerAliveInterval 30"]
    return "\n".join(lines)


def cmd_ssh_config(cfg: DashboardConfig, local_port: int = _LAPTOP_PORT) -> None:
    print("Add this to ~/.ssh/config on your laptop (once):")
    print()
    print(ssh_config_block(cfg, local_port))
    print()
    print("From then on, this is all you type:")
    print()
    print("    ssh bhaskera-ray")
    print(f"    then open http://localhost:{local_port} in a browser; everything is linked from that page.")


def forward_command(head: str, ray_port: int, grafana_port: int) -> list[str]:
    """The ssh command, run on the login node, that links the login-node ports to the first node of the job."""
    return ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes", "-o", "StreamLocalBindUnlink=yes",
            "-L", f"{ray_port}:localhost:{ray_hub.RAY_PORT}",
            "-L", f"{grafana_port}:localhost:{ray_hub.GRAFANA_PORT}", head]


def forward_command_serve(head: str, local_port: int, remote_port: int) -> list[str]:
    """The ssh command, run on the login node, that links a login-node port to a chat server on the job's first node."""
    return ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes", "-o", "StreamLocalBindUnlink=yes",
            "-L", f"{local_port}:localhost:{remote_port}", head]


def _print_laptop_command(cfg: DashboardConfig, local_port: int, node: str, stale: bool, wanted_port: Optional[int]) -> None:
    print()
    print("From your laptop, this one command logs in and keeps everything open")
    print("(the command is always the same; it finds your jobs and their nodes by itself):")
    print()
    print(f"    {laptop_command(cfg, local_port, node)}")
    print()
    hint = login_hint(cfg)
    if hint:
        print(hint)
        print()
    if stale:
        _die(f"the port {wanted_port} of this login node, which the command you ran forwards to, is used by another program, "
             "or by a dashboard of another run folder that is in use. Press Ctrl-C there and run the command printed above instead; "
             "it fits the port that is free now.")
    print(f"Then open http://localhost:{local_port} in a browser: your running jobs, with their Ray Dashboards,")
    print("charts and MLflow, are linked from that page.")
    for port, _ in api_forwards(local_port):
        print(f"Programs on your laptop can use shared models at http://localhost:{port}/v1 while the gateway is running.")
    print("Everybody who uses this account can run the same command at the same time: they all get the same dashboard.")
    print()


def cmd_ray(cfg: DashboardConfig, job: Optional[str], info: bool = False, local_port: int = _LAPTOP_PORT, node: str = "",
            wanted_port: Optional[int] = None, shared: bool = False) -> None:
    """``shared``: started in the background by a session (see join.py), for everybody who uses the account."""
    # No node is pinned unless --node names one, so the page and the tunnel land on the same login node.
    stale = False
    if wanted_port and not info:
        # The tunnel in the command that was typed forwards to this port, so the page has to listen exactly there. An old page of yours
        # that still holds it is stopped; if something else holds it, say so with the command that fits now instead of failing silently.
        if ports.is_free(wanted_port) or ports.free_own_dashboard(wanted_port):
            ports.pin("hub", wanted_port)
        else:
            stale = True
    if not info:
        _, note = ports.claim("hub", 20000)       # a free port of your own, before the command below is printed
        if note:
            print(f"note: {note}.")
    if wanted_port and not info and not stale:
        # Started by the laptop command: that command is already running, so printing it again would only clutter the terminal.
        print(f"ExaAI dashboard on {_this_node()}: open http://localhost:{local_port} in a browser. Ctrl-C stops it.", flush=True)
    else:
        _print_laptop_command(cfg, local_port, node, stale, wanted_port)
    if info:
        return

    # MLflow starts only when somebody opens its pages, and stops again after a while without use (MlflowOnDemand): most visits
    # never open it, and it holds about 200 MB on the login node while it runs. The page itself listens at once.
    hub = _make_hub(cfg, job, local_port, None)
    hub.mlflow_demand = MlflowOnDemand(cfg, hub)
    timing.startup("page set up")
    try:
        server = ray_hub.serve(hub, hub_port())
        ports.remember("hub", hub_port())
        timing.startup(f"listening on {hub_port()}")
    except OSError as e:
        _die(f"cannot listen on the login-node port {hub_port()} ({e}); is another "
             "'bhaskera-dashboard ray' of yours running? Stop it first (Ctrl-C).")
    join.announce(hub_port())
    if shared:
        signal.signal(signal.SIGTERM, lambda *_: hub.stopping.set())
    else:
        print(f"Open http://localhost:{local_port} in your browser. Keep this window open; it closes with Ctrl-C.")
        print("Jobs that start later are added by themselves, and MLflow stays available after they end.\n", flush=True)
    try:
        _watch(hub, server, idle_stop=join.IDLE_STOP if shared else None)
    finally:
        join.forget()
        hub.mlflow_demand.stop()


def cmd_join(cfg: DashboardConfig, job: Optional[str], local_port: int, wanted_port: int, wanted_api_port: Optional[int]) -> None:
    """What the laptop's command runs: open the dashboard of this account, starting it first when it is not running."""
    command = [sys.executable, "-m", "bhaskera.launcher.dashboard", "ray", "--here", "--stay", "--shared", "--no-save",
               "--hub-port", str(wanted_port), "--ray-port", str(local_port), "--store", str(cfg.store), *(["--job", job] if job else [])]
    if ports.is_free(wanted_port) or ports.own_dashboard(wanted_port):
        ports.pin_if_new("hub", wanted_port)
    try:
        join.session(command, wanted_port, wanted_api_port, local_port, may_listen=ports.own_dashboard)
    except join.JoinError as e:
        ports.claim("hub", 20000)
        _print_laptop_command(cfg, local_port, "", False, None)
        _die(f"{e}\nIf the port was the problem, run the command printed above instead.")


def cmd_ray_stop() -> None:
    """Stop the dashboard that everybody on this account shares."""
    found = join.find()
    if found is None:
        print("No dashboard of this run folder is running.")
        return
    try:
        print(f"Stopped the dashboard on {found.node}. Jobs keep running." if found.stop() else f"The dashboard on {found.node} did not answer.")
    finally:
        found.close()


def _warm_mlflow(sock: str) -> None:
    """Ask the new MLflow for its experiment list once, in the background. Its file store reads the whole runs folder on the
    first query (over a second on shared storage); doing it now means the MLflow tab opens at once later."""
    import socket, threading
    if not isinstance(sock, str):
        return

    def go() -> None:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
                c.settimeout(60)
                c.connect(sock)
                c.sendall(b"GET /ajax-api/2.0/mlflow/experiments/search?max_results=100 HTTP/1.0\r\nHost: localhost\r\n\r\n")
                while c.recv(65536):
                    pass
        except Exception:
            pass
    threading.Thread(target=go, name="mlflow-warm", daemon=True).start()


class MlflowOnDemand:
    """The page's own MLflow, started when somebody first opens its pages and stopped after BHASKERA_MLFLOW_IDLE_MIN minutes
    (default 20) without a visit; the next visit starts it again. The hub calls touch() on every MLflow request and, while MLflow
    is starting, answers with a page that reloads by itself."""

    def __init__(self, cfg: DashboardConfig, hub, idle_s: Optional[float] = None, start: Optional[Callable] = None,
                 clock: Callable[[], float] = time.monotonic, check_every: float = 60.0):
        self.cfg, self.hub, self.clock, self.check_every = cfg, hub, clock, check_every
        self.idle_s = idle_s if idle_s is not None else float(os.environ.get("BHASKERA_MLFLOW_IDLE_MIN", "20")) * 60
        self._start = start or start_private_mlflow
        self.proc = None
        self.used = clock()
        self.starting = False
        self._lock = threading.Lock()
        self._watching = False

    def touch(self) -> None:
        """A visit to MLflow's pages: start MLflow if it is not running or starting."""
        self.used = self.clock()
        with self._lock:
            if self.proc is not None and self.proc.poll() is not None:     # it ended by itself: start it again
                self.proc, self.hub.mlflow_port = None, None
            if self.proc is not None or self.starting:
                return
            self.starting = True
            watch, self._watching = not self._watching, True
        threading.Thread(target=self._run_start, name="mlflow-start", daemon=True).start()
        if watch:
            threading.Thread(target=self._watch_idle, name="mlflow-idle", daemon=True).start()

    def _run_start(self) -> None:
        try:
            started = self._start(self.cfg)
            if started is None:
                raise RuntimeError("it did not answer")
            proc, sock = started
        except Exception as e:      # the page keeps working without MLflow; the next visit tries again
            print(f"MLflow could not be started ({e}); the page works without it.", flush=True)
            with self._lock:
                self.starting = False
            return
        with self._lock:
            self.proc, self.hub.mlflow_port, self.starting = proc, sock, False
            self.used = self.clock()
        _warm_mlflow(sock)
        print("MLflow is ready; it stops by itself when nobody has opened it for a while.", flush=True)

    def check_idle(self) -> bool:
        """Stop MLflow when it has not been used for idle_s, or forget it when it has ended. True when it was stopped or gone."""
        with self._lock:
            proc = self.proc
            if proc is None or self.starting:
                return False
            ended = proc.poll() is not None
            if not ended and self.clock() - self.used < self.idle_s:
                return False
            self.proc = None
            self.hub.mlflow_port = None
        if not ended:
            proc.terminate()                 # the watcher (childwatch.py) stops MLflow and its worker with it
            print(f"MLflow stopped after {int(self.idle_s // 60)} minutes without use; it starts again when you open it.", flush=True)
        return True

    def stop(self) -> None:
        with self._lock:
            proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def _watch_idle(self) -> None:
        while True:
            time.sleep(self.check_every)
            try:
                self.check_idle()
            except Exception:
                pass


def mlflow_ui_command(exe: str, store: Path, net: list, cached: bool = True) -> tuple[list, dict]:
    """The `mlflow ui` command and its environment; with MLflow in this environment it runs as one process (mlflow_exec.py). With cached=True MLflow serves the app in mlflow_cache.py, which keeps runs
    it has read, so run lists stay fast on a store with hundreds of runs (BHASKERA_MLFLOW_CACHE=0 turns it off)."""
    from . import mlflow_cache
    env = {**os.environ, "MLFLOW_ALLOW_FILE_STORE": os.environ.get("MLFLOW_ALLOW_FILE_STORE", "true")}
    if os.path.dirname(os.path.abspath(exe)) == os.path.dirname(os.path.abspath(sys.executable)):
        start = [sys.executable, "-m", "bhaskera.launcher.mlflow_exec"]     # MLflow of this environment: one process (mlflow_exec.py)
    else:
        start = [exe, "ui"]
    cmd = [*start, "--backend-store-uri", f"file://{store.resolve()}", *net]
    if cached and mlflow_cache.enabled():
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(mlflow_cache.APP_DIR), env.get("PYTHONPATH", "")) if p)
        env.update(BHASKERA_MLFLOW_CACHE_APP="1", BHASKERA_MLFLOW_STORE=str(store.resolve()),
                   BHASKERA_MLFLOW_CACHE_FILE=str(mlflow_cache.cache_file(store)))
        cmd += ["--app-name", mlflow_cache.APP_NAME]       # one process, so one cache; requests still run in threads
    cmd += ["--workers", "1"]                              # one user's page: one process is plenty (MLflow's default is 4)
    return cmd, env


def sweep_orphan_mlflow(node: Optional[str] = None, proc_dir: str = "/proc") -> int:
    """Stop the MLflow servers that earlier pages of this user on this node left running: each one's socket is named after the
    page's process id (<node>-mlflow-<pid>.sock), so a server whose page is gone is known for sure. Returns how many were stopped."""
    from . import childwatch
    node = node or _this_node()
    mark = f"/sockets/{node}-mlflow-"
    me, groups = os.getuid(), set()
    try:
        pids = [int(d) for d in os.listdir(proc_dir) if d.isdigit()]
    except OSError:
        return 0
    for pid in pids:
        try:
            if os.stat(f"{proc_dir}/{pid}").st_uid != me:
                continue
            args = open(f"{proc_dir}/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        i = args.find(mark)
        if i < 0:
            continue
        num = "".join(ch for ch in args[i + len(mark):].split(".sock")[0] if ch.isdigit())
        if not num or childwatch.alive(int(num)):
            continue
        try:
            g = os.getpgid(pid)
        except OSError:
            continue
        if g != os.getpgrp() and g > 1:
            groups.add(g)
    if groups:      # in the background: the new MLflow uses its own socket, so it need not wait for the old one to finish
        threading.Thread(target=lambda: [childwatch.stop_group(g, grace=5.0) for g in groups], name="mlflow-sweep",
                         daemon=True).start()
    return len(groups)


def start_private_mlflow(cfg: DashboardConfig, wait_s: float = 240, cached: bool = True) -> Optional[tuple]:
    """MLflow's pages on a Unix socket in ~/.bhaskera/sockets (folder 0700). Returns (process, socket path), or None."""
    exe = shutil.which("mlflow")
    if not exe:
        return None
    store = Path(cfg.store)
    store.mkdir(parents=True, exist_ok=True)
    try:
        close_orphan_runs(cfg)
    except Exception:
        pass
    try:
        n = sweep_orphan_mlflow()
        if n:
            print(f"Stopped {n} MLflow server{'s' if n > 1 else ''} left running by earlier pages on this node.", flush=True)
    except Exception:
        pass
    sock = os.path.join(ray_hub.private_socket_dir(), f"{_this_node()}-mlflow-{os.getpid()}.sock")
    try:
        os.unlink(sock)
    except OSError:
        pass
    _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log = open(_LOG_FILE.parent / "mlflow-page.log", "a")
    cmd, env = mlflow_ui_command(exe, store, ["--uvicorn-opts", f"--uds {sock}"], cached)
    # Through the watcher: MLflow and its workers stop when this page does, however it ends (closed, killed, SSH dropped).
    cmd = [sys.executable, "-m", "bhaskera.launcher.childwatch", str(os.getpid()), "--", *cmd]
    proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, start_new_session=True)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return start_private_mlflow(cfg, max(30.0, deadline - time.time()), cached=False) if cached else None
        try:
            c = ray_hub.connection(sock, timeout=5)
            c.request("GET", "/", headers={"Host": "localhost:5000"})
            r = c.getresponse()
            body = r.read(4000)
            if r.status == 200 and b"Unable to display MLflow UI" not in body:
                return proc, sock
        except (OSError, Exception):
            pass
        time.sleep(0.25)      # a quarter of a second: the page opens as soon as MLflow answers
    proc.terminate()
    return None


def _make_hub(cfg: DashboardConfig, job: Optional[str], local_port: int, mlflow: Optional[int]) -> "ray_hub.Hub":
    """The hub with its page and Start buttons wired to this user's runs."""
    try:                                                     # data, models and names kept by an older version in ~/.bhaskera
        from .. import paths as _paths
        _paths.merge_old_state()
    except Exception:
        pass
    hub = ray_hub.Hub(lambda: hub_jobs(my_jobs(), job), head_node, forward_command, laptop_port=local_port, serve_forward_cmd=forward_command_serve,
                      mlflow_port=mlflow, sock_dir=ray_hub.private_socket_dir())
    from . import hub_state
    try:
        from importlib.metadata import version as _version
        _bhaskera_version = os.environ.get("BHASKERA_VERSION") or _version("bhaskera")   # a version that shares another one's environment names itself
    except Exception:
        _bhaskera_version = ""
    builder = hub_state.StateBuilder(
        hub, cfg.store, os.environ.get("USER", ""), version=_bhaskera_version,
        docs_url=os.environ.get("BHASKERA_DOCS_URL", "https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/"))
    hub.state_provider, hub.log_provider = builder.build, builder.log
    hub.log_file_provider = builder.log_path
    builder.prefetch()                         # the ended-job history (slow on a shared account) is read now, not on the first visit
    hub.stamp = join.stamp()
    kit = launch.find_kit()
    if kit:
        os.environ["BHASKERA_WORKDIR"] = str(kit)   # every part of the page (disk check, ended jobs, the Start buttons) uses the same folder
        paths.remember(kit)                    # the next page, started from anywhere, opens on this folder too
    hub.launcher = launch.Launcher(kit, runs=lambda: hub_state.recent_runs(cfg.store), store=cfg.store, jobs=my_jobs)
    hub.launcher.after_change = lambda: (builder.forget("runs"), hub.launcher.forget_options())
    # Build the form options now, in the background (recipes, shared models and data, the registry list), so the first dialog opened
    # does not wait for them.
    threading.Thread(target=_quietly, args=(hub.launcher.options_fast,), daemon=True).start()
    return hub


def _quietly(fn) -> None:
    try:
        fn()
    except Exception as e:  # a failure only leaves the list to be loaded when a dialog asks for it
        logging.getLogger(__name__).debug("background load: %s", e)


def _start_portal_mlflow(cfg: DashboardConfig, prefix: str, cached: bool = True) -> Optional[tuple]:
    """MLflow's own pages for this session, served under <portal prefix>/mlflow so that they work inside the portal tab.
    Returns (process, port), or None when MLflow cannot start (the page then simply has no MLflow link)."""
    exe = shutil.which("mlflow")
    if not exe:
        print("MLflow is not installed here; the MLflow pages are not available in this session.", flush=True)
        return None
    store = Path(cfg.store)
    try:
        store.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"MLflow store {cfg.store} is not usable ({e}); the MLflow pages are not available.", flush=True)
        return None
    try:
        close_orphan_runs(cfg)
    except Exception:
        pass
    port = ray_hub.free_port()
    _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log = open(_LOG_FILE.parent / "mlflow-portal.log", "a")
    cmd, env = mlflow_ui_command(exe, store, ["--host", "127.0.0.1", "--port", str(port), "--static-prefix", f"{prefix}/mlflow"], cached)
    proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
    for _ in range(60):
        if proc.poll() is not None:
            if cached:
                return _start_portal_mlflow(cfg, prefix, cached=False)
            print(f"MLflow exited at once (see {log.name}); the MLflow pages are not available.", flush=True)
            return None
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return proc, port
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    return None


def cmd_portal(cfg: DashboardConfig, bind: str, port: int) -> None:
    """The dashboard for use behind a web portal (Open OnDemand): reached over the network, protected by a session token that only
    the portal's own link carries (BHASKERA_HUB_TOKEN). MLflow's pages are served inside the same tab; the Ray Dashboard, which cannot
    live under a path prefix, is not offered (the page shows the same job numbers itself)."""
    token = os.environ.get("BHASKERA_HUB_TOKEN", "")
    if len(token) < 16:
        _die("set BHASKERA_HUB_TOKEN to a random string of at least 16 characters (the portal app does this for you)")
    prefix = os.environ.get("BHASKERA_EXTERNAL_PREFIX", "").rstrip("/")
    hub = _make_hub(cfg, None, port, None)
    hub.proxy_token, hub.portal_prefix = token, prefix
    started = _start_portal_mlflow(cfg, prefix)
    if started:
        hub.mlflow_port = started[1]
    workdir = launch.find_kit()
    state = hub.state_provider

    def with_portal_links() -> dict:
        out = state()
        out["portal"] = {"mlflow": bool(hub.mlflow_port), "jobs": "/pun/sys/dashboard/activejobs", "logout": "/logout",
                         "files": f"/pun/sys/dashboard/files/fs{workdir}" if workdir else ""}
        return out

    hub.state_provider = with_portal_links
    try:
        server = ray_hub.serve(hub, port, bind)
    except OSError as e:
        if started:
            started[0].terminate()
        _die(f"cannot listen on {bind}:{port} ({e})")
    print(f"ExaAI is ready on {bind}:{port}. It closes with Ctrl-C or when its job ends.", flush=True)
    try:
        _watch(hub, server, quiet=True)
    finally:
        if started:
            started[0].terminate()


def _watch(hub: "ray_hub.Hub", server, quiet: bool = False, idle_stop: Optional[float] = None) -> None:
    announced_idle = False
    try:
        while True:
            added, removed = hub.refresh()
            for link in added:
                print(f"job {link.job_id} ({link.name}) is running on {link.head}; added to the page.", flush=True)
            for job_id in removed:
                print(f"job {job_id} is no longer running; its Ray Dashboard and Grafana are closed. "
                      "Its metrics stay in MLflow.", flush=True)
            if not quiet and not hub.links() and not announced_idle:
                print("no ExaAI job is running yet; waiting (MLflow already lists finished runs) ...", flush=True)
            announced_idle = not hub.links()
            if hub.stopping.wait(10):                               # the user logged out on the page
                print("Logged out from the page: stopping. Your jobs keep running; run the same command to open the page again.", flush=True)
                break
            about = hub.about() if idle_stop else None
            if about and about["idle"] > idle_stop and not about["busy"]:
                print("Nobody has used the page for a while: stopping. The next person's command starts it again.", flush=True)
                break
    except KeyboardInterrupt:
        print()
    finally:
        hub.close()
        server.shutdown()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bhaskera-dashboard",
        description=(
            "Manage the MLflow UI for ExaAI training runs.\n\n"
            "First run: supply --store / --port / --login-node once;\n"
            "subsequent runs need no arguments."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "action",
        nargs="?",
        default="start",
        choices=["start", "stop", "status", "tunnel", "ray", "ssh-config", "portal"],
        help="Subcommand (default: start). 'ray' prints the commands for the Ray Dashboard of a running job; 'ssh-config' prints a laptop SSH entry that shortens them.",
    )
    p.add_argument(
        "--login-port",
        type=int,
        default=None,
        metavar="PORT",
        help="SSH port used to log in to the cluster (saved by 'start'; env: BHASKERA_LOGIN_PORT).",
    )
    p.add_argument(
        "--job",
        default=None,
        metavar="ID",
        help="Slurm job id for the 'ray' subcommand (default: your newest ExaAI job, running or queued).",
    )
    p.add_argument(
        "--ray-port",
        type=int,
        default=_LAPTOP_PORT,
        help="Port on your laptop for the Ray Dashboard in the printed command (default: 8265).",
    )
    p.add_argument(
        "--info",
        action="store_true",
        help="With 'ray': only print the laptop command, do not wait for a job.",
    )
    p.add_argument(
        "--store",
        default=None,
        metavar="URI",
        help="MLflow file-store path (default: ~/mlflow-runs). "
             "Env override: MLFLOW_TRACKING_URI.",
    )
    p.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Port for the MLflow UI (default: {_DEFAULT_PORT}). "
             f"Env override: MLFLOW_PORT.",
    )
    p.add_argument(
        "--login-node",
        default=None,
        metavar="HOSTNAME",
        help="Login-node hostname to print in the ssh -L command "
             "(default: current hostname).",
    )
    p.add_argument(
        "--here",
        action="store_true",
        help="With 'ray': run the page in this terminal, for a tunnel you make yourself. Without it, 'ray' typed on the cluster only "
             "prints the laptop command, and that command starts the page.",
    )
    p.add_argument(
        "--stay",
        action="store_true",
        help="With 'ray': do not move to a login node with internet when this one has none.",
    )
    p.add_argument(
        "--workdir",
        default=None,
        metavar="FOLDER",
        help="The run folder to work in (one with submit.sh; an empty or new folder gets a copy of the kit). Default: the current folder if it "
             "has submit.sh, else the run folder you used last, else your default folder. Start one page per folder to keep work apart.",
    )
    p.add_argument(
        "--node",
        default="",
        metavar="LOGIN_NODE",
        help="With 'ray': the login node to run the page on, for example login01 (the one with internet). The printed command logs in "
             "and goes on to that node.",
    )
    p.add_argument(
        "--user",
        default=None,
        metavar="USER",
        help="SSH username for the tunnel command (default: omitted).",
    )
    p.add_argument("--bind", default="127.0.0.1", metavar="ADDRESS",
                   help="'portal' only: the address to listen on (the portal's proxy must reach it). Default 127.0.0.1.")
    p.add_argument("--hub-port", type=int, default=None, metavar="PORT", help="the port the page listens on ('ray': the one the tunnel command forwards to; set by that command).")
    p.add_argument("--api-port", type=int, default=None, metavar="PORT", help="'ray': the port here that passes programs on your laptop on to the gateway; set by the tunnel command.")
    p.add_argument("--stop", action="store_true", help="With 'ray': stop the running dashboard, for everybody who uses this account.")
    p.add_argument("--shared", action="store_true", help=argparse.SUPPRESS)      # the background page that a session starts
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Do not persist config to ~/.bhaskera/mlflow-ui.json.",
    )
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return p


def _die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def _merge_env(cfg: DashboardConfig) -> DashboardConfig:
    """Let env vars override saved config (env < CLI args < saved)."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if uri.startswith("file://") and not cfg.store:
        cfg.store = uri[len("file://"):]
    env_port = os.environ.get("MLFLOW_PORT")
    if env_port and cfg.port == _DEFAULT_PORT:
        try:
            cfg.port = int(env_port)
        except ValueError:
            pass
    return cfg


def _use_workdir(folder: str) -> Path:
    """Work in ``folder`` (``--workdir``): it must hold submit.sh, or be new or empty, in which case it gets a copy of the kit."""
    path = Path(folder).expanduser().resolve()
    if not (path / "submit.sh").is_file():
        if path.exists() and any(path.iterdir()):
            _die(f"{path} has no submit.sh and is not empty. Give a run folder (one with submit.sh), or a new or empty folder to set one up there.")
        made = paths.ensure_default(dict(os.environ, BHASKERA_RUNS=str(path)))
        if not made:
            _die(f"could not set up a run folder in {path}: the shared kit was not found (load the module first) or the folder is not writable.")
        print(f"Set up a new run folder in {path}.")
    os.environ["BHASKERA_WORKDIR"] = str(path)
    return path


def _settings_from_command_line(args) -> tuple:
    """The saved settings, changed by the command line and the module's environment. Returns (settings, learned_something)."""
    cfg = DashboardConfig.load()
    _merge_env(cfg)
    if args.store is None and not os.environ.get("MLFLOW_TRACKING_URI") and paths.run_folder():
        cfg.store = paths.mlflow_store()       # the run folder's own store, not the one saved by a page started in another folder
    if args.store is not None:
        cfg.store = args.store
    if args.port is not None:
        cfg.port = args.port
    if args.login_node is not None:
        cfg.login_node = args.login_node
    if args.user is not None:
        cfg.user = args.user
    if args.login_port is not None:
        cfg.login_port = args.login_port
    if not cfg.store:
        cfg.store = _DEFAULT_STORE
    if not cfg.port:
        cfg.port = _DEFAULT_PORT

    # The module tells us how people log in (BHASKERA_LOGIN_HOST / _PORT). Keep it, so that a shell that never loaded the module
    # (screen, tmux, a new session) prints the same tunnel command as one that did.
    learned = False
    if not cfg.login_node and os.environ.get("BHASKERA_LOGIN_HOST"):
        cfg.login_node, learned = os.environ["BHASKERA_LOGIN_HOST"], True
    if not cfg.login_port and os.environ.get("BHASKERA_LOGIN_PORT"):
        try:
            cfg.login_port, learned = int(os.environ["BHASKERA_LOGIN_PORT"]), True
        except ValueError:
            pass
    return cfg, learned


def _run_action(args, cfg: DashboardConfig) -> None:
    if args.action == "start":
        cmd_start(cfg)
    elif args.action == "stop":
        cmd_stop()
    elif args.action == "status":
        cmd_status(cfg)
    elif args.action == "tunnel":
        cmd_tunnel(cfg)
    elif args.action == "ssh-config":
        cmd_ssh_config(cfg, args.ray_port)
    elif args.action == "ray":
        if args.stop:
            return cmd_ray_stop()
        if args.hub_port and not args.here and not args.info:
            return cmd_join(cfg, args.job, args.ray_port, args.hub_port, args.api_port)
        # The laptop's command passes --hub-port and opens the page (above); typed on the cluster, 'ray' only prints that command, so only one
        # window (the laptop's) keeps running. --here keeps the page in this terminal instead.
        print_only = args.info or (args.hub_port is None and not args.here)
        if not print_only:
            hop_to_internet_node(sys.argv[1:])
            timing.startup("internet check done")
        cmd_ray(cfg, args.job, print_only, args.ray_port, args.node, args.hub_port, args.shared)
        if print_only and not args.info:
            print("Run that command on your laptop: it starts the page and keeps it open. Nothing else needs to run here.")
            print("(To run the page in this terminal instead, for a tunnel of your own: bhaskera-dashboard ray --here)")
    elif args.action == "portal":
        cmd_portal(cfg, args.bind, args.hub_port or hub_port())


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )
    args = _build_parser().parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.workdir:
        _use_workdir(args.workdir)
    cfg, learned = _settings_from_command_line(args)
    timing.startup("settings read")
    if not args.no_save and (args.action == "start" or learned):
        cfg.save()
    _run_action(args, cfg)


if __name__ == "__main__":
    main()
