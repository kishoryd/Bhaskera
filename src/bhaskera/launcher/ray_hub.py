"""One address for the Ray Dashboards of all your running ExaAI jobs.

Every Slurm job starts its own Ray cluster, and a Ray Dashboard shows only its own cluster. To see several
jobs without knowing their nodes, `bhaskera-dashboard ray` runs this hub on the login node:

* for each running job it keeps an ssh link from the login node to the first node of that job
  (the Ray Dashboard and Grafana listen there only);
* one small proxy, on the single port the laptop forwards, picks the target from the address that was typed:
  ``http://job-<id>.localhost:8265`` is the Ray Dashboard of that job, ``http://grafana-<id>.localhost:8265``
  its Grafana charts and ``http://mlflow.localhost:8265`` MLflow. Browsers send every ``*.localhost`` name to
  the laptop itself, so no setup is needed;
* ``http://localhost:8265`` is a list of the running jobs with links to all of these.

Jobs that start later are picked up by themselves, jobs that end are dropped.
"""
from __future__ import annotations

import html
import os
import json
import http.client
import http.cookies
import http.server
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import hub_guard, launch, timing
from .serve import port_for_job

_MAX_PAGE = 4 * 1024 * 1024    # an HTML page larger than this is passed through unchanged
RAY_PORT = 8265        # on the first node of a job
GRAFANA_PORT = 3000    # on the first node of a job

_HOST = re.compile(r"^(job|grafana)-(\d+)\.localhost(?::\d+)?$|^(mlflow)\.localhost(?::\d+)?$", re.IGNORECASE)
_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
        "transfer-encoding", "upgrade", "host", "origin"}


def target_from_host(host: str) -> Optional[tuple[str, str]]:
    """What an address like ``job-128944.localhost:8265`` asks for: ("job", "128944"), ("grafana", "128944") or
    ("mlflow", ""); None for any other address."""
    m = _HOST.match((host or "").strip())
    if not m:
        return None
    if m.group(3):
        return "mlflow", ""
    return m.group(1).lower(), m.group(2)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_GZ: dict = {}


def _gzip_cached(data: bytes) -> bytes:
    """gzip a response body, remembering the last few (the page itself is the same bytes on every load)."""
    import gzip, hashlib
    key = hashlib.sha1(data).digest()
    hit = _GZ.get(key)
    if hit is None:
        hit = gzip.compress(data, compresslevel=6)
        if len(_GZ) > 8:
            _GZ.clear()
        _GZ[key] = hit
    return hit

class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP over a Unix socket file: the hub's links to job services are socket files only their owner can open."""

    def __init__(self, path: str, timeout: float = 600):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


def connection(target, timeout: float = 600) -> http.client.HTTPConnection:
    """A connection to a link: a socket file (str) or a login-node port (int)."""
    if isinstance(target, str):
        return _UnixHTTPConnection(target, timeout)
    return http.client.HTTPConnection("127.0.0.1", target, timeout=timeout)


def private_socket_dir() -> str:
    """~/.bhaskera/sockets, readable by its owner only. A TCP port on a shared login node can be opened by every user of that node;
    a socket file in this folder only by its owner, so other users cannot reach your jobs' Ray Dashboard, chat servers or MLflow."""
    d = os.path.join(os.path.expanduser("~"), ".bhaskera", "sockets")
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.chmod(d, 0o700)
    return d


@dataclass
class JobLink:
    job_id: str
    name: str
    head: str
    nodes: str
    ray_port: int          # login-node port that reaches the job's Ray Dashboard
    grafana_port: int      # login-node port that reaches the job's Grafana
    proc: object = field(default=None, repr=False)
    kind: str = "train"    # "train" (Ray + Grafana) or "serve" (a chat server for a tuned model)
    serve_port: int = 0    # login-node port that reaches the job's chat server (kind "serve")
    serve_remote_port: int = 0


class Hub:
    """Keeps one ssh link per running job and answers which local port belongs to which job."""

    def __init__(self, list_jobs: Callable[[], list[dict]], head_of: Callable[[str], str],
                 forward_cmd: Callable[[str, int, int], list[str]], *, laptop_port: int = RAY_PORT,
                 mlflow_port: Optional[int] = None,
                 spawn: Callable[..., object] = subprocess.Popen, pick_port: Callable[[], int] = free_port,
                 peer_check: Callable[[tuple, tuple], bool] = hub_guard.same_user_peer,
                 serve_forward_cmd: Optional[Callable[[str, int, int], list[str]]] = None, sock_dir: Optional[str] = None):
        self._list_jobs, self._head_of, self._forward_cmd = list_jobs, head_of, forward_cmd
        self.laptop_port, self.mlflow_port = laptop_port, mlflow_port
        self._spawn, self._pick_port = spawn, pick_port
        self.peer_check = peer_check
        self._serve_forward_cmd = serve_forward_cmd
        self.sock_dir = sock_dir             # links as private socket files in this folder (None: login-node ports, as in tests)
        self._links: dict[str, JobLink] = {}
        self._lock = threading.Lock()
        self.last_used = time.monotonic()
        self.stopping = threading.Event()      # set when the user logs out of the stand-alone page: the command that serves it then ends
        # Set by the command: what the dashboard shows (see hub_state.py) and how it reads a job's log.
        self.state_provider: Optional[Callable[[], dict]] = None
        self.log_provider: Optional[Callable[[str, int], dict]] = None
        self.log_file_provider: Optional[Callable[[str], Optional[Path]]] = None   # the whole log file of a job, for "View full log"
        self.stamp = ""          # the version of the code that is running (see join.stamp)
        self.launcher = None   # launch.Launcher: the Start buttons
        from .file_download import Tickets
        self.file_tickets = Tickets()   # one-time tickets for Download (file_download.py)
        # Behind a web portal (Open OnDemand and the like) the hub is reached over the network, through the portal's own sign-in. It then
        # accepts a request only with this token (a cookie, set from the one link the portal gives the user), and shows no *.localhost links.
        self.proxy_token: Optional[str] = None
        self.portal_prefix = ""     # the path the portal puts in front of the page ("/rnode/<host>/<port>"); MLflow's own pages need to know it
        self.mlflow_demand = None   # dashboard.MlflowOnDemand: MLflow starts on the first visit to its pages (None: MLflow_port is all there is)

    def about(self) -> dict:
        """For other sessions of this account (see join.py): which dashboard this is and whether somebody uses it."""
        from . import join
        downloads = getattr(self.launcher, "downloads", None)
        return {"app": "exaai", "folder": join.folder(), "stamp": self.stamp, "node": join.this_node(),
                "idle": round(time.monotonic() - self.last_used, 1), "busy": bool(downloads and downloads.busy())}

    def refresh(self) -> tuple[list[JobLink], list[str]]:
        """Bring the links in line with the running jobs. Returns (links added, ids of links removed)."""
        jobs = {j["id"]: j for j in self._list_jobs()}
        added, removed = [], []
        with self._lock:
            for job_id in list(self._links):
                link = self._links[job_id]
                if job_id not in jobs or (link.proc is not None and link.proc.poll() is not None):
                    self._stop(link)
                    del self._links[job_id]
                    removed.append(job_id)
            for job_id, job in jobs.items():
                if job_id in self._links:
                    continue
                head = self._head_of(job["nodes"])
                if job.get("kind") == "serve":
                    if self._serve_forward_cmd is None:
                        continue
                    remote = port_for_job(job_id)
                    local = self._endpoint(job_id, "chat")
                    proc = self._spawn(self._serve_forward_cmd(head, local, remote))
                    link = JobLink(job_id, job["name"], head, job["nodes"], 0, 0, proc, "serve", local, remote)
                    self._links[job_id] = link
                    added.append(link)
                    continue
                ray_port, grafana_port = self._endpoint(job_id, "ray"), self._endpoint(job_id, "grafana")
                proc = self._spawn(self._forward_cmd(head, ray_port, grafana_port))
                link = JobLink(job_id, job["name"], head, job["nodes"], ray_port, grafana_port, proc)
                self._links[job_id] = link
                added.append(link)
        return added, removed

    def _endpoint(self, job_id: str, what: str):
        """Where a link listens on this login node: a socket file only you can open, or (without sock_dir) a free port."""
        if not self.sock_dir:
            return self._pick_port()
        path = os.path.join(self.sock_dir, f"{socket.gethostname().split('.')[0]}-{job_id}-{what}.sock")
        try:
            os.unlink(path)
        except OSError:
            pass
        return path

    def job_metrics(self, query: str) -> dict:
        """One chart of a running training job of this user, read from its Prometheus through its Grafana link."""
        from . import job_metrics
        q = urllib.parse.parse_qs(query)
        job_id = (q.get("job") or [""])[0]
        if (q.get("list") or [""])[0]:
            return {"charts": job_metrics.catalogue()}
        link = self._links.get(job_id)
        if link is None or link.kind != "train" or not link.grafana_port:
            return {"error": "the job is not running, or it is not a training job"}

        def get(path: str) -> tuple[int, bytes]:
            try:
                c = connection(link.grafana_port, timeout=20)
                c.request("GET", path, headers={"Host": "localhost"})
                r = c.getresponse()
                return r.status, r.read()
            except OSError:
                return 0, b""
        try:
            minutes = float((q.get("mins") or ["30"])[0])
        except ValueError:
            minutes = 30.0
        return job_metrics.query(job_id, (q.get("key") or [""])[0], minutes, get)

    def links(self) -> list[JobLink]:
        with self._lock:
            return sorted(self._links.values(), key=lambda l: int(l.job_id))

    def link(self, job_id: str) -> Optional[JobLink]:
        with self._lock:
            return self._links.get(job_id)

    def close(self) -> None:
        with self._lock:
            for link in self._links.values():
                self._stop(link)
            self._links.clear()

    @staticmethod
    def _stop(link: JobLink) -> None:
        proc = link.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        for end in (link.ray_port, link.grafana_port, link.serve_port):
            if isinstance(end, str):
                try:
                    os.unlink(end)
                except OSError:
                    pass

    def index_html(self) -> str:
        if self.state_provider is not None:
            from .hub_ui import INDEX_HTML, PORTAL_HTML
            return PORTAL_HTML if self.proxy_token else INDEX_HTML
        rows = []
        for l in self.links():
            rows.append(
                f"<tr><td>{html.escape(l.job_id)}</td><td>{html.escape(l.name)}</td>"
                f"<td>{html.escape(l.nodes)}</td>"
                f"<td><a href='http://job-{l.job_id}.localhost:{self.laptop_port}/'>Ray Dashboard</a></td>"
                f"<td><a href='http://grafana-{l.job_id}.localhost:{self.laptop_port}/'>Grafana charts</a></td></tr>")
        body = ("".join(rows) if rows else
                "<tr><td colspan=5>No ExaAI job is running. This page updates when one starts.</td></tr>")
        return (
            "<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=15>"
            "<title>ExaAI jobs</title>"
            "<style>body{font:15px system-ui,sans-serif;margin:2rem;color:#222}"
            "table{border-collapse:collapse}td,th{padding:.4rem .9rem;border-bottom:1px solid #ddd;text-align:left}"
            "a{color:#0b5cad}</style>"
            "<h2>Your running ExaAI jobs</h2>"
            "<table><tr><th>Slurm job</th><th>Name</th><th>Nodes</th><th></th><th></th></tr>"
            f"{body}</table>"
            f"<p>Training curves of every run, finished and failed ones too: "
            f"<a href='http://mlflow.localhost:{self.laptop_port}/'>MLflow</a></p>")


def _scale_act(form: dict) -> dict:
    """What a Scale button on the Monitoring page asked for."""
    from . import scale, share
    name = share.check_name(str(form.get("name") or ""))
    action = form.get("action")
    if action == "add":
        return {"ok": True, "job": scale.add(name), "text": f"A copy of {name} is starting. It answers once the model has loaded."}
    if action == "remove":
        return {"ok": True, "job": scale.remove(name), "text": f"A copy of {name} is stopping."}
    if action == "settings":
        low = None if form.get("min") in (None, "") else int(form["min"])
        high = None if form.get("max") in (None, "") else int(form["max"])
        s = scale.configure(name, bool(form.get("auto")), low, high)
        return {"ok": True, "settings": s}
    raise share.ShareError("action is add, remove or settings")


def _query_args(query: str) -> dict:
    """"a=1&b=2" as {"a": "1", "b": "2"}. Not URL-decoded: the page only sends ids and numbers this way."""
    return dict(part.split("=", 1) for part in query.split("&") if "=" in part)


# The page's sections, which it shows at their own address (/training, /models ...). Keep in step with XSLUG in page/index.html.
PAGE_PATHS = frozenset("/" + p for p in ("home", "jobs", "datasets", "models", "training", "evaluation", "inference", "access", "monitoring", "cluster", "mlflow"))


class HubRequestHandler(http.server.BaseHTTPRequestHandler):
    """Answers every request to the hub's port. Two kinds of address arrive here:

      http://localhost:PORT           the ExaAI page and its /api/... calls          -> _serve_hub_page()
      http://job-12.localhost:PORT    the Ray Dashboard, Grafana or MLflow of a job  -> _proxy_to_service()

    `hub` is set on the subclass that _handler() makes, so each server has its own."""

    hub: Hub
    server_version = "bhaskera-hub"
    # Keep connections open and reuse them. Over an SSH tunnel every new connection is a new channel through the
    # login node; HTTP/1.0 opened one per request, and a busy page opened dozens at once, which broke the tunnel.
    protocol_version = "HTTP/1.1"
    timeout = 30                     # an idle connection is closed after this, so it does not hold a place

    def parse_request(self):
        self._consumed = False       # whether this request's body has been read
        return super().parse_request()

    def end_headers(self):
        """Close the connection after this answer when the request body was not read (it would be taken for the
        next request) or when the answer has no length (its end is the end of the connection)."""
        headers = getattr(self, "headers", None)
        try:
            waiting = headers is not None and (int(headers.get("Content-Length") or 0) > 0 or bool(headers.get("Transfer-Encoding")))
        except ValueError:
            waiting = True
        if self.close_connection or (waiting and not getattr(self, "_consumed", False)):
            self.close_connection = True
            self.send_header("Connection", "close")
        t0 = getattr(self, "_t0", None)
        if t0 is not None:                       # how long this answer took to make (timing.py); a browser's network panel shows it
            self.send_header("Server-Timing", timing.header((time.perf_counter() - t0) * 1000, getattr(self, "_parts", None)))
        super().end_headers()

    def _read(self, length: int) -> bytes:
        data = self.rfile.read(length)
        self._consumed = True
        return data

    def log_message(self, *args):
        pass

    def log_request(self, code="-", size="-"):
        """With BHASKERA_TIMING_LOG set: one line per request (address without its query, status, milliseconds to the answer's start)."""
        t0 = getattr(self, "_t0", None)
        if t0 is None or not timing.log_file():
            return
        host = (self.headers.get("Host", "") if getattr(self, "headers", None) else "").split(":")[0]
        timing.write(f"request {self.command} {host} {self.path.split('?')[0]} {code} {(time.perf_counter() - t0) * 1000:.1f}ms")


    def _send_security_headers(self) -> None:
        for name, value in hub_guard.SECURITY_HEADERS.items():
            self.send_header(name, value)

    def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8") -> None:
        data = body.encode()
        zipped = len(data) > 4096 and "gzip" in (self.headers.get("Accept-Encoding") or "")
        if zipped:      # the page is about 500 KB of text; compressed it is a fifth of that, which matters over an SSH tunnel
            data = _gzip_cached(data)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if zipped:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(data)))
        self._send_security_headers()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, payload: dict, code: int = 200) -> None:
        if isinstance(payload, dict) and isinstance(payload.get("timing"), dict):
            self._parts = payload["timing"]          # the refresh names its parts in the Server-Timing header
        try:
            text = json.dumps(payload, default=str)
        except (TypeError, ValueError):
            return self._send(500, "{}", "application/json")
        data = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self._send_security_headers()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _redirect(self, location: str, status: int = 302, cookie: str = "") -> None:
        self.send_response(status)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()


    def _body_length(self) -> int:
        return int(self.headers.get("Content-Length") or 0)

    def _comes_from_our_page(self) -> bool:
        """True for a request sent by the ExaAI page itself. Other web sites cannot add the X-Requested-With header,
        and (when there is no portal) their Origin is not one of ours."""
        origin = self.headers.get("Origin")
        foreign_origin = origin and not self.hub.proxy_token and not hub_guard.origin_allowed(origin)
        return not foreign_origin and self.headers.get("X-Requested-With") == "bhaskera"


    def _handle(self) -> None:
        self._t0, self._parts = time.perf_counter(), None
        hub = self.hub
        self._drop_portal_prefix()
        if not self._access_allowed():
            return
        if self.path != "/api/ping":            # asking whether the page is in use is not using it
            hub.last_used = time.monotonic()
        target = None if hub.proxy_token else target_from_host(self.headers.get("Host", ""))
        if target is None:
            self._serve_hub_page()
        else:
            self._proxy_to_service(*target)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _handle

    def _drop_portal_prefix(self) -> None:
        """Some portals pass the request on without removing their own prefix from the address: remove it here."""
        hub = self.hub
        if not (hub.proxy_token and hub.portal_prefix):
            return
        path, sep, query = self.path.partition("?")
        if path == hub.portal_prefix or path.startswith(hub.portal_prefix + "/"):
            self.path = (path[len(hub.portal_prefix):] or "/") + sep + query

    def _access_allowed(self) -> bool:
        """Behind a portal: needs the session token. On its own: only the user who started it, on localhost.
        When the answer is False, the refusal (or the sign-in redirect) has been sent already."""
        hub = self.hub
        if hub.proxy_token:
            if self._has_session_token():
                return True
            if not self._sign_in_with_password():
                self._send(403, "Open ExaAI from the Sessions page of the portal; this address needs the session link.")
            return False
        if not hub.peer_check(self.client_address, self.server.server_address):
            self._send(403, "This page is private to the user who started it.")
            return False
        if not hub_guard.host_allowed(self.headers.get("Host", "")):
            self._send(421, "Open the hub as http://localhost:<port>.")
            return False
        return True


    def _has_session_token(self) -> bool:
        """True when the request carries the token, in the cookie or as the password of Basic authentication."""
        import base64
        import hmac
        token = (self.hub.proxy_token or "").encode()
        cookie = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
        from_cookie = cookie["bhaskera_session"].value if "bhaskera_session" in cookie else ""
        from_basic = ""
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("basic "):
            try:
                from_basic = base64.b64decode(auth[6:]).decode().partition(":")[2]
            except Exception:
                from_basic = ""
        return any(hmac.compare_digest(given.encode(), token) for given in (from_cookie, from_basic) if given)

    def _sign_in_with_password(self) -> bool:
        """A request that brings the token in its address or in a form gets the cookie and is sent on to the page.
        Returns True when it did (the redirect is sent)."""
        import hmac
        path, _, query = self.path.partition("?")
        given = ""
        if self.command == "POST" and path.rstrip("/") == "":
            length = self._body_length()
            if 0 < length <= 4096:
                form = urllib.parse.parse_qs(self._read(length).decode(errors="replace"))
                given = form.get("password", [""])[0]
        elif self.command == "GET":
            given = urllib.parse.parse_qs(query).get("password", [""])[0]
        token = self.hub.proxy_token or ""
        if not (given and hmac.compare_digest(given.encode(), token.encode())):
            return False
        cookie = f"bhaskera_session={token}; HttpOnly; SameSite=Lax"
        if self.headers.get("X-Forwarded-Proto") == "https":
            cookie += "; Secure"
        self._redirect("./", status=303, cookie=cookie)
        return True


    def _serve_hub_page(self) -> None:
        hub = self.hub
        path, _, query = self.path.partition("?")
        if hub.proxy_token and hub.mlflow_port and (path == "/mlflow" or path.startswith("/mlflow/")):
            return self._mlflow_in_portal(path, query)
        if path in ("/", "/index.html") or path in PAGE_PATHS:       # the page's own sections (/jobs, /datasets ...) are the same page
            return self._send(200, hub.index_html())
        if path == "/api/ping":
            return self._json(hub.about())
        if path == "/api/state" and hub.state_provider is not None:
            return self._json(hub.state_provider())
        if path == "/api/metrics":
            return self._json(hub.job_metrics(query))
        if path == "/api/gpus":
            from .hub_state import gpu_availability
            return self._json(gpu_availability())
        if path == "/api/launch":
            return self._api_launch()
        if path == "/api/share":
            return self._api_share()
        if path == "/api/monitor":
            return self._api_monitor(query)
        if path == "/api/scale":
            return self._api_scale()
        if path == "/api/logout":
            return self._api_logout()
        if path == "/api/resume":
            return self._api_resume(query)
        if path == "/api/upload":
            return self._api_upload(query)
        if path == "/api/paths" and hub.launcher is not None:
            return self._api_paths(query)
        if path in ("/api/chat", "/api/serve"):
            return self._api_chat(path, query)
        if path == "/api/log" and hub.log_provider is not None:
            return self._api_log(query)
        if path == "/api/diagnose":
            return self._api_diagnose(query)
        if path == "/api/timeline":
            return self._api_timeline(query)
        if path == "/api/flow":
            return self._api_flow(query)
        if path == "/api/media" and hub.launcher is not None:
            return self._api_media(query)
        if path == "/api/files" and hub.launcher is not None:
            return self._api_files(query)
        self._send(404, "Open the list of jobs at http://localhost first.")

    def _api_paths(self, query: str) -> None:
        """/api/paths?q=TEXT&kind=dir|file: folders and files the form can suggest."""
        args = urllib.parse.parse_qs(query)
        text = (args.get("q") or [""])[0]
        kind = (args.get("kind") or ["dir"])[0]
        self._json({"paths": self.hub.launcher.path_hints(text, kind)})

    def _api_log(self, query: str) -> None:
        """/api/log?job=ID&lines=N: the end of a job's log (300 lines when N is missing).
        /api/log?job=ID&full=1 sends the whole file as plain text (&download=1 to save it), read and sent 1 MB at a time."""
        args = _query_args(query)
        if args.get("full") and self.hub.log_file_provider is not None:
            return self._send_log_file(args.get("job", ""), bool(args.get("download")))
        if args.get("around", "").isdigit():
            return self._json(self._log_around(args.get("job", ""), int(args["around"])))
        lines = int(args["lines"]) if args.get("lines", "").isdigit() else 300
        self._json(self.hub.log_provider(args.get("job", ""), lines))

    def _own_log(self, job_id: str) -> Optional[Path]:
        """The log file of one of this user's jobs (the provider checks that), or None."""
        if self.hub.log_file_provider is None or not re.fullmatch(r"\d+", job_id or ""):
            return None
        try:
            return self.hub.log_file_provider(job_id)
        except Exception:
            return None

    def _log_around(self, job_id: str, line: int, before: int = 8, after: int = 8) -> dict:
        """/api/log?job=ID&around=N: lines N-8 to N+8 of the log, numbered, so the page can show the evidence of a finding in place."""
        path = self._own_log(job_id)
        if path is None:
            return {"error": "no log for this job"}
        from .diagnose import _clean
        lo, hi, rows = max(1, line - before), line + after, []
        try:
            with open(path, errors="replace") as fh:
                for n, text in enumerate(fh, 1):
                    if n >= lo:
                        rows.append([n, _clean(text, 400)])
                    if n >= hi:
                        break
        except OSError as e:
            return {"error": str(e)}
        return {"job": job_id, "line": line, "rows": rows, "path": str(path)}

    def _api_timeline(self, query: str) -> None:
        """/api/timeline?job=ID: the stages the job and its trainer recorded (logs/timeline_<id>.tsv next to its log)."""
        job = _query_args(query).get("job", "")
        path = self._own_log(job)
        if path is None:
            return self._json({"job": job, "events": []})
        from bhaskera.utils import timeline
        self._json({"job": job, "events": timeline.read(path.parent / f"timeline_{job}.tsv")})

    def _api_flow(self, query: str) -> None:
        """/api/flow?job=ID&kind=K: the settings the "How it runs" view draws, read from the job's recipe or the arguments
        the page started it with. Only the user's own jobs: one started from this page, or one whose log is theirs."""
        from . import flow
        args = _query_args(query)
        job, kind = args.get("job", ""), args.get("kind", "")
        if not re.fullmatch(r"\d{1,12}", job or "") or kind not in ("train", "tokenize", "serve", "eval"):
            return self._json({"kind": kind, "unknown": "no drawing for this job"})
        launcher = self.hub.launcher
        started = []
        try:
            started = launcher.args_for(job) if launcher is not None else []
        except Exception:
            started = []
        log = self._own_log(job)
        if not started and log is None:
            return self._json({"kind": kind, "unknown": "the job's settings are not known yet"})
        kit = getattr(launcher, "kit", None)
        try:
            if kind in ("train", "tokenize"):
                recipe = None
                if started and started[0] == "tokenize" and len(started) > 1:
                    recipe = started[1]
                elif started and str(started[0]).endswith((".yaml", ".yml")):
                    recipe = started[0]
                elif log is not None:
                    from .hub_state import config_path_from_log, read_head_tail
                    recipe = config_path_from_log(read_head_tail(log)[0])
                out = flow.describe(kind, recipe=recipe, kit=kit)
            else:
                out = flow.describe(kind, args=started if started and started[0] == kind else None)
        except Exception as e:                                  # a broken recipe must not break the page
            out = {"kind": kind, "unknown": f"could not read the job's settings: {e}"}
        out["job"] = job
        self._json(out)

    def _api_diagnose(self, query: str) -> None:
        """/api/diagnose?job=ID: how the job ended and why, each finding with its log line (bhaskera-diagnose --json),
        and the command the page started it with, when it did."""
        args = _query_args(query)
        job = args.get("job", "")
        out: dict = {"job": job, "command": ""}
        if self.hub.launcher is not None:
            try:
                out["command"] = self.hub.launcher.command_for(job)
            except Exception:
                pass
        if args.get("log") == "0":                              # only the command (a job that did not fail)
            return self._json(out)
        path = self._own_log(job)
        if path is None:
            out["error"] = "no log for this job"
            return self._json(out)
        try:
            if path.stat().st_size > 64 * 2 ** 20:
                out["error"] = "the log is larger than 64 MB; run bhaskera-diagnose on it in a terminal"
                return self._json(out)
            from . import diagnose
            text = path.read_text(errors="replace")
            out.update(diagnose.as_dict(text))
        except Exception as e:                                  # a broken log must not break the page
            out["error"] = f"could not read the log: {e}"
        self._json(out)

    def _api_launch(self) -> None:
        """/api/launch: GET gives what the form offers, POST starts (or checks) a job from a small form."""
        launcher = self.hub.launcher
        if launcher is None:
            if self.command == "GET":
                return self._json({"enabled": False, "reason": "Starting jobs is not available here."})
            return self._json({"error": "not available"}, 404)
        if self.command == "GET":
            return self._launch_options(launcher)
        form = self._posted_form()
        if form is None:
            return
        try:
            self._json(launcher.launch(form))
        except launch.LaunchError as e:
            self._json({"error": str(e)}, 400)

    def _posted_form(self) -> Optional[dict]:
        """The small form the page sent, or None after an error answer has been sent."""
        if self.command != "POST":
            self._json({"error": "use POST"}, 405)
        elif not self._comes_from_our_page():
            self._json({"error": "this request does not come from the ExaAI page"}, 403)
        elif (length := self._body_length()) > hub_guard.MAX_FORM_BODY:
            self._json({"error": "request too large"}, 413)
        else:
            try:
                form = json.loads(self._read(length) or b"{}")
                if isinstance(form, dict):
                    return form
            except ValueError:
                pass
            self._json({"error": "the form could not be read"}, 400)
        return None

    def _api_share(self) -> None:
        """/api/share: GET shows who may use the shared models and how much they do; POST changes it (see share_page.py)."""
        from . import share, share_page
        try:
            if self.command == "GET":
                return self._json(share_page.state())
            form = self._posted_form()
            if form is not None:
                self._json(share_page.act(form))
        except (share.ShareError, OSError) as e:
            self._json({"error": str(e)}, 400)

    def _api_monitor(self, query: str) -> None:
        """/api/monitor?period=day&user=&model= (GET): how the shared models are doing (see monitor.py)."""
        from . import monitor, share
        args = _query_args(query)
        try:
            self._json(monitor.page_report(args.get("period", "day"), args.get("user", ""), args.get("model", "")))
        except (share.ShareError, OSError) as e:
            self._json({"error": str(e)}, 400)

    def _api_scale(self) -> None:
        """/api/scale: GET lists the copies of each shared model; POST {name, action: add|remove|settings, auto, min, max}
        changes them (see scale.py)."""
        from . import scale, share
        try:
            if self.command == "GET":
                return self._json({"models": scale.overview(), "gateway": bool(share.gateway_state())})
            form = self._posted_form()
            if form is not None:
                self._json(_scale_act(form))
        except (share.ShareError, OSError, ValueError, TypeError) as e:
            self._json({"error": str(e)}, 400)

    def _launch_options(self, launcher) -> None:
        """GET /api/launch: what the form offers. ?pending=ID asks for the result of a start that was answered at once;
        ?fresh=1 says a job has ended, so what it made must be offered now and not after the next refresh."""
        args = _query_args(self.path.split("?", 1)[1] if "?" in self.path else "")
        if args.get("pending"):
            return self._json(launcher.pending(args["pending"]))
        if args.get("fresh") and hasattr(launcher, "forget_options"):
            launcher.forget_options()
        self._json(launcher.options_fast() if hasattr(launcher, "options_fast") else launcher.options())

    def _api_upload(self, query: str) -> None:
        """/api/upload?id=U&file=I&offset=N (POST, raw bytes): one piece of a file sent from the user's computer.
        The piece is written to disk as it is read; nothing large is held in memory. Any problem becomes an answer
        to the page, never a crash of the page's server."""
        launcher = self.hub.launcher
        if launcher is None or self.command != "POST":
            return self._json({"error": "not available"}, 404)
        if not self._comes_from_our_page():
            self.close_connection = True
            return self._json({"error": "this request does not come from the ExaAI page"}, 403)
        from .uploads import CHUNK_MAX, Behind, UploadError
        try:
            length = self._body_length()
        except ValueError:
            return self._json({"error": "the size of the piece is missing"}, 400)
        if length > CHUNK_MAX:
            self.close_connection = True                       # do not read a body this large
            return self._json({"error": f"a piece is at most {CHUNK_MAX // 2**20} MB"}, 413)
        args = _query_args(query)
        try:
            done = launcher.uploads.write(args.get("id"), args.get("file"), args.get("offset"), length, self.rfile)
            self._consumed = True
            self._json({"ok": True, **done})
        except Behind as e:
            self.close_connection = True                       # the piece was not read
            self._json({"error": str(e), "have": e.size}, 409)
        except (UploadError, launch.LaunchError) as e:
            self.close_connection = True
            self._json({"error": str(e)}, 400)
        except OSError as e:
            self.close_connection = True
            self._json({"error": f"the file could not be written: {e.strerror or e}"}, 507 if getattr(e, "errno", 0) in (28, 122) else 500)
        except Exception as e:                                 # never let one piece take the page's server down
            self.close_connection = True
            self._json({"error": f"the piece could not be saved: {e}"[:300]}, 500)

    def _api_resume(self, query: str) -> None:
        """/api/resume?run=ID: what a stopped run left behind, and whether it can be resumed."""
        if self.hub.launcher is None or self.command != "GET":
            return self._json({"error": "not available"}, 404)
        try:
            self._json(self.hub.launcher.resume_info(_query_args(query).get("run", "")))
        except launch.LaunchError as e:
            self._json({"error": str(e)}, 400)

    def _api_files(self, query: str) -> None:
        """POST /api/files {what, name, version | path}: a ticket for one listed folder. GET /api/files?t=: the download."""
        if self.command == "POST":
            if not self._comes_from_our_page():
                return self._json({"error": "this request does not come from the ExaAI page"}, 403)
            try:
                form = json.loads(self._read(min(self._body_length(), 4096)) or b"{}")
                got = self.hub.launcher.download_target(form if isinstance(form, dict) else {})
            except Exception as e:                 # LaunchError and bad JSON: a short message, never a crash
                return self._json({"error": str(e)[:300] or "that cannot be downloaded"}, 400)
            return self._json({"ok": True, "url": "api/files?t=" + self.hub.file_tickets.issue(got["path"], got["name"])})
        got = self.hub.file_tickets.take(_query_args(query).get("t", ""))
        if got is None:
            return self._send(404, "This download link has run out. Press Download on the page again.", "text/plain; charset=utf-8")
        self._send_download(*got)

    def _send_download(self, path: str, name: str) -> None:
        """Send a folder as a .tar (length not known ahead: the connection closes at the end) or a file as it is."""
        from . import file_download
        is_folder = os.path.isdir(path)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-tar" if is_folder else "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{file_download.file_name(name, path)}"')
        self.send_header("X-Content-Type-Options", "nosniff")
        if is_folder:
            self.send_header("Connection", "close")
            self.close_connection = True
        else:
            self.send_header("Content-Length", str(os.path.getsize(path)))
        self.end_headers()
        try:
            if is_folder:
                file_download.write_tar(path, self.wfile)
            else:
                file_download.write_file(path, self.wfile)
        except (BrokenPipeError, ConnectionResetError):
            pass                                   # the browser stopped the download
        except OSError:
            self.close_connection = True           # a file could not be read: the browser sees the download fail

    def _api_media(self, query: str) -> None:
        """/api/media?name=&version=&row=&col=: a picture, sound or video of a dataset row, for previewing on the page."""
        import shutil
        args = _query_args(query)
        try:
            got = self.hub.launcher.data_media(args.get("name", ""), args.get("version", ""), args.get("row", ""), args.get("col", ""))
        except Exception as e:                     # LaunchError and anything unexpected: a short message, never a crash
            return self._send(404, str(e)[:300] or "That file could not be read.", "text/plain; charset=utf-8")
        try:
            with open(got["path"], "rb") as f:
                size = os.fstat(f.fileno()).st_size
                self.send_response(200)
                self.send_header("Content-Type", got["mime"])
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "private, max-age=600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'none'; sandbox")
                name = re.sub(r"[^A-Za-z0-9_.-]", "_", got["name"]) or "media"
                self.send_header("Content-Disposition", f'inline; filename="{name}"')
                self.end_headers()
                try:
                    while True:
                        buf = f.read(2**20)
                        if not buf:
                            break
                        self.wfile.write(buf)
                except (BrokenPipeError, ConnectionResetError):
                    pass                              # the preview was closed while sending
        except OSError:
            self._send(404, "That file could not be read.", "text/plain; charset=utf-8")
        finally:
            shutil.rmtree(got["dir"], ignore_errors=True)

    def _send_log_file(self, job_id: str, download: bool) -> None:
        try:
            path = self.hub.log_file_provider(job_id)
        except Exception:
            path = None
        if path is None:
            return self._send(404, "There is no log for this job (it may be someone else's, or older than the job history the page keeps).", "text/plain; charset=utf-8")
        try:
            f = open(path, "rb")
        except OSError:
            return self._send(404, "The log file could not be opened.", "text/plain; charset=utf-8")
        with f:
            size = os.fstat(f.fileno()).st_size              # a running job's log grows: send what is there now
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", path.name) or f"job-{job_id}.log"
            self.send_header("Content-Disposition", f'{"attachment" if download else "inline"}; filename="{name}"')
            self.end_headers()
            left = size
            try:
                while left > 0:
                    buf = f.read(min(2**20, left))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    left -= len(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass                                          # the tab was closed while sending

    def _api_logout(self) -> None:
        """/api/logout (POST). Behind a portal it clears the page's own cookie (the portal signs the user out itself).
        On a stand-alone page there is no sign-in, so it asks the command that serves the page to stop.
        Running jobs are not touched."""
        if self.command != "POST" or not self._comes_from_our_page():
            return self._json({"error": "this request does not come from the ExaAI page"}, 403)
        if not self.hub.proxy_token:
            self.hub.stopping.set()
            return self._json({"ok": True, "mode": "local"})
        body = b'{"ok": true, "mode": "portal"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Set-Cookie", "bhaskera_session=; Max-Age=0; HttpOnly; SameSite=Lax")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _api_chat(self, path: str, query: str) -> None:
        """/api/chat?job=ID (POST) and /api/serve?job=ID (GET): the chat server of one of this user's serve jobs."""
        link = self.hub.link(_query_args(query).get("job", ""))
        if link is None or link.kind != "serve" or not link.serve_port:
            return self._json({"error": "no chat server is running for this job"}, 404)
        if path == "/api/serve":
            return self._relay(link.serve_port, link.serve_remote_port, "/health", None, "The chat server")
        if self.command != "POST":
            return self._json({"error": "use POST"}, 405)
        if not self._comes_from_our_page():
            return self._json({"error": "this request does not come from the ExaAI page"}, 403)
        length = self._body_length()
        if length > hub_guard.MAX_CHAT_BODY:
            return self._json({"error": "request too large"}, 413)
        body = self._read(length) if length else b"{}"
        self._relay(link.serve_port, link.serve_remote_port, "/v1/chat/completions", body, "The chat server")

    def _mlflow_in_portal(self, path: str, query: str) -> None:
        """MLflow's own pages inside the portal tab: /mlflow/... goes to the MLflow of this session, which was started
        to serve under <portal prefix>/mlflow, so the prefix the portal strips is put back."""
        if path == "/mlflow":
            return self._redirect("mlflow/")
        length = self._body_length()
        if length > hub_guard.MAX_BODY:
            return self._send(413, "Request too large.")
        body = self._read(length) if length else None
        address = self.hub.portal_prefix + path + (f"?{query}" if query else "")
        self._relay(self.hub.mlflow_port, self.hub.mlflow_port, address, body, "MLflow", strip_auth=True)


    def _proxy_to_service(self, kind: str, job_id: str) -> None:
        if self.command not in hub_guard.SAFE_METHODS:
            origin = self.headers.get("Origin")
            if origin and not hub_guard.origin_allowed(origin):
                return self._send(403, "Requests from other web sites are not allowed.")
            if not hub_guard.method_allowed(kind, self.command):
                return self._send(405, "The Ray Dashboard is read-only here; use SSH to submit or stop jobs.")
        port, service_port, what = self._upstream(kind, job_id)
        if port is None and kind == "mlflow" and self.hub.mlflow_demand is not None:
            return self._mlflow_starting()
        if port is None:
            return self._send(404, f"{what} is not running.")
        if "upgrade" in self.headers.get("Connection", "").lower():
            return self._send(501, "Live connections are not available through the hub.")
        length = self._body_length()
        if length > hub_guard.MAX_BODY:
            return self._send(413, "Request too large.")
        body = self._read(length) if length else None
        self._relay(port, service_port, self.path, body, what, back_link=kind in ("mlflow", "job"))

    def _mlflow_starting(self) -> None:
        """MLflow was asked for and is starting (MlflowOnDemand): a page that reloads itself until MLflow answers."""
        if self.command != "GET":
            return self._send(503, "MLflow is starting; try again in a moment.", "text/plain; charset=utf-8")
        self._send(503, "<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='1'><title>MLflow is starting</title>"
                        "<body style='font-family:sans-serif;margin:3em'><p>MLflow is starting. This page opens it by itself when it is "
                        "ready, usually within ten seconds.</p></body>")

    def _upstream(self, kind: str, job_id: str) -> tuple[Optional[int], int, str]:
        """(login-node port, port the service believes it has, what to call it in messages)."""
        hub = self.hub
        if kind == "mlflow":      # a socket file (the page's own MLflow) or a port; MLflow checks the Host it is given
            if hub.mlflow_demand is not None:
                hub.mlflow_demand.touch()
            return hub.mlflow_port, (5000 if isinstance(hub.mlflow_port, str) else hub.mlflow_port or 0), "MLflow"
        link = hub.link(job_id)
        if link is None:
            return None, 0, f"Job {html.escape(job_id)}"
        if kind == "grafana":
            return link.grafana_port, GRAFANA_PORT, f"The charts of job {html.escape(job_id)}"
        return link.ray_port, RAY_PORT, f"The dashboard of job {html.escape(job_id)}"

    def _relay(self, port: int, service_port: int, path: str, body: Optional[bytes], what: str,
               back_link: bool = False, strip_auth: bool = False) -> None:
        """Send the request to a service behind an SSH link and pass its answer back as it arrives (streaming works).
        With back_link, a page of that service gets a small link back to the dashboard."""
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in _HOP and not (strip_auth and k.lower() in ("cookie", "authorization"))}
        headers["Host"] = f"localhost:{service_port}"
        if back_link and self.command == "GET":
            headers["Accept-Encoding"] = "identity"              # the page must arrive readable to be extended
        try:
            conn = connection(port, timeout=600)
            conn.request(self.command, path, body, headers)
            resp = conn.getresponse()
        except OSError:
            return self._send(502, f"{what} is not up yet; try again in a minute.")
        if back_link and self._is_plain_html_page(resp):
            self._send_page_with_back_link(resp)
        else:
            self._stream_answer(resp)
        conn.close()

    def _is_plain_html_page(self, resp) -> bool:
        """A normal HTML page we may extend: not compressed, and with no content security policy that would block it."""
        ctype = (resp.getheader("Content-Type") or "").lower()
        return (self.command == "GET" and resp.status == 200 and ctype.startswith("text/html")
                and not resp.getheader("Content-Encoding") and not resp.getheader("Content-Security-Policy"))

    def _send_page_with_back_link(self, resp) -> None:
        try:
            page = resp.read(_MAX_PAGE + 1)
        except (OSError, http.client.HTTPException):
            page = b""
        if 0 < len(page) <= _MAX_PAGE:
            page = hub_guard.with_back_link(page, self.headers.get("Host", ""))
        self.send_response(resp.status)
        for name, value in resp.getheaders():
            if name.lower() not in _HOP and name.lower() != "content-length":
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def _stream_answer(self, resp) -> None:
        """Pass the answer on piece by piece, as it arrives."""
        if resp.getheader("Content-Length") is None and self.command != "HEAD" and resp.status not in (204, 304):
            self.close_connection = True          # no length: the end of the connection marks the end of the answer
        self.send_response(resp.status)
        for name, value in resp.getheaders():
            if name.lower() not in _HOP:
                self.send_header(name, value)
        self.end_headers()
        if self.command == "HEAD":
            return
        read = getattr(resp, "read1", resp.read)     # read1 returns what has arrived instead of waiting for a full block
        try:
            while True:
                chunk = read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            pass


def _handler(hub: Hub):
    """The request handler class for this hub."""
    return type("Handler", (HubRequestHandler,), {"hub": hub})


class _Server(http.server.ThreadingHTTPServer):
    """A threaded server that serves at most MAX_CONNECTIONS connections at once. More wait their turn (up to
    SLOT_WAIT seconds) instead of being cut: a cut connection looks like a broken tunnel to the person's browser."""

    SLOT_WAIT = 15

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(hub_guard.MAX_CONNECTIONS)

    def process_request(self, request, client_address):
        if not self._slots.acquire(timeout=self.SLOT_WAIT):
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return          # the browser closed a connection it kept open, or it sat idle too long: normal, not an error
        super().handle_error(request, client_address)


def serve(hub: Hub, port: int, bind: str = "127.0.0.1") -> http.server.ThreadingHTTPServer:
    """Start the proxy in its own thread, on 127.0.0.1 unless told otherwise (raises OSError when the port is taken)."""
    srv = _Server((bind, port), _handler(hub))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
