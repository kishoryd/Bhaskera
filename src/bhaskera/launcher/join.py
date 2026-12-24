"""One dashboard for everybody who uses an account.

The command people run on their laptop ends in ``bhaskera-dashboard ray --hub-port N --api-port M`` on whichever login node the address
gave them. That process is a session:

  * It looks for the dashboard of this run folder (``dashboard-*.json`` in the account's settings) and starts one in the background when there
    is none, so the dashboard does not end with the terminal of the person who came first.
  * When the dashboard is on another login node, it listens on port N here and passes the connections on. It does the same for the
    gateway on port M, so the gateway may run on any login node too.

A dashboard that nobody has used for IDLE_STOP seconds stops by itself. Passing on goes through a socket file in a private folder, and
the ports here answer only this account's own processes (see hub_guard): the page has no password, and a login node is shared.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import os
import select
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Union

from bhaskera import paths
from . import hub_guard, share

IDLE_STOP = 30 * 60
IN_USE = 90                      # a page used within this many seconds is somebody's: a session pings every PING seconds
PING = 20
START_WAIT = 90
LOCK_STALE = START_WAIT + 30
Target = Union[int, str]         # a port on this machine, or a socket file


class JoinError(Exception):
    """Shown to the person as it is."""


def this_node() -> str:
    return socket.gethostname().split(".")[0]


# ---- where the dashboard is ----

def folder() -> str:
    """The run folder a dashboard belongs to. An account can have several, each with its own dashboard."""
    return str(paths.run_folder() or paths.state_dir())


def _file(kind: str = "json") -> Path:
    return paths.state_dir() / f"dashboard-{hashlib.sha256(folder().encode()).hexdigest()[:10]}.{kind}"


def stamp() -> str:
    """Changes when the installed code changes, so that an unused dashboard of an older version is not joined."""
    here = Path(__file__).resolve().parent
    return f"{here}:{max(int(f.stat().st_mtime) for f in here.glob('*.py'))}"


def announce(port: int) -> None:
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}")
    tmp.write_text(json.dumps({"node": this_node(), "port": port, "pid": os.getpid()}))
    os.replace(tmp, f)


def saved() -> Optional[dict]:
    try:
        d = json.loads(_file().read_text())
        return {"node": str(d["node"]), "port": int(d["port"]), "pid": int(d["pid"])}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def forget() -> None:
    d = saved()
    if d and d["pid"] == os.getpid() and d["node"] == this_node():
        with contextlib.suppress(OSError):
            _file().unlink()


# ---- asking a dashboard ----

def _request(target: Target, method: str, path: str, timeout: float = 5) -> Optional[dict]:
    from .ray_hub import connection
    c = connection(target, timeout)
    try:
        c.request(method, path, headers={"Host": "localhost", "X-Requested-With": "bhaskera"})
        r = c.getresponse()
        d = json.loads(r.read(65536))
        return d if r.status == 200 and isinstance(d, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        c.close()


def ping(target: Target, keep: bool = False) -> Optional[dict]:
    """What the dashboard says about itself, or None when none answers. ``keep`` counts as use, so it does not stop by itself."""
    d = _request(target, "GET", "/api/ping" + ("?keep=1" if keep else ""))
    return d if d and d.get("app") == "exaai" else None


def in_use(info: Optional[dict]) -> bool:
    return bool(info) and (info.get("idle", 0) < IN_USE or bool(info.get("busy")))


# ---- reaching another login node ----

class Link:
    """A socket file here that ends at a port of another login node. The ssh behind it is started again when it drops."""

    def __init__(self, node: str, port: int, spawn: Callable = subprocess.Popen):
        from .ray_hub import private_socket_dir
        self.node, self.port, self._spawn = node, port, spawn
        self.path = os.path.join(private_socket_dir(), f"{this_node()}-join-{os.getpid()}-{port}.sock")
        self._proc, self._lock, self._tried = None, threading.Lock(), 0.0

    def up(self, wait: float = 15) -> bool:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                if self._tried and time.monotonic() - self._tried < 3:       # do not hammer a node that refuses
                    return False
                self._tried = time.monotonic()
                with contextlib.suppress(OSError):
                    os.unlink(self.path)
                # `cat` ends when this process does, however it ends, and the ssh with it.
                log = open(_file("log"), "a")
                self._proc = self._spawn(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ExitOnForwardFailure=yes",
                                          "-o", "StreamLocalBindUnlink=yes", "-o", "ServerAliveInterval=15", "-L", f"{self.path}:localhost:{self.port}",
                                          self.node, "cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
                log.close()
            end = time.monotonic() + wait
            while time.monotonic() < end:
                if os.path.exists(self.path):
                    return True
                if self._proc.poll() is not None:
                    return False
                time.sleep(0.1)
            self._stop()
            return False

    def _stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(5)
        self._proc = None

    def close(self) -> None:
        with self._lock:
            self._stop()
            with contextlib.suppress(OSError):
                os.unlink(self.path)


# ---- passing connections on ----

def _pump(a: socket.socket, b: socket.socket) -> None:
    """Copy both ways until both sides have finished."""
    other, still = {a: b, b: a}, [a, b]
    while still:
        for s in select.select(still, [], [])[0]:
            data = s.recv(65536)
            if data:
                other[s].sendall(data)
            else:
                still.remove(s)
                with contextlib.suppress(OSError):
                    other[s].shutdown(socket.SHUT_WR)


class Relay:
    """Listens on a port of this login node and passes each connection to ``target()``. When another session of this account already
    listens there, that one does the work, and this one takes over once it is gone (``listen`` is called again and again)."""

    def __init__(self, port: int, target: Callable[[], Optional[Target]], refusal: str = "", peer_check: Callable = hub_guard.same_user_peer):
        self.port, self._target, self._refusal, self._peer_check = port, target, refusal, peer_check
        self._sock: Optional[socket.socket] = None

    def listen(self) -> bool:
        if self._sock is not None:
            return True
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", self.port))
            s.listen(128)
        except OSError:
            s.close()
            return False
        self._sock = s
        threading.Thread(target=self._accept, args=(s,), daemon=True).start()
        return True

    def _accept(self, s: socket.socket) -> None:
        while True:
            try:
                c, addr = s.accept()
            except OSError:
                return
            threading.Thread(target=self._one, args=(c, addr), daemon=True).start()

    def _one(self, c: socket.socket, addr: tuple) -> None:
        with c, contextlib.suppress(OSError):
            if not self._peer_check(addr, c.getsockname()):
                return
            target = self._target()
            up = None
            if target is not None:
                up = socket.socket(socket.AF_UNIX if isinstance(target, str) else socket.AF_INET, socket.SOCK_STREAM)
                try:
                    up.connect(target if isinstance(target, str) else ("127.0.0.1", target))
                except OSError:
                    up.close()
                    up = None
            if up is None:
                return self._refuse(c)
            with up:
                _pump(c, up)

    def _refuse(self, c: socket.socket) -> None:
        if not self._refusal:
            return
        c.settimeout(5)
        c.recv(65536)
        body = json.dumps({"error": {"message": self._refusal, "type": "server_error", "code": "gateway_not_running"}}).encode()
        c.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)

    def close(self) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.shutdown(socket.SHUT_RDWR)        # wakes the thread waiting in accept
            self._sock.close()
            self._sock = None


class GatewayRoute:
    """Where the gateway is now. It can start, stop or move while people are connected."""

    def __init__(self, own_port: int):
        self._own_port, self._link, self._lock = own_port, None, threading.Lock()

    def __call__(self) -> Optional[Target]:
        g = share.gateway_state()
        if not g:
            return None
        if g["here"]:
            return g["port"] if g["port"] != self._own_port else None
        node = g["node"].split(".")[0]
        with self._lock:
            if self._link is None or (self._link.node, self._link.port) != (node, g["port"]):
                self.close()
                self._link = Link(node, g["port"])
            link = self._link
        return link.path if link.up() else None

    def close(self) -> None:
        if self._link is not None:
            self._link.close()
            self._link = None


# ---- finding or starting the dashboard ----

class Found:
    def __init__(self, where: dict, info: dict, link: Optional[Link]):
        self.node, self.port, self.info, self.link = where["node"], where["port"], info, link

    @property
    def here(self) -> bool:
        return self.link is None

    def target(self) -> Optional[Target]:
        if self.link is None:
            return self.port
        return self.link.path if self.link.up() else None

    def ping(self) -> Optional[dict]:
        t = self.target()
        return None if t is None else ping(t, keep=True)

    def stop(self) -> bool:
        t = self.target()
        return t is not None and bool(_request(t, "POST", "/api/logout"))

    def close(self) -> None:
        if self.link is not None:
            self.link.close()


def find() -> Optional[Found]:
    """The dashboard of this run folder, when it answers."""
    d = saved()
    if not d:
        return None
    link = None if d["node"] == this_node() else Link(d["node"], d["port"])
    if link is not None and not link.up():
        link.close()
        print(f"The dashboard was started on {d['node']}, which cannot be reached from {this_node()} (see {_file('log')}).", flush=True)
        return None
    info = ping(link.path if link else d["port"])
    if info and info.get("folder") == folder():
        return Found(d, info, link)
    if link is not None:
        link.close()
    return None


@contextlib.contextmanager
def _starting():
    """Only one session looks for the dashboard and starts it at a time, across the login nodes."""
    lock = _file("starting")
    lock.parent.mkdir(parents=True, exist_ok=True)
    mine = f"{this_node()} {os.getpid()}"
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, mine.encode())
            os.close(fd)
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > LOCK_STALE:          # its session was killed
                    lock.unlink()
                    continue
            time.sleep(0.5)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            if lock.read_text() == mine:
                lock.unlink()


def _wait_until_up(proc, log: Path, offset: int) -> Found:
    end = time.monotonic() + START_WAIT
    while time.monotonic() < end:
        d = saved()
        if d and d["pid"] == proc.pid and d["node"] == this_node():
            info = ping(d["port"])
            if info:
                return Found(d, info, None)
        if proc.poll() is not None:
            break
        time.sleep(0.3)
    with contextlib.suppress(OSError):
        proc.terminate()
    tail = ""
    with contextlib.suppress(OSError), open(log, errors="replace") as f:
        f.seek(offset)
        tail = "\n".join(f.read().strip().splitlines()[-4:])
    raise JoinError(f"the dashboard did not start. {log} says:\n{tail}")


def find_or_start(command: list) -> tuple[Found, bool]:
    """(the dashboard, whether it was started now)."""
    with _starting():
        d = find()
        if d and (in_use(d.info) or d.info.get("stamp") == stamp()):
            return d, False
        if d:                                                                # an older version that nobody uses
            d.stop()
            gone = time.monotonic() + 15
            while time.monotonic() < gone and d.ping():
                time.sleep(0.3)
            d.close()
        log = _file("log")
        with open(log, "a") as f:
            offset = f.tell()
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        return _wait_until_up(proc, log, offset), True


# ---- the session ----

def _end(*_):
    raise SystemExit(0)


def session(command: list, port: int, api_port: Optional[int], laptop_port: int, may_listen: Callable[[int], bool]) -> None:
    """Runs until Ctrl-C, until the terminal closes, or until the dashboard is stopped. ``may_listen(port)`` says whether the port, when it
    is not free, is held by another session of this account."""
    for s in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(s, _end)                       # so that the links are closed when the ssh connection drops
    found = page = api = route = None
    print("Opening the ExaAI dashboard; this can take half a minute ...", flush=True)
    try:
        found, started = find_or_start(command)
        if not (found.here and found.port == port):
            page = Relay(port, found.target)
            if not page.listen() and (ping(port) or {}).get("folder") != folder():
                raise JoinError(f"port {port} of {this_node()} is used by another program, or by the dashboard of another run folder")
        print(f"{'Started the' if started else 'Joined the running'} ExaAI dashboard on {found.node}. Open http://localhost:{laptop_port} in a browser.")
        if api_port:
            route = GatewayRoute(api_port)
            api = Relay(api_port, route, "The gateway is not running. Start it on the dashboard, under API access.")
            if api.listen() or may_listen(api_port):
                print(f"Programs on your laptop can use shared models at {'https' if (share.gateway_state() or {}).get('tls') else 'http'}://localhost:{share.GATEWAY_PORT}/v1 while the gateway is running.")
            else:
                print(f"Shared models cannot be reached from your laptop now: port {api_port} of {this_node()} is used by another program.")
        print("Ctrl-C disconnects you. The dashboard stays open for others, and stops after 30 minutes without use.", flush=True)
        _stay(found, page, api)
    except KeyboardInterrupt:
        print("\nDisconnected. Your jobs keep running.")
    finally:
        for x in (page, api, route, found):
            if x is not None:
                x.close()


def _stay(found: Found, page: Optional[Relay], api: Optional[Relay], pause: float = 2.0, ping_every: float = PING) -> None:
    missed, last = 0, time.monotonic()
    while missed < 3:
        time.sleep(pause)
        for r in (page, api):
            if r is not None:
                r.listen()
        if missed or time.monotonic() - last >= ping_every:
            last = time.monotonic()
            missed = 0 if found.ping() else missed + 1
    print("The dashboard was stopped. Your jobs keep running; run the same command to open it again.", flush=True)
