"""Who may use a shared model, and which chat servers answer for it.

Everything is kept in one private folder (``~/.bhaskera/share``, or ``$BHASKERA_SHARE_DIR``):

* ``users.json``: the people with access, their limits and their API keys. Only a hash of each key is stored.
* ``audit.jsonl``: every change to people and keys: when, by which login, what.
* ``last_used.json``: when each key was last used.
* ``gateway.json``: where the running gateway listens and which servers it sees, refreshed every few seconds.
* ``endpoints/<job>.json``: written by each chat server started with ``--share NAME``, removed when it stops. It holds a token that only this
  server and the gateway know.
* ``usage/<day>.jsonl``: one line per request: who, which model, how many tokens in and out. Questions and answers are not stored.
"""
from __future__ import annotations

import contextlib
import fcntl
import getpass
import gzip
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import signal
import socket
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import Iterator, Optional

KEY_PREFIX = "exa-"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")
LIMITS = {"rpm": 60, "concurrent": 4, "tpm": 0, "tokens_per_day": 0}      # for a new user; 0 means no limit
KEY_DAYS = 90                                                     # a new key stops working after this many days unless told otherwise
GRACE_HOURS = 24                                                  # how long the old key still works after a rotation
GATEWAY_HEADER = "X-Bhaskera-Gateway"
PROVE_HEADER = "X-Bhaskera-Prove"                                  # a random text; the chat server answers with proof(token, text)
STALE_S = 600                                                     # an endpoint file not refreshed for this long is ignored; long, because the clocks of two nodes can differ (health checks notice a dead server)
BEAT_S = 20
GATEWAY_PORT = 8443                 # unless another is chosen; also the API's port on a laptop
GATEWAY_STALE_S = 180
STOP_WAIT_S = 65                                                    # a file written on one node can take a while to show on another


class ShareError(Exception):
    pass


def folder() -> Path:
    return Path(os.environ.get("BHASKERA_SHARE_DIR") or os.path.expanduser("~/.bhaskera/share"))


def root() -> Path:
    d = folder()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = d.stat()
    if st.st_uid != os.getuid():
        raise ShareError(f"{d} belongs to another user")
    if st.st_mode & 0o077:
        os.chmod(d, 0o700)
    return d


def check_name(name: str, what: str = "name") -> str:
    if not NAME.match(name or ""):
        raise ShareError(f"{what}: use letters, digits and . _ @ - (at most 64), not {name!r}")
    return name


def _write(path: Path, text: str) -> None:
    """Replace a file in one step, readable by its owner only."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def _locked(d: Path) -> Iterator[None]:
    with open(d / ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# ---- people and keys ----

_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _checksum(text: str) -> str:
    n, out = zlib.crc32(text.encode()), ""
    for _ in range(6):
        n, d = divmod(n, 62)
        out = _BASE62[d] + out
    return out


def make_key() -> str:
    """``exa-``, 40 random characters (238 bits) and a 6-character checksum. The fixed shape lets secret scanners find a leaked key."""
    body = "".join(secrets.choice(_BASE62) for _ in range(40))
    return KEY_PREFIX + body + _checksum(body)


def well_formed(key: str) -> bool:
    body = key[len(KEY_PREFIX):]
    return key.startswith(KEY_PREFIX) and len(body) == 46 and body.isascii() and body.isalnum() and _checksum(body[:40]) == body[40:]


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()           # a plain hash is enough: 238 random bits cannot be guessed


def load_users() -> dict:
    path = root() / "users.json"
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except ValueError as e:
        raise ShareError(f"{path} is not readable: {e}")


def audit(action: str, **what) -> None:
    line = json.dumps({"t": round(time.time(), 1), "by": getpass.getuser(), "action": action, **what})
    with open(root() / "audit.jsonl", "a") as f:
        f.write(line + "\n")


def read_audit(last: int = 50) -> list[dict]:
    out = []
    with contextlib.suppress(FileNotFoundError):
        for line in (root() / "audit.jsonl").read_text().splitlines()[-last:]:
            with contextlib.suppress(ValueError):
                out.append(json.loads(line))
    return out


@contextlib.contextmanager
def _edit_users(action: str, **what) -> Iterator[dict]:
    """Change users.json. The change is written to the audit log first, so none goes unrecorded."""
    d = root()
    with _locked(d):
        users = load_users()
        yield users
        audit(action, **{k: v for k, v in what.items() if v is not None})
        _write(d / "users.json", json.dumps(users, indent=1, sort_keys=True))


def _models(models) -> list[str]:
    names = sorted({check_name(m, "model") for m in models or []})
    return [] if "all" in names else names


def _networks(nets) -> list[str]:
    try:
        return [str(ipaddress.ip_network(n, strict=False)) for n in nets or []]
    except ValueError as e:
        raise ShareError(str(e))


def _until(t: Optional[float]) -> str:
    return time.strftime("%d %b %Y", time.localtime(t)) if t else "never"


def _expiry(days: Optional[float]) -> Optional[float]:
    days = KEY_DAYS if days is None else float(days)
    if days < 0:
        raise ShareError("days cannot be negative")
    return time.time() + 86400 * days if days else None


def _settings(user: dict, changes: dict) -> None:
    for k, v in changes.items():
        if v is None:
            continue
        if k in LIMITS:
            if int(v) < 0:
                raise ShareError(f"{k} cannot be negative")
            user[k] = int(v)
        elif k == "models":
            user["models"] = _models(v)
        elif k == "enabled":
            user["enabled"] = bool(v)
        else:
            raise ShareError(f"unknown setting {k}")


def _known(users: dict, name: str) -> dict:
    if name not in users:
        raise ShareError(f"no user named {name}")
    return users[name]


def _find_key(users: dict, key_id: str) -> tuple[str, dict]:
    for name, u in users.items():
        if key_id in u["keys"]:
            return name, u["keys"][key_id]
    raise ShareError(f"no key with the id {key_id}; see `bhaskera-gateway keys list`")


def _new_key(user: dict, key_id: str, label: str, expires: Optional[float], models: list, networks: list) -> str:
    key = make_key()
    user["keys"][key_id] = {"label": label, "hash": key_hash(key), "hint": f"{key[:8]}...{key[-4:]}", "created": time.time(),
                            "expires": expires, "revoked": None, "models": models, "networks": networks}
    return key


def _key_id() -> str:
    return "key_" + secrets.token_hex(5)


def add_user(name: str, **settings) -> None:
    check_name(name)
    with _edit_users("user added", user=name, **settings) as users:
        if name in users:
            raise ShareError(f"{name} already has access")
        user = {"created": time.time(), "enabled": True, "models": [], "keys": {}, **LIMITS}
        _settings(user, settings)
        users[name] = user


def change_user(name: str, **settings) -> bool:
    """Whether anything was different."""
    before = _known(load_users(), name)
    settings = {k: v for k, v in settings.items() if v is not None and before.get(k) != (_models(v) if k == "models" else v)}
    if not settings:
        return False
    with _edit_users("user changed", user=name, **settings) as users:
        _settings(_known(users, name), settings)
    return True


def remove_user(name: str) -> int:
    """How many working keys end with it."""
    with _edit_users("user removed", user=name) as users:
        working = sum(not key_state(k) for k in _known(users, name)["keys"].values())
        del users[name]
    return working


def create_key(name: str, label: str = "default", days: Optional[float] = None, models=None, networks=None) -> tuple[str, str]:
    """(key id, key). The key itself is returned only here and cannot be read back."""
    check_name(label, "label")
    key_id, models, networks, expires = _key_id(), _models(models), _networks(networks), _expiry(days)
    with _edit_users("key created", user=name, key=key_id, label=label, expires=_until(expires), models=models or None, networks=networks or None) as users:
        user = _known(users, name)
        if any(k["label"] == label and not key_state(k) for k in user["keys"].values()):
            raise ShareError(f"{name} already has a working key called {label}; rotate that one, or choose another label")
        key = _new_key(user, key_id, label, expires, models, networks)
    return key_id, key


def rotate_key(key_id: str, grace_hours: float = GRACE_HOURS, days: Optional[float] = None) -> tuple[str, str]:
    """A new key with the same label, permissions and length of life (or ``days``). The old one works for ``grace_hours`` more, so that programs can change over."""
    if grace_hours < 0:
        raise ShareError("the overlap cannot be negative")
    new_id, (name, k) = _key_id(), _find_key(load_users(), key_id)
    if days is None:
        days = (k["expires"] - k["created"]) / 86400 if k["expires"] else 0
    expires = _expiry(days)
    with _edit_users("key rotated", user=name, key=key_id, new_key=new_id, expires=_until(expires), grace_hours=grace_hours) as users:
        name, old = _find_key(users, key_id)
        if key_state(old):
            raise ShareError(f"{key_id} is {key_state(old)}; create a new key instead")
        if old.get("replaced_by"):
            raise ShareError(f"{key_id} was already replaced by {old['replaced_by']}")
        key = _new_key(users[name], new_id, old["label"], expires, old["models"], old["networks"])
        old["replaced_by"] = new_id
        until = time.time() + 3600 * grace_hours
        old["expires"] = min(old["expires"] or until, until)
    return new_id, key


def revoke_key(key_id: str) -> None:
    with _edit_users("key revoked", user=_find_key(load_users(), key_id)[0], key=key_id) as users:
        _, k = _find_key(users, key_id)
        k["revoked"] = k["revoked"] or time.time()


def key_state(k: dict, now: Optional[float] = None) -> str:
    """Why a key does not work, or an empty text when it does."""
    if k["revoked"]:
        return "revoked"
    return "expired" if k["expires"] and (time.time() if now is None else now) >= k["expires"] else ""


def last_used() -> dict:
    try:
        return json.loads((root() / "last_used.json").read_text())
    except (OSError, ValueError):
        return {}


def save_last_used(times: dict) -> None:
    _write(root() / "last_used.json", json.dumps({**last_used(), **times}))


# ---- chat servers ----

def proof(token: str, text: str) -> str:
    """Shows that a chat server knows its token without sending it: another program can have taken the port of a server that was killed."""
    return hmac.new(token.encode(), b"chat server " + text.encode(), hashlib.sha256).hexdigest()


class Announcement:
    """Tells the gateway about this chat server, for as long as it runs."""

    def __init__(self, share: str, host: str, port: int, info: dict, token: str = ""):
        self.path = root() / "endpoints" / f"{os.environ.get('SLURM_JOB_ID') or f'{host}-{port}'}.json"
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        end = os.environ.get("SLURM_JOB_END_TIME", "")
        self.record = {"id": self.path.stem, "token": token, "media": len(info.get("modalities") or []) > 1, "share": share, "host": host, "port": port, "model": info.get("model"), "adapter": info.get("adapter"),
                       "engine": info.get("engine", "transformers"), "context": info.get("context"), "answer": info.get("answer"), "copies": info.get("copies") or 1, "started": time.time(), "ends": float(end) if end.isdigit() else None}
        self._stop = threading.Event()

    def _beat(self) -> None:
        while True:
            with contextlib.suppress(OSError):                 # a full or slow disk: the next beat tries again
                _write(self.path, json.dumps({**self.record, "seen": time.time()}))
            if self._stop.wait(BEAT_S):
                return

    def start(self) -> "Announcement":
        for old in self.path.parent.glob("*.json"):            # left by jobs that were cancelled or crashed
            with contextlib.suppress(OSError):
                if time.time() - old.stat().st_mtime > 86400:
                    old.unlink()
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        with contextlib.suppress(OSError):
            self.path.unlink()


def endpoints(now: Optional[float] = None) -> list[dict]:
    now = time.time() if now is None else now
    out = []
    for p in sorted((root() / "endpoints").glob("*.json")):
        try:
            e = json.loads(p.read_text())
            if now - e["seen"] <= STALE_S and e["share"] and e["host"] and int(e["port"]):
                out.append(e)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


# ---- the gateway ----

def _runs_here(pid: int) -> bool:
    """Whether this process is a gateway on this machine (a process number can be used again by something else)."""
    try:
        return b"launcher.gateway" in (args := Path(f"/proc/{int(pid)}/cmdline").read_bytes()) or b"bhaskera-gateway" in args
    except (OSError, ValueError):
        return False


def save_gateway(record: dict) -> None:
    _write(root() / "gateway.json", json.dumps({**record, "seen": time.time()}))


def claim_gateway(record: dict) -> None:
    """Write down that this gateway runs, unless another one does. Two would each allow the full limits."""
    d = root()
    with _locked(d):
        g = gateway_state()
        if g and (g["pid"], g["node"]) != (record["pid"], record["node"]):
            raise ShareError(f"a gateway already runs on {g['node']}, port {g['port']} (process {g['pid']}); stop it first, because the limits are counted in one place")
        save_gateway({**record, "servers": []})


def gateway_state(now: Optional[float] = None) -> Optional[dict]:
    """The running gateway, or None. ``here`` says it runs on this machine, ``stops`` that it can be asked to stop from another one."""
    try:
        g = json.loads((folder() / "gateway.json").read_text())
        g["here"] = g["node"] == socket.gethostname()
        alive = _runs_here(g["pid"]) if g["here"] else (time.time() if now is None else now) - g["seen"] < GATEWAY_STALE_S
        return g if alive else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _stop_file() -> Path:
    return root() / "gateway-stop.json"


def stop_asked(record: dict) -> bool:
    """Whether someone asked this gateway, and not an earlier one, to stop."""
    try:
        asked = json.loads(_stop_file().read_text())
        return all(asked[k] == record[k] for k in ("pid", "node", "started"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def stop_gateway() -> str:
    """Stop the running gateway, on this login node or another. Returns the node it ran on."""
    g = gateway_state()
    if not g:
        raise ShareError("the gateway is not running")
    if g["here"]:
        os.kill(g["pid"], signal.SIGTERM)                      # gateway_state has checked that this process is the gateway
    elif g.get("stops"):
        _write(_stop_file(), json.dumps({k: g[k] for k in ("pid", "node", "started")}))
    else:
        raise ShareError(f"this gateway was started by an older ExaAI and can only be stopped on {g['node']}: kill {g['pid']}")
    end = time.monotonic() + (25 if g["here"] else STOP_WAIT_S)          # answers in progress are finished first
    while time.monotonic() < end:
        now = gateway_state()
        if not now or now["pid"] != g["pid"] or now["node"] != g["node"]:
            return g["node"]
        time.sleep(0.2)
    raise ShareError(f"the gateway on {g['node']} has not stopped yet; look again in a minute")


def forget_gateway(pid: int) -> None:
    with contextlib.suppress(OSError, ValueError, KeyError):
        if json.loads((root() / "gateway.json").read_text())["pid"] == pid:
            _stop_file().unlink(missing_ok=True)
            (root() / "gateway.json").unlink()


# ---- usage ----

def _day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def record_use(user: str, key: str, model: str, tokens_in: int, tokens_out: int, seconds: float, status: int, endpoint: str, request: str, now: Optional[float] = None,
               first: Optional[float] = None, code: str = "") -> None:
    """One line for one request: who, which model, how long and how it ended; never the question or the answer. ``first`` is the time to the first word."""
    _append({"request": request, "user": user, "key": key, "model": model, "in": tokens_in, "out": tokens_out,
             "s": round(seconds, 2), "status": status, "endpoint": endpoint, **({} if first is None else {"first": round(first, 3)}), **({"code": code} if code else {})}, now)


def record_refused(user: str, model: str, status: int, code: str, n: int = 1, now: Optional[float] = None) -> None:
    """``n`` requests that were over a limit. They reached no model, so they do not count as use."""
    _append({"request": "", "user": user, "model": model, "status": status, "code": code, "n": n}, now)


PLAIN_DAYS = 7                                                    # older day files are kept gzipped


def _append(record: dict, now: Optional[float]) -> None:
    now = time.time() if now is None else now
    d = root() / "usage"
    d.mkdir(mode=0o700, exist_ok=True)
    path = d / f"{_day(now)}.jsonl"
    new_day = not path.exists()
    with open(path, "a") as f:
        f.write(json.dumps({"t": round(now, 1), **record}) + "\n")
    if new_day:
        compress_old_days(d, now)


def compress_old_days(d: Path, now: float) -> list[str]:
    """Gzip the day files older than PLAIN_DAYS days. Nothing is lost: a day is read the same from its .gz.
    Returns the days compressed."""
    keep = _day(now - 86400 * PLAIN_DAYS)
    done = []
    for path in sorted(d.glob("????-??-??.jsonl")):
        day = path.name[:10]
        if day >= keep:
            continue
        gz, tmp = path.with_name(path.name + ".gz"), path.with_name(path.name + ".gz.tmp")
        try:
            with open(path, "rb") as src, gzip.open(tmp, "wb") as dst:
                dst.write(src.read())
            os.chmod(tmp, 0o600)
            os.replace(tmp, gz)
            path.unlink()
            done.append(day)
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink()
    return done


def day_file(day: str) -> Optional[Path]:
    """The usage file of a day: the plain one, or its gzipped copy once it is older than PLAIN_DAYS."""
    plain = folder() / "usage" / f"{day}.jsonl"
    for path in (plain, plain.with_name(plain.name + ".gz")):
        if path.exists():
            return path
    return None


def read_day_bytes(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


_READ: dict = {}                                                  # {file: (size, totals)}: a past day is read once


def _read_day(day: str) -> dict:
    """{user: {requests, in, out, tokens, errors}} of one day."""
    path = day_file(day)
    try:
        if path is None:
            return {}
        size = path.stat().st_size
        if _READ.get(path, (None,))[0] == size:
            return _READ[path][1]
        lines = read_day_bytes(path).decode("utf-8", "replace").splitlines()
    except (OSError, EOFError, zlib.error):
        return {}
    out: dict = {}
    for line in lines:
        try:
            r = json.loads(line)
            if "n" in r:                                       # over a limit: no use
                continue
            u = out.setdefault(r["user"], {"requests": 0, "in": 0, "out": 0, "tokens": 0, "errors": 0})
            u["requests"] += 1
            u["in"] += r["in"]
            u["out"] += r["out"]
            u["tokens"] += r["in"] + r["out"]
            u["errors"] += r["status"] >= 500
        except (ValueError, KeyError, TypeError):
            continue
    _READ[path] = (size, out)
    return out


def history(days: int = 30, now: Optional[float] = None) -> list[tuple[str, dict]]:
    """(day, totals per person) for the last ``days`` calendar days, oldest first."""
    now = time.time() if now is None else now
    return [(d, _read_day(d)) for d in (_day(now - 86400 * i) for i in reversed(range(days)))]


def usage(days: int = 1, now: Optional[float] = None) -> dict:
    """{user: {requests, in, out, tokens, errors}} over the last ``days`` calendar days."""
    out: dict = {}
    for _, people in history(days, now):
        for name, u in people.items():
            total = out.setdefault(name, dict.fromkeys(u, 0))
            for k, v in u.items():
                total[k] += v
    return out
