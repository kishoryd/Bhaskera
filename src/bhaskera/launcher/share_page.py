"""What the dashboard's API access page shows and does. The rules themselves are in share.py; ``bhaskera-gateway`` does the same from a terminal."""
from __future__ import annotations

import contextlib
import socket
import subprocess
import sys
import time

from . import share
from .share import ShareError

HISTORY_DAYS = 30


def state() -> dict:
    if not share.folder().is_dir():                            # sharing was never used: looking at the page creates nothing
        return {"used": False, "gateway": None, "people": [], "models": [], "days": [], "changes": [], "defaults": defaults()}
    now, seen, gateway, history = time.time(), share.last_used(), share.gateway_state(), share.history(HISTORY_DAYS)
    today, month = history[-1][1], share.usage(HISTORY_DAYS)
    people = []
    for name, u in sorted(share.load_users().items()):
        keys = [{"id": i, "state": share.key_state(k, now), "used": seen.get(i), **{f: k[f] for f in ("label", "hint", "created", "expires", "models", "networks")}}
                for i, k in sorted(u["keys"].items(), key=lambda x: -x[1]["created"])]
        people.append({"name": name, "enabled": u["enabled"], "models": u["models"], "limits": {k: u[k] for k in share.LIMITS}, "keys": keys,
                       "today": today.get(name, {}), "month": month.get(name, {})})
    status = {s["id"]: s for s in (gateway or {}).get("servers", [])}
    models: dict = {}
    for e in share.endpoints(now):
        m = models.setdefault(e["share"], {"name": e["share"], "servers": [], "context": None})
        s = status.get(e["id"], {})
        m["servers"].append({"job": e["id"], "model": e.get("model"), "adapter": e.get("adapter"), "engine": e.get("engine"), "context": e.get("context"),
                             "node": e["host"], "ends": e.get("ends"), "up": s.get("up"), "active": s.get("active", 0)})
    for m in models.values():
        lengths = [s["context"] for s in m["servers"]]
        m["context"] = min(lengths) if all(lengths) else None
        m["mixed"] = len({(s["model"], s["adapter"]) for s in m["servers"]}) > 1      # people would get answers of different models under one name
    if gateway:
        gateway = {k: gateway.get(k) for k in ("node", "host", "port", "tls", "started", "here", "stops")}
        gateway["private"] = gateway["host"] in ("127.0.0.1", "localhost")
    days = [{"day": d, "requests": sum(u["requests"] for u in p.values()), "in": sum(u["in"] for u in p.values()), "out": sum(u["out"] for u in p.values()),
             "errors": sum(u["errors"] for u in p.values())} for d, p in history]
    return {"used": True, "gateway": gateway, "people": people, "models": sorted(models.values(), key=lambda m: m["name"]), "days": days,
            "changes": share.read_audit(100)[::-1], "defaults": defaults()}


def defaults() -> dict:
    return {**share.LIMITS, "days": share.KEY_DAYS, "grace_hours": share.GRACE_HOURS}


def _number(form: dict, name: str, whole: bool = True):
    v = form.get(name)
    if v in (None, ""):
        return None
    try:
        return int(v) if whole else float(v)
    except (TypeError, ValueError):
        raise ShareError(f"{name.replace('_', ' ')} must be a number")


def _names(form: dict, name: str):
    v = form.get(name)
    if v is None:
        return None
    if not isinstance(v, list) or len(v) > 200 or not all(isinstance(x, str) for x in v):
        raise ShareError(f"{name} must be a list")
    return v


def _text(form: dict, name: str, default: str = "") -> str:
    v = form.get(name) or default
    if not isinstance(v, str):
        raise ShareError(f"{name} must be text")
    return v


def _limits(form: dict) -> dict:
    return {"models": _names(form, "models"), **{k: _number(form, k) for k in share.LIMITS}}


def _free_port() -> int:
    """The usual port, or the next free one: on a login node other people run gateways too. The dashboard's tunnel follows."""
    for port in range(share.GATEWAY_PORT, share.GATEWAY_PORT + 100):
        with socket.socket() as s, contextlib.suppress(OSError):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
            return port
    raise ShareError("no free port found; start the gateway in a terminal with bhaskera-gateway run --port <number>")


def start_gateway(port: int = 0) -> dict:
    """A gateway that only this machine can reach. Opening it to others needs a certificate, so that is done from a terminal."""
    port = port or _free_port()
    if not 1024 <= port <= 65535:
        raise ShareError("the port is a number from 1024 to 65535")
    if share.gateway_state():
        raise ShareError("the gateway is already running")
    log = share.root() / "gateway.log"
    with open(log, "a") as f:
        start = f.tell()
        proc = subprocess.Popen([sys.executable, "-m", "bhaskera.launcher.gateway", "run", "--port", str(port)], stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                                start_new_session=True)       # it goes on when the dashboard is closed
    end = time.monotonic() + 20
    while time.monotonic() < end:
        if proc.poll() is not None:
            with open(log, errors="replace") as f:
                f.seek(start)
                lines = f.read().strip().splitlines()
            raise ShareError("the gateway did not start: " + (lines[-1] if lines else f"see {log}")[:300])
        g = share.gateway_state()
        if g and g["pid"] == proc.pid:
            return {"ok": True}
        time.sleep(0.2)
    raise ShareError(f"the gateway is slow to start; see {log}")


def stop_gateway() -> dict:
    share.stop_gateway()
    return {"ok": True}


def act(form: dict) -> dict:
    """One change. A new key is in the answer once, under ``key``."""
    action, name, key = form.get("action"), _text(form, "name"), _text(form, "key")
    if action == "add":
        label, days = _text(form, "label", "default"), _number(form, "days", whole=False)
        share.check_name(label, "label")
        share._expiry(days)
        share.add_user(name, **_limits(form))
        key_id, secret = share.create_key(name, label, days)
        return {"ok": True, "id": key_id, "key": secret}
    if action == "limits":
        share.change_user(name, **_limits(form))
    elif action in ("on", "off"):
        share.change_user(name, enabled=action == "on")
    elif action == "remove":
        share.remove_user(name)
    elif action == "key":
        key_id, secret = share.create_key(name, _text(form, "label", "default"), _number(form, "days", whole=False), _names(form, "models"), _names(form, "networks"))
        return {"ok": True, "id": key_id, "key": secret}
    elif action == "rotate":
        hours = _number(form, "grace_hours", whole=False)
        key_id, secret = share.rotate_key(key, share.GRACE_HOURS if hours is None else hours, _number(form, "days", whole=False))
        return {"ok": True, "id": key_id, "key": secret}
    elif action == "revoke":
        share.revoke_key(key)
    elif action == "start":
        return start_gateway(_number(form, "port") or 0)
    elif action == "stop":
        return stop_gateway()
    else:
        raise ShareError("unknown action")
    return {"ok": True}
