"""How the shared models are doing: speed, load, failures and the last requests, from the gateway's request records (share.record_use).

The dashboard's Monitoring page and ``bhaskera-gateway monitor`` show the same numbers. A record says who asked which model, when, how long
it took and how it ended. It never holds the question or the answer.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Iterator, Optional

from . import share

SLOT = 60                                     # records are added up in slots of one minute
PERIODS = {"live": (900, 60), "hour": (3600, 300), "day": (86400, 3600), "week": (7 * 86400, 6 * 3600), "month": (30 * 86400, 86400)}       # length and width of one bar, in seconds
LAST = 200                                    # requests in the list
TAIL = 1 << 20                                # bytes read from the end of a day's file for the list
STEP = 1.05                                   # times are kept in classes 5 % apart, enough for a median and a 95th percentile
KEY_SOON_DAYS, SERVER_SOON_S, CACHE_FULL = 7, 3600, 0.95
FAILING_SHARE, FAILING_LEAST = 0.05, 20       # a warning needs this share of failures among at least this many requests

REASONS = {
    "requests_per_minute_exceeded": "Limit of requests a minute", "tokens_per_minute_exceeded": "Limit of tokens a minute", "daily_tokens_exceeded": "Limit of tokens a day",
    "concurrent_requests_exceeded": "Limit of requests at the same time", "overloaded": "All chat servers were busy", "model_not_running": "The model was not running",
    "server_stopped": "The chat server stopped", "server_error": "The model could not answer", "timeout": "The answer took too long", "bad_request": "The request was not valid",
}


def _outcome(status: int) -> str:
    """ok, left (the caller closed the connection), limited (over a limit), refused (a wrong request) or failed (our side)."""
    return "ok" if status < 400 else "left" if status == 499 else "limited" if status == 429 else "failed" if status >= 500 else "refused"


class _Cell:
    """What happened in one slot, for one person and one model."""

    def __init__(self) -> None:
        self.n = {"ok": 0, "left": 0, "limited": 0, "refused": 0, "failed": 0}
        self.tokens_in = self.tokens_out = 0
        self.first: dict = {}
        self.total: dict = {}
        self.tpot: dict = {}                  # time per answer token after the first one
        self.reasons: dict = {}

    def add(self, r: dict) -> None:
        status, count = int(r["status"]), int(r.get("n", 1))
        kind = _outcome(status)
        self.n[kind] += count
        self.tokens_in += int(r.get("in", 0))
        self.tokens_out += int(r.get("out", 0))
        if kind == "ok":
            _class(self.total, r.get("s"))
            _class(self.first, r.get("first"))
            _class(self.tpot, _per_token(r))
        elif kind != "left":
            why = r.get("code") or str(status)
            self.reasons[why] = self.reasons.get(why, 0) + count

    def join(self, other: "_Cell") -> None:
        self.tokens_in += other.tokens_in
        self.tokens_out += other.tokens_out
        for mine, theirs in ((self.n, other.n), (self.first, other.first), (self.total, other.total), (self.tpot, other.tpot),
                             (self.reasons, other.reasons)):
            for k, v in theirs.items():
                mine[k] = mine.get(k, 0) + v

    def show(self) -> dict:
        asked = sum(self.n.values())
        return {"requests": asked, **self.n, "in": self.tokens_in, "out": self.tokens_out, "failed_share": round(self.n["failed"] / asked, 4) if asked else 0,
                "first_typical": _percentile(self.first, 0.5), "first_slow": _percentile(self.first, 0.95),
                "first_p99": _percentile(self.first, 0.99),
                "total_typical": _percentile(self.total, 0.5), "total_slow": _percentile(self.total, 0.95),
                "total_p99": _percentile(self.total, 0.99),
                "tpot_typical": _percentile(self.tpot, 0.5), "tpot_slow": _percentile(self.tpot, 0.95),
                "tpot_p99": _percentile(self.tpot, 0.99)}


def _per_token(r: dict) -> Optional[float]:
    """Seconds per answer token after the first (TPOT), or None when the request does not tell."""
    out, total, first = int(r.get("out") or 0), r.get("s"), r.get("first")
    if out < 2 or total is None or first is None or total < first:
        return None
    return (float(total) - float(first)) / (out - 1)


def _class(classes: dict, seconds) -> None:
    if seconds is not None:
        k = round(math.log(max(0.001, float(seconds)), STEP))
        classes[k] = classes.get(k, 0) + 1


def _percentile(classes: dict, share_of_all: float) -> Optional[float]:
    left = math.ceil(sum(classes.values()) * share_of_all)
    for k in sorted(classes):
        left -= classes[k]
        if left <= 0:
            return float(f"{STEP ** k:.3g}")
    return None


_DAYS: dict = {}                              # {file: [bytes read, {(slot, person, model): _Cell}]}
_LOCK = threading.Lock()


def _file(day: str) -> Path:
    return share.day_file(day) or share.folder() / "usage" / f"{day}.jsonl"


def _day_cells(day: str) -> dict:
    """The slots of one day. Only what was written since the last look is read."""
    path = _file(day)
    try:
        size = path.stat().st_size
    except OSError:
        return {}
    known = _DAYS.get(path)
    if known is None or size < known[0]:
        known = _DAYS[path] = [0, {}]
    if size > known[0] and path.suffix == ".gz":
        try:
            lines = share.read_day_bytes(path).splitlines()
        except (OSError, EOFError, ValueError):
            return known[1]
        for line in lines:
            with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):
                r = json.loads(line)
                known[1].setdefault((int(r["t"] // SLOT), r["user"], r["model"]), _Cell()).add(r)
        known[0] = size
    elif size > known[0]:
        with open(path, "rb") as f:
            f.seek(known[0])
            for line in f:
                if not line.endswith(b"\n"):                   # still being written: next time
                    break
                known[0] += len(line)
                try:
                    r = json.loads(line)
                    known[1].setdefault((int(r["t"] // SLOT), r["user"], r["model"]), _Cell()).add(r)
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
    return known[1]


def _days(since: float, now: float) -> list[str]:
    out, t = [share._day(now)], now
    while share._day(t) > share._day(since):
        t -= 43200                                             # half a day at a time: a day is never skipped when the clocks change
        if share._day(t) != out[-1]:
            out.append(share._day(t))
    return out


def _matches(user: str, model: str, want_user: str, want_model: str) -> bool:
    return want_user in ("", user) and want_model in ("", model)


def _last_requests(days: list[str], since: float, user: str, model: str, last: int) -> list[dict]:
    """The newest requests first, from the end of the files."""
    out: list = []
    for day in days:
        try:
            path = _file(day)
            if path.suffix == ".gz":
                lines = share.read_day_bytes(path).splitlines()
            else:
                with open(path, "rb") as f:
                    size = f.seek(0, os.SEEK_END)
                    f.seek(max(0, size - TAIL))
                    lines = f.read().splitlines()[1 if size > TAIL else 0:]
        except (OSError, EOFError, ValueError):
            continue
        for line in reversed(lines):
            try:
                r = json.loads(line)
                if r["t"] < since:
                    return out
                if _matches(r["user"], r["model"], user, model):
                    status, code = int(r["status"]), r.get("code", "")
                    out.append({"t": r["t"], "user": r["user"], "model": r["model"], "in": r.get("in", 0), "out": r.get("out", 0), "s": r.get("s"), "first": r.get("first"),
                                "status": status, "outcome": _outcome(status), "why": REASONS.get(code, code), "n": r.get("n", 1), "request": r.get("request", ""), "job": r.get("endpoint", "")})
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if len(out) >= last:
                return out
    return out


def _servers(now: float) -> list[dict]:
    """The chat servers as the gateway last saw them."""
    seen = {s["id"]: s for s in (share.gateway_state(now) or {}).get("servers", [])}
    out = []
    for e in share.endpoints(now):
        s = seen.get(e["id"], {})
        out.append({"share": e["share"], "job": e["id"], "model": e.get("model"), "node": e["host"], "ends": e.get("ends"), "up": s.get("up"), "active": s.get("active", 0),
                    **{k: (s.get("load") or {}).get(k) for k in ("running", "waiting", "cache")}})
    return sorted(out, key=lambda s: (s["share"], s["job"]))


def _warnings(now: float, servers: list[dict], recent: dict) -> Iterator[dict]:
    """What needs a person to act, the most urgent first. ``recent`` holds the last quarter of an hour, by model."""
    if servers and not share.gateway_state(now):
        yield {"level": "bad", "text": "The gateway is stopped, so API keys do not work", "go": "access"}
    for s in servers:
        if s["up"] is False:
            yield {"level": "bad", "text": f"{s['share']}: the chat server of job {s['job']} does not answer", "job": s["job"]}
    for model, cell in sorted(recent.items()):
        asked = sum(cell.n.values())
        if asked >= FAILING_LEAST and cell.n["failed"] / asked > FAILING_SHARE:
            yield {"level": "bad", "text": f"{model}: {cell.n['failed']} of {asked} requests failed in the last 15 minutes"}
    for name in sorted({s["share"] for s in servers}):
        ends = [s["ends"] for s in servers if s["share"] == name]
        if all(ends) and max(ends) - now < SERVER_SOON_S:
            yield {"level": "warn", "text": f"{name} stops in {max(1, round((max(ends) - now) / 60))} minutes, when its job ends"}
    for s in servers:
        if (s["cache"] or 0) >= CACHE_FULL and s["waiting"]:
            yield {"level": "warn", "text": f"{s['share']}: the GPU cache of job {s['job']} is full and {s['waiting']} requests wait. Another server would help."}
    for name, u in sorted(share.load_users().items()):
        for k in u["keys"].values():
            left = (k["expires"] or 0) - now
            if u["enabled"] and k["expires"] and not share.key_state(k, now) and left < KEY_SOON_DAYS * 86400:
                yield {"level": "warn", "text": f"The key “{k['label']}” of {name} expires in " + (f"{math.ceil(left / 86400)} days" if left > 86400 else f"{max(1, round(left / 3600))} hours"),
                       "person": name}


def _bar(start: float, width: int, cell: _Cell, who: set) -> dict:
    """One bar of the charts: the cell's numbers, how many people asked, and answer tokens a second."""
    return {"t": start, **cell.show(), "users": len(who), "tok_s": round(cell.tokens_out / width, 1)}


PAGE_REUSE_S = 5.0                     # the page asks every 8 s: one answer serves everybody who asks within this time
_page_lock = threading.Lock()
_page: dict = {}                       # (folder, period, user, model) -> [made at, answer or None, lock held while it is made]


def page_report(period: str = "day", user: str = "", model: str = "", clock=time.monotonic) -> dict:
    """``report`` for the dashboard. Everybody who asks for the same view within PAGE_REUSE_S seconds gets the same answer, and when
    many ask at once only the first works it out: a month of traffic takes a second or more, and the page server is one process."""
    key = (str(share.folder()), period, user, model)
    with _page_lock:
        slot = _page.setdefault(key, [0.0, None, threading.Lock()])
    with slot[2]:                                          # the others wait here for the first one's answer
        if slot[1] is None or clock() - slot[0] >= PAGE_REUSE_S:
            slot[1], slot[0] = report(period, user, model), clock()
        answer = slot[1]
    with _page_lock:                                       # forget views nobody asked for in a while
        for k in [k for k, v in _page.items() if k != key and clock() - v[0] > 10 * PAGE_REUSE_S and not v[2].locked()]:
            del _page[k]
    return answer


def report(period: str = "day", user: str = "", model: str = "", last: int = LAST, now: Optional[float] = None) -> dict:
    if period not in PERIODS:
        raise share.ShareError(f"the period is one of {', '.join(PERIODS)}")
    now = time.time() if now is None else now
    if not share.folder().is_dir():
        return {"period": period, "used": False, "total": _Cell().show(), "bars": [], "models": [], "people": [], "reasons": [], "servers": [], "warnings": [], "requests": [],
                "names": {"people": [], "models": []}}
    length, width = PERIODS[period]
    shift = -time.localtime(now).tm_gmtoff % width                # bars begin at whole local hours and days
    end = (int(now - shift) // width + 1) * width + shift
    since = end - length
    bars, models, people, recent = [_Cell() for _ in range(length // width)], {}, {}, {}
    bar_people: list = [set() for _ in bars]                     # who asked something in each bar
    total, names = _Cell(), (set(), set())
    days = _days(since, now)
    with _LOCK:
        for day in days:
            for (slot, u, m), cell in _day_cells(day).items():
                t = slot * SLOT
                if t < since:
                    continue
                names[0].add(u)
                names[1].add(m)
                if t >= now - 900:
                    recent.setdefault(m, _Cell()).join(cell)
                if not _matches(u, m, user, model):
                    continue
                at = min(len(bars) - 1, int((t - since) // width))
                bar_people[at].add(u)
                for c in (total, bars[at], models.setdefault(m, _Cell()), people.setdefault(u, _Cell())):
                    c.join(cell)
    servers = _servers(now)
    warnings = list(_warnings(now, servers, recent))
    if model:
        servers = [s for s in servers if s["share"] == model]
    return {"period": period, "used": True, "width": width, "total": total.show(), "bars": [_bar(since + i * width, width, b, bar_people[i]) for i, b in enumerate(bars)],
            "models": [{"name": n, **c.show()} for n, c in sorted(models.items(), key=lambda x: -sum(x[1].n.values()))],
            "people": [{"name": n, **c.show()} for n, c in sorted(people.items(), key=lambda x: -sum(x[1].n.values()))],
            "reasons": [{"why": REASONS.get(k, k), "n": n} for k, n in sorted(total.reasons.items(), key=lambda x: -x[1])],
            "servers": servers, "warnings": warnings, "requests": _last_requests(days, since, user, model, last), "names": {"people": sorted(names[0]), "models": sorted(names[1])}}
