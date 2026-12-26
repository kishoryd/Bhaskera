"""One address for shared models: checks each person's API key and limits, and spreads requests over the running chat servers.

    bhaskera-gateway users add asha                    # prints a key once; it lasts 90 days
    ./submit.sh serve --run <run id> --engine vllm --share helpdesk
    bhaskera-gateway run --host 0.0.0.0 --port 8443 --cert cert.pem --key key.pem

The gateway speaks the OpenAI chat API. People use the share's name as the model. Start more chat servers with the same
``--share`` name to handle more people: new requests go to the least busy one, and one that stops answering is left out.
Run one gateway: the limits are counted in its memory.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hmac
import http.client
import http.server
import io
import ipaddress
import json
import math
import os
import resource
import secrets
import signal
import socket
import ssl
import sys
import threading
import time
import urllib.parse
from collections import deque
from typing import Optional

from . import asker, hub_guard, openai_api, scale, share

MAX_BODY = 64 * 1024 * 1024      # less than a chat server takes (serve.MAX_BODY), so that none refuses what the gateway let through
MAX_TEXT = 8 * 1024 * 1024       # while no shared model reads pictures, sound or video
MAX_PIECES = 500_000            # brackets and commas in a request: a small text of nothing else would fill the memory once it is read
MAX_CONNECTIONS = 1024          # more than the models answer at once, so that people wait in line instead of being refused
OTHER_FILES = 128               # files the gateway needs besides two for each connection
PER_ADDRESS = 128               # connections from one other machine, or from one other user of this one
LEAVING = 64                    # refused connections kept open for a moment, so that the refusal arrives
CROWDED = 256                   # connections before the gateway looks at who opens them
HEADERS_S = 20                  # a request's first lines must be here by then; also how long an unused connection stays open
SLOWEST = 256 * 1024            # bytes per second a large request must arrive with, after its first minute
FINISH_S = 15                   # answers in progress get this long when the gateway is stopped
PER_ENDPOINT = 128              # answers one copy of a model works on at a time; more wait in line
WAIT_S = 60                     # longest wait in line
DRAIN_S = 300                   # no new questions for a job that ends this soon
STOP_CHECK_S = 2
CHECK_S = 5
MISSING_CHECKS = 3              # a chat server that answers stays, even when its announcement cannot be read for a moment
READ_TIMEOUT_S = 600            # longest silence from a chat server
DEFAULT_ANSWER = 256            # answer tokens set aside for a request without max_tokens; the real number is counted at the end
WRONG_KEYS = 20                 # wrong keys from one address in a minute before it is told to slow down
LOG_LINES = 120                 # refusals written to the log in a minute


def room() -> int:
    """How many connections the gateway can hold. Each needs two open files, one to the person and one to the chat server, and many
    systems allow a program 1,024 unless it asks for more."""
    need = 2 * MAX_CONNECTIONS + OTHER_FILES
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < need:
        soft = need if hard == resource.RLIM_INFINITY else min(need, hard)
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    return MAX_CONNECTIONS if soft == resource.RLIM_INFINITY else max(1, min(MAX_CONNECTIONS, (soft - OTHER_FILES) // 2))


def _no_files(e: BaseException) -> bool:
    """The gateway itself, or this machine, has no open files left: that says nothing about the chat server."""
    return isinstance(e, OSError) and e.errno in (errno.EMFILE, errno.ENFILE)


def _say(what: str) -> None:
    """To the log. The terminal may be gone while the last answers are finished."""
    with contextlib.suppress(OSError, ValueError):
        print(what, flush=True)


class Refused(Exception):
    """An error answer in the shape of the OpenAI API: message, type and code."""

    def __init__(self, status: int, code: str, message: str, retry_after: Optional[float] = None, again: bool = True, note: str = ""):
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after
        self.again, self.note = again, note                    # whether asking the same again can help; a remark for the log

    def body(self) -> dict:
        kind = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}.get(self.status, "server_error" if self.status >= 500 else "invalid_request_error")
        return {"error": {"message": self.message, "type": kind, "param": None, "code": self.code}}


class _Use:
    """What one person has used in the last minute and today."""

    def __init__(self, today: int = 0):
        self.requests, self.tokens, self.today, self.active, self.reserved = deque(), deque(), today, 0, 0
        self.reading = 0

    def forget(self, now: float) -> None:
        while self.requests and now - self.requests[0] >= 60:
            self.requests.popleft()
        while self.tokens and now - self.tokens[0][0] >= 60:
            self.tokens.popleft()

    def minute(self) -> int:
        return sum(n for _, n in self.tokens) + self.reserved

    def wait(self, now: float, needed: int) -> float:
        """Seconds until ``needed`` tokens of the last minute are forgotten."""
        for t, n in self.tokens:
            needed -= n
            if needed <= 0:
                return 60 - (now - t)
        return 5                                               # they are set aside for answers in progress


class People:
    """API keys and limits. users.json is read again when it changes, so a key can be given or revoked while the gateway runs.
    Limits belong to the person, not to the key: more keys do not give more."""

    def __init__(self, clock=time.time, queue_s: float = WAIT_S):
        self._clock, self._lock = clock, threading.Lock()
        self._free = threading.Condition(self._lock)          # told when an answer ends, for requests waiting for a free place
        self.queue_s = queue_s
        self._stamp, self._by_key = None, {}
        self._day = share._day(clock())
        self._use = {u: _Use(v["tokens"]) for u, v in share.usage(1, clock()).items()}
        self._wrong: dict = {}
        self._seen: dict = {}
        self._lines: deque = deque(maxlen=LOG_LINES)
        self._trouble = ""
        self._over: dict = {}                                  # requests over a limit, written together so that a program that keeps asking cannot fill the disk

    def _reload(self) -> None:
        try:
            st = (share.root() / "users.json").stat()
            stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        except FileNotFoundError:
            stamp = ()
        except OSError:
            if self._stamp is None:
                raise
            return
        if stamp != self._stamp:
            try:
                users = share.load_users()
            except (OSError, share.ShareError) as e:
                if self._stamp is None:
                    raise
                if str(e) != self._trouble:                    # go on with the people known so far
                    self._trouble = str(e)
                    _say(f"cannot read the list of people: {e}")
                return
            self._trouble = ""
            self._by_key = {k["hash"]: ({**u, "name": n}, {**k, "id": i}) for n, u in users.items() for i, k in u["keys"].items()}
            self._stamp = stamp

    def may_log(self) -> bool:
        """A program that keeps sending wrong requests cannot fill the log."""
        now = self._clock()
        with self._lock:
            if len(self._lines) == LOG_LINES and now - self._lines[0] < 60:
                return False
            self._lines.append(now)
            return True

    def _refuse_wrong(self, address: str, why: str, whose: str = "") -> None:
        """Count wrong keys per address. A valid key from the same address keeps working."""
        now = self._clock()
        with self._lock:
            if len(self._wrong) > 10000:
                self._wrong.clear()
            times = self._wrong.setdefault(address, deque(maxlen=WRONG_KEYS + 1))
            times.append(now)
            many = len(times) > WRONG_KEYS and now - times[0] < 60
        if many:
            raise Refused(429, "too_many_wrong_keys", "too many requests without a valid API key", 60)
        raise Refused(401, "invalid_api_key", why, note=f"from {address}{whose}")

    def identify(self, authorization: str, address: str = "127.0.0.1") -> tuple[dict, dict]:
        kind, _, key = (authorization or "").partition(" ")
        key, found = key.strip(), None
        if kind.lower() != "bearer" or not key:
            self._refuse_wrong(address, "no API key: send it as `Authorization: Bearer <key>`")
        if share.well_formed(key):
            with self._lock:
                self._reload()
                found = self._by_key.get(share.key_hash(key))
        if found is None:
            self._refuse_wrong(address, "unknown API key; check that it was copied whole (it begins with exa-)")
        user, k = found
        state = share.key_state(k, self._clock())
        if state:
            when = f" on {time.strftime('%d %b %Y', time.localtime(k['expires']))}" if state == "expired" else ""
            self._refuse_wrong(address, f"this API key {'expired' if when else 'was revoked'}{when}; ask the person who gave it to you for a new one", f", key {k['id']} of {user['name']}")
        if not user["enabled"]:
            raise Refused(403, "access_off", "your access is switched off; ask the person who gave you the key", note=f"key {k['id']} of {user['name']}")
        if k["networks"] and not any(ipaddress.ip_address(address) in ipaddress.ip_network(n) for n in k["networks"]):
            raise Refused(403, "address_not_allowed", f"this API key cannot be used from {address}; ask the person who gave it to you to change its networks", note=f"key {k['id']} of {user['name']}")
        with self._lock:
            self._seen[k["id"]] = self._clock()
        return user, k

    @staticmethod
    def may_use(user: dict, key: dict, model: str) -> bool:
        return all(not allowed or model in allowed for allowed in (user["models"], key["models"]))

    def _new_day(self, now: float) -> None:
        if share._day(now) != self._day:
            self._day = share._day(now)
            for u in self._use.values():
                u.today = 0

    @contextlib.contextmanager
    def reading(self, user: dict):
        """While a request arrives. Requests that are not complete count too, or one person could fill the memory with them."""
        now = self._clock()
        with self._lock:
            use = self._use.setdefault(user["name"], _Use())
            use.forget(now)
            self._check_rate(user, use, now)
            if use.reading >= (user["concurrent"] or MAX_CONNECTIONS):
                raise Refused(429, "concurrent_requests_exceeded", f"already reading {use.reading} of your requests", 2)
            use.reading += 1
        try:
            yield
        finally:
            with self._lock:
                use.reading -= 1

    @staticmethod
    def _check_rate(user: dict, use: _Use, now: float) -> None:
        rpm = user["rpm"]
        if rpm and len(use.requests) >= rpm:
            raise Refused(429, "requests_per_minute_exceeded", f"your limit of {rpm} requests a minute is reached", 60 - (now - use.requests[0]))

    def _wait_for_place(self, user: dict, use: _Use) -> None:
        """More requests at once than the person may have: wait in line, up to queue_s, for one of theirs to finish (called with
        the lock held; waiting lets it go). Programs that send many requests at once then slow down instead of failing."""
        most = user["concurrent"]
        until = time.monotonic() + self.queue_s
        while most and use.active >= most:
            left = until - time.monotonic()
            if left <= 0:
                raise Refused(429, "concurrent_requests_exceeded",
                              f"already answering {most} of your requests; waited {self.queue_s:g} s for one of them to finish", 2)
            self._free.wait(left)

    def busy(self) -> int:
        with self._lock:
            return sum(u.active for u in self._use.values())

    def begin(self, user: dict, expected: int = DEFAULT_ANSWER) -> dict:
        """Count a request against the person's limits, or refuse it. ``expected`` tokens are set aside until the answer is done.
        Returns the rate limit headers. Every begin needs an end."""
        now = self._clock()
        with self._lock:
            self._new_day(now)
            use = self._use.setdefault(user["name"], _Use())
            self._wait_for_place(user, use)
            now = self._clock()
            use.forget(now)
            rpm, tpm, day = user["rpm"], user["tpm"], user["tokens_per_day"]
            if day and use.today + use.reserved + expected > day:
                raise Refused(429, "daily_tokens_exceeded", f"this request would pass your {day} tokens a day; ask for a shorter answer with max_tokens, or wait until midnight", again=False)
            if tpm and expected > tpm:
                raise Refused(429, "tokens_per_minute_exceeded", f"this request needs about {expected} tokens, more than your {tpm} a minute; shorten it or lower max_tokens", again=False)
            if tpm and use.minute() + expected > tpm:
                raise Refused(429, "tokens_per_minute_exceeded", f"your limit of {tpm} tokens a minute is reached", use.wait(now, use.minute() + expected - tpm))
            self._check_rate(user, use, now)
            use.requests.append(now)
            use.active += 1
            use.reserved += expected
            headers = {}
            if rpm:
                headers.update({"x-ratelimit-limit-requests": rpm, "x-ratelimit-remaining-requests": rpm - len(use.requests),
                                "x-ratelimit-reset-requests": f"{math.ceil(60 - (now - use.requests[0]))}s"})
            if tpm:
                headers.update({"x-ratelimit-limit-tokens": tpm, "x-ratelimit-remaining-tokens": tpm - use.minute()})
            return headers

    def end(self, user: dict, tokens: int, expected: int = DEFAULT_ANSWER) -> None:
        now = self._clock()
        with self._lock:
            self._new_day(now)
            use = self._use[user["name"]]
            use.active -= 1
            use.reserved -= expected
            use.today += tokens
            use.tokens.append((now, tokens))
            self._free.notify_all()

    def over_limit(self, user: str, model: str, code: str) -> None:
        with self._lock:
            k = (user, model, code)
            self._over[k] = self._over.get(k, 0) + 1

    def save(self) -> None:
        with self._lock:
            seen, self._seen = self._seen, {}
            over, self._over = self._over, {}
        for (user, model, code), n in over.items():
            try:
                share.record_refused(user, model, 429, code, n, self._clock())
            except OSError as e:
                _say(f"could not write the usage file: {e}")
        if seen:
            try:
                share.save_last_used(seen)
            except OSError as e:
                print(f"could not write when keys were last used: {e}", flush=True)


class Endpoint:
    def __init__(self, rec: dict):
        self.rec, self.id, self.active, self.up, self.fails = rec, rec["id"], 0, False, 0
        self.missing = 0                                       # checks in a row without its announcement
        self.load: dict = {}                                   # what its engine says: requests running and waiting, share of the cache in use


class Pool:
    """The chat servers behind each shared name. A request goes to the one with the fewest answers in progress."""

    def __init__(self, per_endpoint: int = PER_ENDPOINT, wait_s: float = WAIT_S, find=share.endpoints, clock=time.time):
        self.per_endpoint, self.wait_s, self._find, self._clock = per_endpoint, wait_s, find, clock
        self._cond = threading.Condition()
        self._all: dict[str, Endpoint] = {}
        self._turn = 0
        self._used: dict[str, int] = {}
        self._line: dict[str, list] = {}                       # who waits for each model, the first one first
        self._stop = threading.Event()

    def connect(self, e: Endpoint, timeout: float) -> http.client.HTTPConnection:
        """A connection to this chat server, which has first proved that it is the one. Only then does it get its token and a question."""
        conn = http.client.HTTPConnection(e.rec["host"], int(e.rec["port"]), timeout=timeout)
        try:
            text, token = secrets.token_hex(16), e.rec.get("token") or ""
            conn.request("GET", "/health", headers={share.PROVE_HEADER: text})
            answer = json.loads(conn.getresponse().read(1 << 16))
            if not token or not hmac.compare_digest(str(answer.get("proof")).encode(), share.proof(token, text).encode()):
                raise ConnectionError("this is not the chat server that was announced")
            return conn
        except (ValueError, AttributeError):
            conn.close()
            raise ConnectionError("this is not the chat server that was announced")
        except BaseException:
            conn.close()
            raise

    def _healthy(self, e: Endpoint) -> bool:
        try:
            conn = self.connect(e, 5)
        except (OSError, http.client.HTTPException) as x:
            return e.up if _no_files(x) else False
        try:
            conn.request("GET", "/health", headers={share.GATEWAY_HEADER: e.rec["token"]})
            r = conn.getresponse()
            health = json.loads(r.read(1 << 20))
            e.load = health.get("load") or {}
            return r.status == 200 and health.get("status") == "ready"
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            return False
        finally:
            conn.close()

    def refresh(self) -> None:
        found = {r["id"]: r for r in self._find()}
        with self._cond:
            for i, e in self._all.items():
                e.missing = 0 if i in found else e.missing + 1
            for i, rec in found.items():
                old = self._all.get(i)
                if old is None or old.rec["started"] != rec["started"]:
                    self._all[i] = Endpoint(rec)
                else:
                    old.rec = rec
            todo = list(self._all.values())
        results: dict = {}
        threads = [threading.Thread(target=lambda e=e: results.__setitem__(e.id, self._healthy(e)), daemon=True) for e in todo]
        for t in threads:
            t.start()
        for t in threads:
            t.join(6)
        with self._cond:
            for e in todo:
                if results.get(e.id):
                    e.up, e.fails = True, 0
                    if e.missing >= MISSING_CHECKS:
                        self._all.pop(e.id, None)
                elif e.missing:                                # it said goodbye
                    self._all.pop(e.id, None)
                else:
                    e.fails += 1
                    if e.fails >= 2:                       # one slow answer is not a failure
                        e.up = False
            self._cond.notify_all()

    def watch(self, also=lambda: None) -> None:
        while not self._stop.wait(CHECK_S):
            try:
                self.refresh()
                also()
            except Exception as e:
                _say(f"checking the chat servers failed: {e}")

    def stop(self) -> None:
        self._stop.set()

    def _open(self, name: str, skip: set) -> list[Endpoint]:
        now = self._clock()
        up = [e for e in self._all.values() if e.rec["share"] == name and e.up and e.id not in skip]
        lasting = [e for e in up if not e.rec.get("ends") or e.rec["ends"] - now > DRAIN_S]
        return lasting or up                                   # a server about to end is better than none

    def known(self) -> list[str]:
        """Every shared name with a chat server, also one that does not answer at the moment."""
        with self._cond:
            return sorted({e.rec["share"] for e in self._all.values()})

    def media(self) -> bool:
        with self._cond:
            return any(e.rec.get("media") for e in self._all.values())

    def longest(self, name: str) -> int:
        """The longest answer this model gives, in tokens."""
        with self._cond:
            return max([e.rec.get("answer") or openai_api.MAX_ANSWER for e in self._all.values() if e.rec["share"] == name], default=openai_api.MAX_ANSWER)

    def names(self) -> list[str]:
        with self._cond:
            return sorted({e.rec["share"] for e in self._all.values() if e.up})

    def models(self) -> list[dict]:
        """What GET /v1/models shows. ``max_model_len``, as in vLLM, is the longest question plus answer in tokens."""
        with self._cond:
            contexts: dict = {}
            for e in self._all.values():
                if e.up:
                    contexts.setdefault(e.rec["share"], []).append(e.rec.get("context"))
        return [{"id": n, "object": "model", "created": 0, "owned_by": "exaai", **({"max_model_len": min(c)} if all(c) else {})} for n, c in sorted(contexts.items())]

    def take(self, name: str, skip: set, check=lambda: None) -> Endpoint:
        """The least busy chat server for this model. When all are full, requests wait in the order they came; ``check`` is then called about once a second."""
        me = object()
        with self._cond:
            line = self._line.setdefault(name, [])
            line.append(me)
            try:
                return self._take(name, skip, check, line, me)
            finally:
                line.remove(me)

    def _most(self, e: Endpoint) -> int:
        return self.per_endpoint * max(1, int(e.rec.get("copies") or 1))

    def _take(self, name: str, skip: set, check, line: list, me) -> Endpoint:
        deadline = time.monotonic() + self.wait_s
        while True:
            up = self._open(name, skip)
            if not up:
                raise Refused(503, "model_not_running", f"{name} is not running at the moment", 30)
            free = [e for e in up if e.active < self._most(e)]
            if sum(self._most(e) - e.active for e in free) > line.index(me):      # the places left are for those ahead
                e = min(free, key=lambda e: (e.active / self._most(e), self._used.get(e.id, 0)))
                e.active += 1
                self._turn += 1
                self._used[e.id] = self._turn
                return e
            left = deadline - time.monotonic()
            if left <= 0:
                raise Refused(503, "overloaded", "all chat servers are busy; try again shortly", 10)
            self._cond.wait(min(left, 1))
            check()

    def answers(self, e: Endpoint) -> bool:
        return self._healthy(e)

    def give_back(self, e: Endpoint, failed: bool = False) -> None:
        with self._cond:
            e.active -= 1
            if failed:
                e.up = False                                   # the next check brings it back if it answers again
            self._cond.notify_all()                            # the ones who wait may want different models

    def queued(self) -> dict[str, int]:
        """Requests waiting here for a free place, by shared name (those inside a chat server are in its own load)."""
        with self._cond:
            return {n: len(line) for n, line in self._line.items() if line}

    def state(self) -> list[dict]:
        with self._cond:
            return [{"id": e.id, "share": e.rec["share"], "model": e.rec.get("model"), "up": e.up, "active": e.active, "load": e.load} for e in self._all.values()]


class _Reader(io.RawIOBase):
    """Reads from a connection until a given moment, however slowly the bytes arrive."""

    def __init__(self, sock: socket.socket, timeout: float):
        self._sock, self._timeout, self.until = sock, timeout, 0.0

    def readable(self) -> bool:
        return True

    def readinto(self, into) -> int:
        left = self.until - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request came too slowly")
        self._sock.settimeout(min(left, self._timeout))
        try:
            return self._sock.recv_into(into)
        finally:
            self._sock.settimeout(self._timeout)


class Handler(http.server.BaseHTTPRequestHandler):
    people: People
    pool: Pool
    proxies: list = []                                         # networks of web servers in front, whose X-Forwarded-For is believed
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "exaai-gateway", ""
    timeout = 60                                               # a client that does not read its answer does not hold a thread
    disable_nagle_algorithm = True                             # a short answer goes out at once

    def setup(self):
        super().setup()
        self.rfile.close()
        self.reader = _Reader(self.connection, self.timeout)
        self.rfile = io.BufferedReader(self.reader, 65536)

    def log_message(self, *args):
        pass

    def handle_one_request(self):
        self.request_id, self.limits, self.unread = "req_" + secrets.token_hex(12), {}, True
        self.answered = False
        self.reader.until = time.monotonic() + HEADERS_S
        super().handle_one_request()

    def send_error(self, code, message=None, explain=None):
        self.close_connection = True
        self._refuse(Refused(code, "bad_request", message or "this request is not supported"))

    def _head(self, status: int, kind: str, length: Optional[int] = None, retry_after: Optional[float] = None) -> None:
        self.answered = True
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("x-request-id", self.request_id)
        for k, v in self.limits.items():
            self.send_header(k, str(v))
        if length is not None:
            self.send_header("Content-Length", str(length))
        if retry_after is not None:
            self.send_header("Retry-After", str(max(1, math.ceil(retry_after))))
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _json(self, status: int, payload: dict, retry_after: Optional[float] = None) -> None:
        body = json.dumps(payload).encode()
        self._head(status, "application/json", len(body), retry_after)
        self.wfile.write(body)

    def _refuse(self, e: Refused) -> None:
        if e.status != 429 and not getattr(self, "status", 0) and self.people.may_log():      # requests that reached a model are in the usage file
            _say(f"{time.strftime('%F %T')} {self.request_id} refused, {e.status} {e.code}{': ' + e.note if e.note else ''}")
        if not e.again:
            self.limits["x-should-retry"] = "false"            # the OpenAI client obeys this
        self._json(e.status, e.body(), e.retry_after)

    def _address(self) -> str:
        peer = self.client_address[0]
        forwarded = [a.strip() for a in ",".join(self.headers.get_all("X-Forwarded-For") or []).split(",") if a.strip()]
        try:
            while forwarded and any(ipaddress.ip_address(peer) in n for n in self.proxies):
                peer = str(ipaddress.ip_address(forwarded.pop()))
        except ValueError:
            raise Refused(400, "bad_request", "X-Forwarded-For is not a list of addresses")
        return peer

    def do_GET(self):
        self._guarded(self._get)

    def do_POST(self):
        self._guarded(self._post)

    def _guarded(self, work) -> None:
        """Whatever goes wrong, the caller gets an answer."""
        self.status = 0
        self.path = self.path.partition("?")[0]
        try:
            work()
        except (ConnectionError, TimeoutError):
            raise
        except Exception as e:
            self.close_connection = True
            _say(f"{time.strftime('%F %T')} {self.request_id} the gateway failed: {type(e).__name__}: {str(e)[:300]}")
            if not self.answered:
                self._refuse(Refused(500, "gateway_error", "the gateway could not handle this request; give the request id to the person who runs it"))

    def _not_here(self) -> Refused:
        return Refused(404, "not_found", f"nothing at {self.path[:100]}: the address ends in /v1, and only chat is offered (/v1/chat/completions)")

    def _get(self):
        self.unread = False
        if (self.headers.get("Content-Length") or "0").strip() != "0" or self.headers.get("Transfer-Encoding"):
            self.close_connection = True                       # what follows would be read as another request
        try:
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            user, key = self.people.identify(self.headers.get("Authorization", ""), self._address())
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [m for m in self.pool.models() if self.people.may_use(user, key, m["id"])]})
            if self.path.startswith("/v1/models/"):
                for m in self.pool.models():
                    if m["id"] == urllib.parse.unquote(self.path[11:]) and self.people.may_use(user, key, m["id"]):
                        return self._json(200, m)
            raise self._not_here()
        except Refused as e:
            self._refuse(e)

    def _length(self) -> int:
        if self.headers.get("Transfer-Encoding") or len(set(self.headers.get_all("Content-Length") or [])) > 1:
            self.close_connection = True
            raise Refused(411, "length_required", "send the request with a Content-Length")
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            raise Refused(411, "length_required", "send the request with a Content-Length")
        most = MAX_BODY if self.pool.media() else MAX_TEXT
        if not 0 <= length <= most:
            raise Refused(413, "request_too_large", f"the request is larger than {most >> 20} MB")
        return length

    def _body(self) -> dict:
        length = self._length()
        self.unread = False
        self.reader.until = time.monotonic() + 60 + length / SLOWEST
        raw = self.rfile.read(length)
        if sum(raw.count(c) for c in b"[{,") > MAX_PIECES:
            raise Refused(413, "request_too_large", "the request has too many parts")
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise Refused(400, "bad_request", "the request is not JSON")
        if not isinstance(body, dict):
            raise Refused(400, "bad_request", "the request is not a JSON object")
        return body

    def _refuse_early(self, e: Refused) -> None:
        """Refuse a request whose body may not have been read. It is read and dropped first, for a few seconds: closing on unread data can lose the answer."""
        self.close_connection = True
        if self.unread:
            with contextlib.suppress(Refused, TimeoutError):
                left = self._length()
                self.reader.until = time.monotonic() + 5
                while left > 0 and (got := len(self.rfile.read(min(left, 65536)))):
                    left -= got
        self._refuse(e)

    def _post(self):
        try:
            user, key = self.people.identify(self.headers.get("Authorization", ""), self._address())      # before reading the body
            if self.path != "/v1/chat/completions":
                raise self._not_here()
            try:
                with self.people.reading(user):
                    body = self._body()
            except Refused as e:
                if e.status == 429:                            # refused unread, so the model is not known
                    self.people.over_limit(user["name"], "", e.code)
                raise
            model = body.get("model")
            if not isinstance(model, str) or not model:
                raise Refused(400, "model_missing", "give a model name; GET /v1/models lists yours")
            mine = [m for m in self.pool.known() if self.people.may_use(user, key, m)]
            if model not in mine:
                raise Refused(404, "model_not_found", f"no shared model is called {model[:64]}; yours are: {', '.join(mine) or 'none at the moment'}. If it was there before, ask its owner to start it",
                              note=f"{user['name']} asked for {model[:64]!r}")
            asked = body.get("max_completion_tokens") or body.get("max_tokens")      # in the order of openai_api.clean
            asked = DEFAULT_ANSWER if asked is None else asked
            if isinstance(asked, bool) or not isinstance(asked, (int, float)) or not 1 <= asked <= 1e9:
                raise Refused(400, "bad_request", "max_tokens must be a number above 0")
            self.question = openai_api.estimate(body)
            expected = self.question + min(int(asked), self.pool.longest(model))
            options = body.get("stream_options")
            self.wants_usage = isinstance(options, dict) and options.get("include_usage") is True
            if body.get("stream") is True:                     # the gateway always needs the token counts; they are shown only when asked for
                body["stream_options"] = {"include_usage": True}
            else:
                body.pop("stream_options", None)
            try:                                               # as it is, not as \u escapes, which make Hindi twice as long
                passed = json.dumps(body, ensure_ascii=False).encode()
            except UnicodeEncodeError:
                raise Refused(400, "bad_request", "the request has broken characters")
            try:
                self.limits = self.people.begin(user, expected)
            except Refused as e:
                self.people.over_limit(user["name"], model, e.code)
                raise
        except Refused as e:
            return self._refuse_early(e)
        self.tokens_in, self.tokens_out, self.status, self.served_by = 0, 0, 503, ""
        self.asked, self.first, self.code = time.monotonic(), None, ""
        try:
            self._answer(model, passed)
        except Refused as e:
            self.status, self.code = e.status, e.code
            self._refuse(e)
        except OSError:                                        # the person closed the connection
            self.status, self.close_connection = 499, True
        finally:
            self.people.end(user, self.tokens_in + self.tokens_out, expected)
            try:
                share.record_use(user["name"], key["id"], model, self.tokens_in, self.tokens_out, time.monotonic() - self.asked, self.status, self.served_by, self.request_id,
                                 first=self.first, code=self.code)
            except OSError as e:
                _say(f"could not write the usage file: {e}")

    def _answer(self, model: str, body: bytes) -> None:
        """Pass the request on. Another chat server is tried when one cannot be reached, but never after the answer has begun."""
        tried, sent = set(), 0
        while True:
            try:
                e = self.pool.take(model, tried, self._still_wanted)
            except Refused as r:
                if tried and r.code == "model_not_running":
                    raise Refused(502, "server_stopped", "the chat server stopped answering; try again", 5)
                raise
            tried.add(e.id)
            conn, failed = None, False
            try:
                try:
                    conn = self.pool.connect(e, 10)
                    if conn.sock is None:                      # it closed the connection after the proof
                        raise ConnectionError
                except (OSError, http.client.HTTPException) as x:
                    if _no_files(x):
                        raise Refused(503, "overloaded", "the gateway is busy; try again shortly", 5)
                    failed = True
                    continue
                sent += 1
                try:
                    conn.sock.settimeout(READ_TIMEOUT_S)
                    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json", share.GATEWAY_HEADER: e.rec["token"]})
                    asker.wait(conn, self.connection, READ_TIMEOUT_S, self._still_wanted)
                    r = conn.getresponse()
                except asker.Gone:
                    raise
                except TimeoutError:                           # it has the question: do not ask it twice
                    raise Refused(504, "timeout", "the answer took too long; ask for a shorter one or use stream", again=False)
                except (OSError, http.client.HTTPException):
                    failed = not self.pool.answers(e)
                    if failed and sent < 2:
                        continue
                    self.served_by = e.id                      # a question that breaks one server, or two, is not given to the next
                    self._log("the chat server dropped the question")
                    raise Refused(502, "server_error", "the model could not answer; give the request id to the person who runs it", again=False)
                if r.status == 503:                            # its engine does not run
                    failed = True
                    continue
                self.served_by, self.status = e.id, r.status
                return self._relay(r, model)
            finally:
                if conn is not None:
                    conn.close()
                self.pool.give_back(e, failed)

    def _still_wanted(self) -> None:
        if asker.has_left(self.connection):
            raise asker.Gone
        if self.server.stopping:
            raise Refused(503, "gateway_stopping", "the gateway is being stopped; try again shortly", 10)

    def _log(self, what: str) -> None:
        _say(f"{time.strftime('%F %T')} {self.request_id} job {self.served_by}: {what}")

    def _relay(self, r: http.client.HTTPResponse, model: str) -> None:
        if r.getheader("Content-Type", "").startswith("text/event-stream"):
            return self._relay_stream(r, model)
        try:
            data = json.loads(r.read())
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except (OSError, http.client.HTTPException, ValueError):
            raise Refused(502, "server_stopped", "the chat server stopped before the answer was complete; try again", 5)
        if r.status == 504:
            raise Refused(504, "timeout", "the answer took too long; ask for a shorter one or use stream", again=False)
        if r.status >= 500:                                    # its own words can name folders and machines: they go to the log only
            self._log(str(data.get("error"))[:500])
            raise Refused(502, "server_error", "the model could not answer; give the request id to the administrator")
        if r.status >= 400:
            error = data.get("error") or data.get("message")
            raise Refused(r.status, "bad_request", str(error.get("message") if isinstance(error, dict) else error)[:500])
        extra = data.pop("bhaskera", None) or {}
        self._count(data.get("usage")) or self._count({"prompt_tokens": self.question, "completion_tokens": extra.get("tokens", 0)})
        self._json(200, {"id": self.request_id, "created": int(time.time()), **data, "model": model})

    def _count(self, usage) -> bool:
        try:
            self.tokens_in, self.tokens_out = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
            return True
        except (KeyError, TypeError, ValueError):
            return False

    def _piece(self, line: bytes, model: str) -> tuple[bytes, str]:
        """One line of a stream as the caller sees it, empty when it is only for the gateway; and what is wrong, for the log."""
        try:
            chunk = json.loads(line[6:])
        except ValueError:
            chunk = None
        if not isinstance(chunk, dict) or chunk.get("error"):
            return b"", line.decode(errors="replace")[:500]
        counted = self._count(chunk.get("usage"))
        if not self.wants_usage:
            chunk.pop("usage", None)
            if counted and not chunk.get("choices"):
                return b"", ""
        says = any((c.get("delta") or {}).get(k) for c in chunk.get("choices") or [] for k in ("content", "tool_calls", "reasoning", "reasoning_content"))
        if says and self.first is None:
            self.first = time.monotonic() - self.asked
        if says and not counted:
            self.tokens_out += 1
        return b"data: " + json.dumps({"id": self.request_id, "created": self.began, **chunk, "model": model}).encode(), ""

    def _relay_stream(self, r: http.client.HTTPResponse, model: str) -> None:
        self.began = int(time.time())
        self.close_connection = True
        self.limits["X-Accel-Buffering"] = "no"
        chunked = self.request_version == "HTTP/1.1"           # so that a program notices when the connection breaks before the end
        if chunked:
            self.limits["Transfer-Encoding"] = "chunked"

        def send(data: bytes) -> None:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if chunked else data)
        self._head(r.status, "text/event-stream")
        self.tokens_in = self.question                         # an estimate, until the counts arrive at the end
        finished, rest, event, why = False, b"", b"", ""
        while not why:
            if self.server.stopping:
                why = "the gateway was stopped"
                break
            try:
                data = r.read1(65536)                          # all that has arrived: with many streams, several pieces at once
            except (OSError, http.client.HTTPException):
                data = b""
            if not data:
                why = "connection lost"
                break
            *lines, rest = (rest + data).split(b"\n")
            out = b""
            for line in lines:
                line = line.rstrip(b"\r")
                if not line:                                   # an event is complete
                    out += event and event + b"\n"
                    event = b""
                    continue
                if line.startswith(b"data: [DONE]"):
                    finished = True
                elif line.startswith(b"data: "):
                    line, bad = self._piece(line, model)
                    if bad:
                        why = bad
                        break
                event += line and line + b"\n"
            if out:
                send(out)
            if finished and not event:
                break
        if finished:
            if event:
                send(event + b"\n")
        else:
            self.status, self.code = 502, "server_stopped"
            self._log(why)
            e = Refused(502, "server_stopped", "the chat server stopped before the answer was complete")
            send(b"data: " + json.dumps(e.body()).encode() + b"\n\n")
        if chunked:
            self.wfile.write(b"0\r\n\r\n")


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = MAX_CONNECTIONS                       # people who connect at the same moment; with a short queue some are cut off
    most = MAX_CONNECTIONS

    def __init__(self, addr, people: People, pool: Pool, tls: Optional[ssl.SSLContext] = None, proxies=()):
        super().__init__(addr, type("GatewayHandler", (Handler,), {"people": people, "pool": pool, "proxies": [ipaddress.ip_network(n) for n in proxies]}))
        self._tls, self._lock, self._open, self._from, self._whose = tls, threading.Lock(), 0, {}, {}
        self._many = [ipaddress.ip_network(n) for n in proxies]      # machines that speak for many people
        self.stopping, self.leaving = False, deque()

    def _let_go(self, request) -> None:
        """Close a refused connection a second later: closing it while its question is still arriving would destroy the answer on the way."""
        with contextlib.suppress(OSError):
            request.shutdown(socket.SHUT_WR)
        self.leaving.append((time.monotonic() + 1, request))
        while len(self.leaving) > LEAVING:
            self.close_request(self.leaving.popleft()[1])

    def service_actions(self):
        while self.leaving and self.leaving[0][0] < time.monotonic():
            self.close_request(self.leaving.popleft()[1])

    def server_close(self):
        super().server_close()
        while self.leaving:
            self.close_request(self.leaving.popleft()[1])

    def _who(self, request, client_address) -> Optional[str]:
        """Whose connection this is, or None for a machine or user that speaks for many people."""
        ip = ipaddress.ip_address(client_address[0])
        if any(ip in n for n in self._many):
            return None
        if not ip.is_loopback:
            return client_address[0]
        try:
            uid = hub_guard.uid_of_connection(open("/proc/net/tcp").read(), client_address[:2], request.getsockname()[:2]) if self._open >= CROWDED else os.getuid()
        except (OSError, ValueError):
            uid = None
        return None if uid == os.getuid() else f"user {uid}"

    def _enter(self, request, client_address) -> bool:
        who = self._who(request, client_address)
        with self._lock:
            if self._open >= min(MAX_CONNECTIONS, self.most) or (who and self._from.get(who, 0) >= PER_ADDRESS):
                return False
            self._open, self._from[who], self._whose[request] = self._open + 1, self._from.get(who, 0) + 1, who      # not by address: a port can be used again at once
            return True

    def _leave(self, request) -> None:
        with self._lock:
            who = self._whose.pop(request)
            self._open -= 1
            self._from[who] -= 1
            if not self._from[who]:
                del self._from[who]

    def process_request(self, request, client_address):
        if not self._enter(request, client_address):
            if self._tls:
                return self.shutdown_request(request)
            e = json.dumps(Refused(503, "overloaded", "too many connections; try again shortly").body()).encode()
            with contextlib.suppress(OSError):
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 5\r\nConnection: close\r\nContent-Length: %d\r\n\r\n%s" % (len(e), e))
            return self._let_go(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._leave(request)
            raise

    def process_request_thread(self, request, client_address):
        entered = request
        try:
            if self._tls:                                      # in this request's own thread: a slow handshake holds up nobody else
                request.settimeout(15)
                try:
                    request = self._tls.wrap_socket(request, server_side=True)
                except (OSError, ValueError):
                    return self.shutdown_request(request)
            super().process_request_thread(request, client_address)
        finally:
            self._leave(entered)

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError, ssl.SSLError)):
            super().handle_error(request, client_address)


def run(host: str, port: int, cert: str = "", key: str = "", per_endpoint: int = PER_ENDPOINT, allow_http: bool = False, proxies=()) -> int:
    tls = None
    if cert or key:
        if not (cert and key):
            raise share.ShareError("give both --cert and --key")
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        for what, path in (("certificate", cert), ("private key", key)):
            if not os.access(path, os.R_OK):
                raise share.ShareError(f"cannot read the {what} {path}")
        try:
            tls.load_cert_chain(cert, key)
        except ssl.SSLError:
            raise share.ShareError(f"{cert} and {key} are not a certificate and its private key in PEM form")
    elif host not in ("127.0.0.1", "localhost") and not allow_http:
        raise share.ShareError("API keys would cross the network unencrypted: give --cert and --key, or --allow-http when a web server in front adds HTTPS")
    if not 0 <= port <= 65535:
        raise share.ShareError("the port is a number from 1 to 65535")
    pool, people = Pool(per_endpoint), People()
    try:
        srv = Server((host, port), people, pool, tls, share._networks(proxies))
    except OSError as e:
        raise share.ShareError(f"port {port} is used by another program; choose another with --port" if e.errno == errno.EADDRINUSE else f"cannot listen on {host}, port {port}: {e.strerror}")
    srv.most = room()
    if srv.most < MAX_CONNECTIONS:
        _say(f"this system allows few open files (ulimit -n), so the gateway takes {srv.most} connections at a time instead of {MAX_CONNECTIONS}")
    record = {"pid": os.getpid(), "node": socket.gethostname(), "host": host, "port": srv.server_port, "tls": bool(tls), "started": time.time(), "stops": True}

    try:
        share.claim_gateway(record)
    except BaseException:
        srv.server_close()
        raise
    pool.refresh()

    def note():
        people.save()
        share.save_gateway({**record, "servers": pool.state(), "queued": pool.queued()})
        try:
            for line in scale.tick():                      # shared models set to scale by themselves
                _say(line)
        except (OSError, ValueError, share.ShareError) as e:
            _say(f"automatic scaling could not look: {e}")
    note()
    threading.Thread(target=pool.watch, args=(note,), daemon=True).start()

    asked = threading.Event()

    def stop(*_):
        srv.stopping = asked.is_set()                          # asked twice: do not wait for the answers in progress
        asked.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:      # the terminal is closed; nohup ignores that
        signal.signal(signal.SIGHUP, stop)
    done = threading.Event()

    def listen():                                              # a dashboard on another login node cannot signal this process, so it leaves a file
        while not done.wait(STOP_CHECK_S):
            if share.stop_asked(record):
                _say("asked to stop from another login node")
                return stop()
    threading.Thread(target=listen, daemon=True).start()
    _say(f"=== gateway on {'https' if tls else 'http'}://{host}:{srv.server_port}/v1, models: {', '.join(pool.names()) or 'none running yet'} ===")
    try:
        srv.serve_forever()
    finally:
        done.set()
        srv.server_close()                                     # new connections are refused at once
        if people.busy():
            _say(f"stopping: {people.busy()} answers are in progress and get {FINISH_S} seconds")
        end = time.monotonic() + FINISH_S
        while people.busy() and time.monotonic() < end and not srv.stopping:
            time.sleep(0.1)
        srv.stopping = True                                    # the rest is told, and what was used is written down
        end = time.monotonic() + 3
        while people.busy() and time.monotonic() < end:
            time.sleep(0.05)
        pool.stop()
        people.save()
        share.forget_gateway(os.getpid())
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bhaskera-gateway", description="Share served models with other people: API keys, limits and load balancing.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="start the gateway")
    r.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this machine only)")
    r.add_argument("--port", type=int, default=share.GATEWAY_PORT)
    r.add_argument("--cert", default="", help="TLS certificate (PEM)")
    r.add_argument("--key", default="", help="TLS private key (PEM)")
    r.add_argument("--allow-http", action="store_true", help="listen on the network without TLS, behind a web server that adds it")
    r.add_argument("--per-server", type=int, default=PER_ENDPOINT, help=f"answers each copy of a model works on at a time (default {PER_ENDPOINT}); more wait in line")
    r.add_argument("--trusted-proxy", nargs="+", default=[], metavar="ADDRESS", help="web servers in front whose X-Forwarded-For names the real client")
    sub.add_parser("stop", help="stop the gateway, whichever login node it runs on")
    u = sub.add_parser("users", help="give, change or remove access").add_subparsers(dest="what", required=True)

    def key_options(q):
        q.add_argument("--label", default="default", help="what the key is for, such as laptop or website (default: default)")
        q.add_argument("--days", type=float, help=f"the key stops working after this many days, 0 for never (default {share.KEY_DAYS})")
    for what, text in (("add", "give a person or a program access; prints its first key once"), ("set", "change a person's limits"),
                       ("off", "switch all of a person's keys off"), ("on", "switch them on again"), ("remove", "remove a person and their keys")):
        q = u.add_parser(what, help=text)
        q.add_argument("name")
        if what in ("add", "set"):
            d = share.LIMITS if what == "add" else {}

            def default(k, d=d):
                return f" (default {d[k] or 'no limit'})" if d else ""
            q.add_argument("--models", nargs="+", help="shared names this person may use (default: all); `--models all` allows all again")
            q.add_argument("--rpm", type=int, help=f"requests per minute, 0 for no limit{default('rpm')}")
            q.add_argument("--tpm", type=int, help=f"tokens per minute, question and answer, 0 for no limit{default('tpm')}")
            q.add_argument("--tokens-per-day", type=int, help=f"tokens per day, question and answer, 0 for no limit{default('tokens_per_day')}")
            q.add_argument("--concurrent", type=int, help=f"requests at the same time, 0 for no limit{default('concurrent')}")
        if what == "add":
            key_options(q)
    u.add_parser("list", help="show everyone with access")
    k = sub.add_parser("keys", help="create, replace or revoke API keys").add_subparsers(dest="what", required=True)
    q = k.add_parser("create", help="another key for a person; printed once")
    q.add_argument("name")
    key_options(q)
    q.add_argument("--models", nargs="+", help="limit this key to these shared names")
    q.add_argument("--from", nargs="+", dest="networks", metavar="NETWORK", help="addresses this key may be used from, such as 10.0.0.0/8")
    q = k.add_parser("rotate", help="replace a key; the old one works a little longer")
    q.add_argument("key_id")
    q.add_argument("--grace-hours", type=float, default=share.GRACE_HOURS, help=f"how long the old key still works (default {share.GRACE_HOURS})")
    q.add_argument("--days", type=float, help="life of the new key in days, 0 for never (default: as long as the old one had)")
    q = k.add_parser("revoke", help="stop a key at once, for example when it has leaked")
    q.add_argument("key_id")
    q = k.add_parser("list", help="show the keys (never the secret part)")
    q.add_argument("name", nargs="?")
    q = sub.add_parser("audit", help="who changed access, and when")
    q.add_argument("--last", type=int, default=50, help="how many entries (default 50)")
    s = sub.add_parser("usage", help="requests and tokens per person")
    s.add_argument("--days", type=int, default=1, help="how many days back, today included (default 1)")
    m = sub.add_parser("monitor", help="speed, load, failures and warnings of the shared models")
    m.add_argument("--period", choices=("live", "hour", "day", "week", "month"), default="day",
                   help="how far back (default day; live = the last 15 minutes, minute by minute)")
    m.add_argument("--watch", type=int, default=0, metavar="S", help="show it again every S seconds until Ctrl-C")
    m.add_argument("--user", default="", metavar="NAME", help="only this person")
    m.add_argument("--model", default="", metavar="NAME", help="only this shared model")
    m.add_argument("--requests", type=int, default=0, metavar="N", help="also list the last N requests")
    sub.add_parser("servers", help="the chat servers that announce themselves now")
    c = sub.add_parser("scale", help="more or fewer copies of a shared model, by hand or by itself when traffic changes")
    c.add_argument("name", nargs="?", help="the shared name; without it, every shared model is listed")
    act = c.add_mutually_exclusive_group()
    act.add_argument("--add", action="store_true", help="start one more copy now (the first job submitted again)")
    act.add_argument("--remove", action="store_true", help="stop the newest copy added by scaling")
    c.add_argument("--auto", choices=("on", "off"), help="scale by itself while the gateway runs")
    c.add_argument("--min", type=int, help="fewest copies (default 1)")
    c.add_argument("--max", type=int, help="most copies (default 4)")
    t = sub.add_parser("tunnel", help="the command that lets your laptop reach the gateway at localhost:8443 (run it with your own cluster account)")
    t.add_argument("--node", default="", help="login node of the gateway (default: read from the gateway, when you can see it)")
    t.add_argument("--port", type=int, default=0, help="port of the gateway on that node (default: as --node)")
    t.add_argument("--local", type=int, default=8443, help="port on your laptop (default 8443)")
    return p


def _tunnel(a) -> int:
    """Built for the account that runs it: the hop through another login node uses a socket file in that person's own home."""
    from .dashboard import DashboardConfig, tunnel_command
    g = None if (a.node and a.port) else share.gateway_state()
    node, port = a.node or (g or {}).get("node", ""), a.port or (g or {}).get("port", 0)
    if not node or not port:
        print("The gateway's node and port are not known here: ask the person who shares the model, then run\n"
              "  bhaskera-gateway tunnel --node <login node> --port <port>")
        return 1
    scheme = "https" if (g or {}).get("tls") else "http"
    print(f"On your laptop, run this and leave it open:\n\n  {tunnel_command(DashboardConfig.load(), a.local, int(port), node=node)}\n\n"
          f"Programs then use {scheme}://localhost:{a.local}/v1 with your API key" + ("" if g else " (https if the gateway has a certificate)") + ".")
    return 0


def _table(rows: list[tuple]) -> None:
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())


def _show_key(key_id: str, key: str, name: str) -> None:
    print(f"API key for {name} ({key_id}). Copy it now, it is not shown again:\n{key}")


def _users(a) -> None:
    if a.what in ("add", "set"):
        given = {"models": [] if a.models == ["all"] else a.models, "rpm": a.rpm, "tpm": a.tpm, "tokens_per_day": a.tokens_per_day, "concurrent": a.concurrent}
    if a.what == "add":
        share.check_name(a.label, "label")
        share._expiry(a.days)                                  # a wrong value is refused before the person is added
        share.add_user(a.name, **given)
        _show_key(*share.create_key(a.name, a.label, a.days), a.name)
    elif a.what == "set":
        print(f"{a.name}: {'changed' if share.change_user(a.name, **given) else 'nothing to change'}")
    elif a.what in ("on", "off"):
        share.change_user(a.name, enabled=a.what == "on")
        print(f"{a.name}: {a.what}")
    elif a.what == "remove":
        n = share.remove_user(a.name)
        print(f"{a.name}: removed" + (f". {n} key{'s' if n > 1 else ''} stopped working." if n else ""))
    else:
        users, used = share.load_users(), share.usage(1)
        if not users:
            return print("Nobody has access yet: bhaskera-gateway users add <name>")
        rows = [("NAME", "ACCESS", "KEYS", "MODELS", "REQUESTS/MIN", "TOKENS/MIN", "AT ONCE", "TOKENS TODAY")]
        for n, u in sorted(users.items()):
            rows.append((n, "on" if u["enabled"] else "off", sum(not share.key_state(k) for k in u["keys"].values()), ", ".join(u["models"]) or "all", u["rpm"] or "no limit",
                         u["tpm"] or "no limit", u["concurrent"] or "no limit", f"{used.get(n, {}).get('tokens', 0)} of {u['tokens_per_day'] or 'no limit'}"))
        _table(rows)


def _keys(a) -> None:
    if a.what == "create":
        _show_key(*share.create_key(a.name, a.label, a.days, a.models, a.networks), a.name)
    elif a.what == "rotate":
        key_id, key = share.rotate_key(a.key_id, a.grace_hours, a.days)
        users = share.load_users()
        name, new = share._find_key(users, key_id)
        _show_key(key_id, key, name)
        old = users[name]["keys"][a.key_id]["expires"]
        print(f"The new key works until {share._until(new['expires'])}." if new["expires"] else "The new key does not expire.")
        print(f"The old key {a.key_id} works until {time.strftime('%d %b, %H:%M', time.localtime(old))}.")
    elif a.what == "revoke":
        share.revoke_key(a.key_id)
        print(f"{a.key_id}: revoked")
    else:
        if a.name:
            share._known(share.load_users(), a.name)
        used, rows = share.last_used(), [("KEY ID", "NAME", "LABEL", "KEY", "STATE", "MODELS", "FROM", "CREATED", "EXPIRES", "LAST USED")]
        for n, u in sorted(share.load_users().items()):
            for i, k in sorted(u["keys"].items(), key=lambda x: x[1]["created"]):
                if a.name in (None, n):
                    rows.append((i, n, k["label"], k["hint"], share.key_state(k) or ("on" if u["enabled"] else "off"), ", ".join(k["models"]) or "all", ", ".join(k["networks"]) or "anywhere",
                                 share._day(k["created"]), share._day(k["expires"]) if k["expires"] else "never", share._day(used[i]) if i in used else "never"))
        _table(rows) if len(rows) > 1 else print("No keys.")


def _audit(last: int) -> None:
    rows = [("WHEN", "BY", "ACTION", "DETAILS")]
    for e in share.read_audit(max(1, last)):
        rest = ", ".join(("switched on" if v else "switched off") if k == "enabled" else f"{k} {', '.join(v) or 'all'}" if isinstance(v, list) else f"{k} {v}"
                         for k, v in e.items() if k not in ("t", "by", "action"))
        rows.append((time.strftime("%F %T", time.localtime(e["t"])), e["by"], e["action"], rest))
    _table(rows) if len(rows) > 1 else print("No changes yet.")


def _monitor(a) -> None:
    """bhaskera-gateway monitor, once or every --watch seconds."""
    while True:
        if a.watch:
            print("\033[2J\033[H" + time.strftime("%H:%M:%S") + f"  (every {a.watch} s, Ctrl-C stops)")
        _monitor_once(a)
        if not a.watch:
            return
        try:
            time.sleep(max(2, a.watch))
        except KeyboardInterrupt:
            return


def _minutes(bars: list[dict]) -> None:
    """The live view: one line a minute with people, requests, tokens a second and the slow first words."""
    s = lambda v: "–" if v is None else f"{v:.2f} s"                                              # noqa: E731
    rows = [("MINUTE", "PEOPLE", "REQUESTS", "FAILED", "TOKENS/S", "TTFT P50", "TTFT P95", "TPOT P50")]
    for b in bars:
        rows.append((time.strftime("%H:%M", time.localtime(b["t"])), b["users"], b["requests"], b["failed"], b["tok_s"], s(b["first_typical"]),
                     s(b["first_slow"]), "–" if b["tpot_typical"] is None else f"{b['tpot_typical'] * 1000:.0f} ms"))
    _table(rows)


def _monitor_once(a) -> None:
    from . import monitor
    r = monitor.report(a.period, a.user, a.model, min(max(0, a.requests), 1000))
    if a.period == "live":
        _minutes(r["bars"])
        print()
    s = lambda v: "–" if v is None else f"{v:.2f} s" if v < 10 else f"{v:.0f} s"                # noqa: E731
    for w in r["warnings"]:
        print(("PROBLEM  " if w["level"] == "bad" else "WARNING  ") + w["text"])
    ms = lambda v: "–" if v is None else f"{v * 1000:.0f} ms"                                     # noqa: E731
    rows = [("MODEL", "REQUESTS", "FAILED", "OVER A LIMIT", "TTFT P50", "P95", "P99", "TPOT P50", "P95", "WHOLE ANSWER", "P95", "ANSWER TOKENS")]
    for m in r["models"] + ([{"name": "all", **r["total"]}] if len(r["models"]) > 1 else []):
        rows.append((m["name"] or "(unknown)", m["requests"], f"{m['failed']} ({m['failed_share']:.1%})", m["limited"], s(m["first_typical"]), s(m["first_slow"]),
                     s(m["first_p99"]), ms(m["tpot_typical"]), ms(m["tpot_slow"]), s(m["total_typical"]), s(m["total_slow"]), m["out"]))
    _table(rows) if len(rows) > 1 else print("No requests in this period.")
    if r["servers"]:
        print()
        _table([("SERVER", "JOB", "STATE", "RUNNING", "WAITING", "GPU CACHE")] + [
            (v["share"], v["job"], "ready" if v["up"] else "not answering" if v["up"] is False else "unknown", "–" if v["running"] is None else v["running"], "–" if v["waiting"] is None else v["waiting"],
             "–" if v["cache"] is None else f"{v['cache']:.0%}") for v in r["servers"]])
    if r["reasons"]:
        print()
        _table([("WHY NOT ANSWERED", "REQUESTS")] + [(x["why"], x["n"]) for x in r["reasons"]])
    if a.requests and r["requests"]:
        print()
        _table([("WHEN", "NAME", "MODEL", "TOKENS", "FIRST WORD", "TIME", "RESULT")] + [
            (time.strftime("%F %T", time.localtime(q["t"])), q["user"], q["model"], f"{q['in']} + {q['out']}", s(q["first"]), s(q["s"]),
             {"ok": "answered", "left": "caller left"}.get(q["outcome"], q["why"] or str(q["status"])) + (f" ({q['n']} times)" if q["n"] > 1 else "")) for q in r["requests"]])


def _scale(a) -> None:
    """bhaskera-gateway scale: list, add or remove a copy, or change the settings."""
    if a.name and (a.auto or a.min is not None or a.max is not None):
        s = scale.configure(a.name, None if a.auto is None else a.auto == "on", a.min, a.max)
        print(f"{a.name}: {'scales by itself' if s['auto'] else 'scaled by hand'}, {s['min']} to {s['max']} copies")
    if a.name and a.add:
        print(f"{a.name}: copy submitted as job {scale.add(a.name)}. It loads the model, then the gateway sends it requests.")
    elif a.name and a.remove:
        print(f"{a.name}: copy {scale.remove(a.name)} stopped.")
    elif not a.name:
        rows = [("NAME", "COPIES", "READY", "WAITING", "SCALING", "FEWEST", "MOST", "ADDED HERE")] + [
            (o["name"], o["copies"], o["ready"], o["waiting"], "by itself" if o["auto"] else "by hand", o["min"], o["max"], ",".join(o["added"]) or "–")
            for o in scale.overview()]
        _table(rows) if len(rows) > 1 else print("No shared chat server is running: ./submit.sh serve ... --share <name>")
        if any(o["auto"] for o in scale.overview()) and not share.gateway_state():
            print("Automatic scaling needs the gateway: bhaskera-gateway run")


def main(argv: Optional[list[str]] = None) -> int:
    a = _parser().parse_args(argv)
    try:
        if a.cmd == "run":
            return run(a.host, a.port, a.cert, a.key, max(1, a.per_server), a.allow_http, a.trusted_proxy)
        if a.cmd == "tunnel":
            return _tunnel(a)
        if a.cmd == "stop":
            print(f"The gateway on {share.stop_gateway()} is stopped. API keys do not work until it runs again.")
        elif a.cmd == "users":
            _users(a)
        elif a.cmd == "keys":
            _keys(a)
        elif a.cmd == "audit":
            _audit(a.last)
        elif a.cmd == "monitor":
            _monitor(a)
        elif a.cmd == "scale":
            _scale(a)
        elif a.cmd == "usage":
            rows = [("NAME", "REQUESTS", "QUESTION TOKENS", "ANSWER TOKENS", "ERRORS")] + [(n, v["requests"], v["in"], v["out"], v["errors"]) for n, v in sorted(share.usage(max(1, a.days)).items())]
            _table(rows) if len(rows) > 1 else print("No requests in this period.")
        else:
            g = share.gateway_state()
            print(f"The gateway runs on {g['node']}, port {g['port']}, since {time.strftime('%d %b %H:%M', time.localtime(g['started']))}." if g
                  else "The gateway is stopped, so API keys do not work: bhaskera-gateway run")
            up = {s["id"]: s["up"] for s in (g or {}).get("servers", [])}
            rows = [("NAME", "JOB", "STATE", "MODEL", "WHERE", "ENDS")] + [(e["share"], e["id"], {True: "ready", False: "not answering"}.get(up.get(e["id"]), "not checked"), f"{e['model']}{' + ' + e['adapter'] if e.get('adapter') else ''}", f"{e['host']}:{e['port']}",
                    time.strftime("%d %b %H:%M", time.localtime(e["ends"])) if e.get("ends") else "–") for e in share.endpoints()]
            _table(rows) if len(rows) > 1 else print("No shared chat server is running: ./submit.sh serve ... --share <name>")
        return 0
    except (share.ShareError, OSError) as e:
        print(f"error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
