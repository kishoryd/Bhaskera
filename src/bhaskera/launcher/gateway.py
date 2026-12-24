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
import http.client
import http.server
import ipaddress
import json
import math
import os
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

from . import openai_api, share

MAX_BODY = 100 * 1024 * 1024
MAX_CONNECTIONS = 512
PER_ENDPOINT = 32               # answers one chat server works on at a time; more wait in line
WAIT_S = 60                     # longest wait in line
DRAIN_S = 300                   # no new questions for a job that ends this soon
STOP_CHECK_S = 2
CHECK_S = 5
READ_TIMEOUT_S = 600            # longest silence from a chat server
DEFAULT_ANSWER = 256            # answer tokens set aside for a request without max_tokens; the real number is counted at the end
WRONG_KEYS = 20                 # wrong keys from one address in a minute before it is told to slow down


class Refused(Exception):
    """An error answer in the shape of the OpenAI API: message, type and code."""

    def __init__(self, status: int, code: str, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after

    def body(self) -> dict:
        kind = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}.get(self.status, "server_error" if self.status >= 500 else "invalid_request_error")
        return {"error": {"message": self.message, "type": kind, "param": None, "code": self.code}}


class _Use:
    """What one person has used in the last minute and today."""

    def __init__(self, today: int = 0):
        self.requests, self.tokens, self.today, self.active, self.reserved = deque(), deque(), today, 0, 0

    def forget(self, now: float) -> None:
        while self.requests and now - self.requests[0] >= 60:
            self.requests.popleft()
        while self.tokens and now - self.tokens[0][0] >= 60:
            self.tokens.popleft()

    def minute(self) -> int:
        return sum(n for _, n in self.tokens) + self.reserved


class People:
    """API keys and limits. users.json is read again when it changes, so a key can be given or revoked while the gateway runs.
    Limits belong to the person, not to the key: more keys do not give more."""

    def __init__(self, clock=time.time):
        self._clock, self._lock = clock, threading.Lock()
        self._stamp, self._by_key = None, {}
        self._day = share._day(clock())
        self._use = {u: _Use(v["tokens"]) for u, v in share.usage(1, clock()).items()}
        self._wrong: dict = {}
        self._seen: dict = {}
        self._over: dict = {}                                  # requests over a limit, written together so that a program that keeps asking cannot fill the disk

    def _reload(self) -> None:
        try:
            st = (share.root() / "users.json").stat()
            stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        except FileNotFoundError:
            stamp = ()
        if stamp != self._stamp:
            users = share.load_users()
            self._by_key = {k["hash"]: ({**u, "name": n}, {**k, "id": i}) for n, u in users.items() for i, k in u["keys"].items()}
            self._stamp = stamp

    def _refuse_wrong(self, address: str, why: str) -> None:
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
        print(f"{time.strftime('%F %T')} refused {address}: {why}", flush=True)
        raise Refused(401, "invalid_api_key", why)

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
            self._refuse_wrong(address, "unknown API key")
        user, k = found
        state = share.key_state(k, self._clock())
        if state:
            self._refuse_wrong(address, f"this API key is {state}")
        if not user["enabled"]:
            raise Refused(403, "access_off", "your access is switched off")
        if k["networks"] and not any(ipaddress.ip_address(address) in ipaddress.ip_network(n) for n in k["networks"]):
            raise Refused(403, "address_not_allowed", "this API key cannot be used from your address")
        with self._lock:
            self._seen[k["id"]] = self._clock()
        return user, k

    @staticmethod
    def may_use(user: dict, key: dict, model: str) -> bool:
        return all(not allowed or model in allowed for allowed in (user["models"], key["models"]))

    def begin(self, user: dict, expected: int = DEFAULT_ANSWER) -> dict:
        """Count a request against the person's limits, or refuse it. ``expected`` tokens are set aside until the answer is done.
        Returns the rate limit headers. Every begin needs an end."""
        now = self._clock()
        with self._lock:
            if share._day(now) != self._day:
                self._day = share._day(now)
                for u in self._use.values():
                    u.today = 0
            use = self._use.setdefault(user["name"], _Use())
            use.forget(now)
            rpm, tpm, day = user["rpm"], user["tpm"], user["tokens_per_day"]
            if day and use.today + use.reserved + expected > day:
                raise Refused(429, "daily_tokens_exceeded", f"this request would pass your {day} tokens a day; ask for a shorter answer with max_tokens, or wait until midnight")
            if tpm and expected > tpm:
                raise Refused(429, "tokens_per_minute_exceeded", f"this request needs about {expected} tokens, more than your {tpm} a minute; shorten it or lower max_tokens")
            if tpm and use.minute() + expected > tpm:
                raise Refused(429, "tokens_per_minute_exceeded", f"your limit of {tpm} tokens a minute is reached", 60 - (now - use.tokens[0][0]) if use.tokens else 5)
            if rpm and len(use.requests) >= rpm:
                raise Refused(429, "requests_per_minute_exceeded", f"your limit of {rpm} requests a minute is reached", 60 - (now - use.requests[0]))
            if user["concurrent"] and use.active >= user["concurrent"]:
                raise Refused(429, "concurrent_requests_exceeded", f"already answering {user['concurrent']} of your requests", 2)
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
            use = self._use[user["name"]]
            use.active -= 1
            use.reserved -= expected
            use.today += tokens
            use.tokens.append((now, tokens))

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
                print(f"could not write the usage file: {e}", flush=True)
        if seen:
            try:
                share.save_last_used(seen)
            except OSError as e:
                print(f"could not write when keys were last used: {e}", flush=True)


class Endpoint:
    def __init__(self, rec: dict):
        self.rec, self.id, self.active, self.up, self.fails = rec, rec["id"], 0, False, 0
        self.load: dict = {}                                   # what its engine says: requests running and waiting, share of the cache in use


class Pool:
    """The chat servers behind each shared name. A request goes to the one with the fewest answers in progress."""

    def __init__(self, secret: str, per_endpoint: int = PER_ENDPOINT, wait_s: float = WAIT_S, find=share.endpoints, clock=time.time):
        self.secret, self.per_endpoint, self.wait_s, self._find, self._clock = secret, per_endpoint, wait_s, find, clock
        self._cond = threading.Condition()
        self._all: dict[str, Endpoint] = {}
        self._turn = 0
        self._used: dict[str, int] = {}
        self._stop = threading.Event()

    def _healthy(self, e: Endpoint) -> bool:
        conn = http.client.HTTPConnection(e.rec["host"], int(e.rec["port"]), timeout=4)
        try:
            conn.request("GET", "/health", headers={share.GATEWAY_HEADER: self.secret})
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
            for gone in set(self._all) - set(found):
                del self._all[gone]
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
                print(f"checking the chat servers failed: {e}", flush=True)

    def stop(self) -> None:
        self._stop.set()

    def _open(self, name: str, skip: set) -> list[Endpoint]:
        now = self._clock()
        up = [e for e in self._all.values() if e.rec["share"] == name and e.up and e.id not in skip]
        lasting = [e for e in up if not e.rec.get("ends") or e.rec["ends"] - now > DRAIN_S]
        return lasting or up                                   # a server about to end is better than none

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

    def take(self, name: str, skip: set) -> Endpoint:
        """The least busy chat server for this model. Waits when all are full."""
        deadline = time.monotonic() + self.wait_s
        with self._cond:
            while True:
                up = self._open(name, skip)
                if not up:
                    raise Refused(503, "model_not_running", f"{name} is not running at the moment", 30)
                free = [e for e in up if e.active < self.per_endpoint]
                if free:
                    e = min(free, key=lambda e: (e.active, self._used.get(e.id, 0)))
                    e.active += 1
                    self._turn += 1
                    self._used[e.id] = self._turn
                    return e
                left = deadline - time.monotonic()
                if left <= 0 or not self._cond.wait(left):
                    raise Refused(503, "overloaded", "all chat servers are busy; try again shortly", 10)

    def give_back(self, e: Endpoint, failed: bool = False) -> None:
        with self._cond:
            e.active -= 1
            if failed:
                e.up = False                                   # the next check brings it back if it answers again
            self._cond.notify()

    def state(self) -> list[dict]:
        with self._cond:
            return [{"id": e.id, "share": e.rec["share"], "model": e.rec.get("model"), "up": e.up, "active": e.active, "load": e.load} for e in self._all.values()]


class Handler(http.server.BaseHTTPRequestHandler):
    people: People
    pool: Pool
    proxies: list = []                                         # networks of web servers in front, whose X-Forwarded-For is believed
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "exaai-gateway", ""
    timeout = 60                                               # a client that sends nothing does not hold a thread

    def log_message(self, *args):
        pass

    def handle_one_request(self):
        self.request_id, self.limits, self.unread = "req_" + secrets.token_hex(12), {}, True
        super().handle_one_request()

    def _head(self, status: int, kind: str, length: Optional[int] = None, retry_after: Optional[float] = None) -> None:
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
        self.unread = False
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
            raise Refused(404, "not_found", "not found")
        except Refused as e:
            self._refuse(e)

    def _length(self) -> int:
        if self.headers.get("Transfer-Encoding"):
            raise Refused(411, "length_required", "send the request with a Content-Length")
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            raise Refused(411, "length_required", "send the request with a Content-Length")
        if not 0 <= length <= MAX_BODY:
            raise Refused(413, "request_too_large", "the request is too large")
        return length

    def _body(self) -> dict:
        length = self._length()
        self.unread = False
        try:
            body = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):
            raise Refused(400, "bad_request", "the request is not JSON")
        if not isinstance(body, dict):
            raise Refused(400, "bad_request", "the request is not a JSON object")
        return body

    def _refuse_early(self, e: Refused) -> None:
        """Refuse a request whose body may not have been read. A short one is read first: closing on unread data can lose the answer."""
        self.close_connection = True
        if self.unread:
            try:
                length = self._length()
                self.rfile.read(length if length <= 1 << 20 else 0)
            except Refused:
                pass
        self._refuse(e)

    def do_POST(self):
        try:
            user, key = self.people.identify(self.headers.get("Authorization", ""), self._address())      # before reading the body
            if self.path != "/v1/chat/completions":
                raise Refused(404, "not_found", "not found")
            body = self._body()
            model = body.get("model")
            if not isinstance(model, str) or not model:
                raise Refused(400, "model_missing", "give a model name; GET /v1/models lists yours")
            if not self.people.may_use(user, key, model):
                raise Refused(404, "model_not_found", f"{model} does not exist, or your key does not cover it")
            if body.get("max_tokens") is None and body.get("max_completion_tokens") is not None:
                body["max_tokens"] = body["max_completion_tokens"]
            asked = DEFAULT_ANSWER if body.get("max_tokens") is None else body["max_tokens"]
            if isinstance(asked, bool) or not isinstance(asked, (int, float)) or not 1 <= asked <= 1e9:
                raise Refused(400, "bad_request", "max_tokens must be a number above 0")
            self.question = openai_api.estimate(body)
            expected = self.question + int(asked)
            options = body.get("stream_options")
            self.wants_usage = isinstance(options, dict) and options.get("include_usage") is True
            if body.get("stream") is True:                     # the gateway always needs the token counts; they are shown only when asked for
                body["stream_options"] = {"include_usage": True}
            else:
                body.pop("stream_options", None)
            try:
                self.limits = self.people.begin(user, expected)
            except Refused as e:
                self.people.over_limit(user["name"], model if model in self.pool.names() else "", e.code)
                raise
        except Refused as e:
            return self._refuse_early(e)
        self.tokens_in, self.tokens_out, self.status, self.served_by = 0, 0, 503, ""
        self.asked, self.first, self.code = time.monotonic(), None, ""
        try:
            self._answer(model, json.dumps(body).encode())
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
                print(f"could not write the usage file: {e}", flush=True)

    def _answer(self, model: str, body: bytes) -> None:
        """Pass the request on. Another chat server is tried when one cannot be reached, but never after the answer has begun."""
        tried: set = set()
        while True:
            try:
                e = self.pool.take(model, tried)
            except Refused as r:
                if tried and r.code == "model_not_running":
                    raise Refused(502, "server_stopped", "the chat server stopped answering; try again", 5)
                raise
            tried.add(e.id)
            conn = http.client.HTTPConnection(e.rec["host"], int(e.rec["port"]), timeout=10)
            failed = False
            try:
                try:
                    conn.connect()
                    conn.sock.settimeout(READ_TIMEOUT_S)
                    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json", share.GATEWAY_HEADER: self.pool.secret})
                    r = conn.getresponse()
                except TimeoutError:
                    failed = True
                    if conn.sock is not None and conn.sock.gettimeout() == READ_TIMEOUT_S:      # it has the question: do not ask it twice
                        raise Refused(504, "timeout", "the answer took too long; ask for a shorter one or use stream")
                    continue
                except (OSError, http.client.HTTPException):
                    failed = True
                    continue
                self.served_by, self.status = e.id, r.status
                return self._relay(r, model)
            finally:
                conn.close()
                self.pool.give_back(e, failed)

    def _log(self, what: str) -> None:
        print(f"{time.strftime('%F %T')} {self.request_id} job {self.served_by}: {what}", flush=True)

    def _relay(self, r: http.client.HTTPResponse, model: str) -> None:
        if r.getheader("Content-Type", "").startswith("text/event-stream"):
            return self._relay_stream(r, model)
        try:
            data = json.loads(r.read())
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except (OSError, http.client.HTTPException, ValueError):
            raise Refused(502, "server_stopped", "the chat server stopped before the answer was complete; try again", 5)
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

    def _relay_stream(self, r: http.client.HTTPResponse, model: str) -> None:
        self.began = int(time.time())
        self.close_connection = True                           # the end of the connection is the end of the stream
        self.limits["X-Accel-Buffering"] = "no"
        self._head(r.status, "text/event-stream")
        self.tokens_in = self.question                         # an estimate, until the counts arrive at the end
        finished, dropped, why = False, False, "connection lost"
        while True:
            try:
                line = r.readline()
            except (OSError, http.client.HTTPException):
                break
            if not line:
                break
            if line == b"\n" and dropped:
                dropped = False
                continue
            if line.startswith(b"data: [DONE]"):
                finished = True
            elif line.startswith(b"data: "):
                try:
                    chunk = json.loads(line[6:])
                except ValueError:
                    chunk = None
                if not isinstance(chunk, dict) or chunk.get("error"):
                    why = line.decode(errors="replace").strip()[:500]
                    break
                counted = self._count(chunk.get("usage"))
                if not self.wants_usage:
                    chunk.pop("usage", None)
                if counted and not chunk.get("choices") and not self.wants_usage:
                    dropped = True
                    continue
                says = any((c.get("delta") or {}).get(k) for c in chunk.get("choices") or [] for k in ("content", "tool_calls", "reasoning"))
                if says and self.first is None:
                    self.first = time.monotonic() - self.asked
                if says and not counted:
                    self.tokens_out += 1
                line = b"data: " + json.dumps({"id": self.request_id, "created": self.began, **chunk, "model": model}).encode() + b"\n"
            self.wfile.write(line)
            if line == b"\n":
                self.wfile.flush()
        if not finished:
            self.status, self.code = 502, "server_stopped"
            self._log(why)
            e = Refused(502, "server_stopped", "the chat server stopped before the answer was complete")
            self.wfile.write(b"data: " + json.dumps(e.body()).encode() + b"\n\n")


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, addr, people: People, pool: Pool, tls: Optional[ssl.SSLContext] = None, proxies=()):
        super().__init__(addr, type("GatewayHandler", (Handler,), {"people": people, "pool": pool, "proxies": [ipaddress.ip_network(n) for n in proxies]}))
        self._tls, self._slots = tls, threading.BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            if self._tls:                                      # in this request's own thread: a slow handshake holds up nobody else
                request.settimeout(15)
                try:
                    request = self._tls.wrap_socket(request, server_side=True)
                except (OSError, ValueError):
                    return self.shutdown_request(request)
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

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
        tls.load_cert_chain(cert, key)
    elif host not in ("127.0.0.1", "localhost") and not allow_http:
        raise share.ShareError("API keys would cross the network unencrypted: give --cert and --key, or --allow-http when a web server in front adds HTTPS")
    running = share.gateway_state()
    if running and running["pid"] != os.getpid():
        raise share.ShareError(f"a gateway already runs on {running['node']}, port {running['port']} (process {running['pid']}); stop it first, because the limits are counted in one place")
    pool = Pool(share.gateway_secret(), per_endpoint)
    pool.refresh()
    people = People()
    srv = Server((host, port), people, pool, tls, share._networks(proxies))
    record = {"pid": os.getpid(), "node": socket.gethostname(), "host": host, "port": srv.server_port, "tls": bool(tls), "started": time.time(), "stops": True}

    def note():
        people.save()
        share.save_gateway({**record, "servers": pool.state()})
    note()
    threading.Thread(target=pool.watch, args=(note,), daemon=True).start()

    def stop(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    done = threading.Event()

    def listen():                                              # a dashboard on another login node cannot signal this process, so it leaves a file
        while not done.wait(STOP_CHECK_S):
            if share.stop_asked(record):
                print("asked to stop from another login node", flush=True)
                return stop()
    threading.Thread(target=listen, daemon=True).start()
    print(f"=== gateway on {'https' if tls else 'http'}://{host}:{srv.server_port}/v1, models: {', '.join(pool.names()) or 'none running yet'} ===", flush=True)
    try:
        srv.serve_forever()
    finally:
        done.set()
        pool.stop()
        srv.server_close()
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
    r.add_argument("--per-server", type=int, default=PER_ENDPOINT, help=f"answers one chat server works on at a time (default {PER_ENDPOINT}); more wait in line")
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
    q.add_argument("--days", type=float, help=f"life of the new key in days, 0 for never (default {share.KEY_DAYS})")
    q = k.add_parser("revoke", help="stop a key at once, for example when it has leaked")
    q.add_argument("key_id")
    q = k.add_parser("list", help="show the keys (never the secret part)")
    q.add_argument("name", nargs="?")
    q = sub.add_parser("audit", help="who changed access, and when")
    q.add_argument("--last", type=int, default=50, help="how many entries (default 50)")
    s = sub.add_parser("usage", help="requests and tokens per person")
    s.add_argument("--days", type=int, default=1, help="how many days back, today included (default 1)")
    m = sub.add_parser("monitor", help="speed, load, failures and warnings of the shared models")
    m.add_argument("--period", choices=("hour", "day", "week", "month"), default="day", help="how far back (default day)")
    m.add_argument("--user", default="", metavar="NAME", help="only this person")
    m.add_argument("--model", default="", metavar="NAME", help="only this shared model")
    m.add_argument("--requests", type=int, default=0, metavar="N", help="also list the last N requests")
    sub.add_parser("servers", help="the chat servers that announce themselves now")
    return p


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
        share.change_user(a.name, **given)
        print(f"{a.name}: changed")
    elif a.what in ("on", "off"):
        share.change_user(a.name, enabled=a.what == "on")
        print(f"{a.name}: {a.what}")
    elif a.what == "remove":
        share.remove_user(a.name)
        print(f"{a.name}: removed")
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
        _show_key(key_id, key, share._find_key(share.load_users(), key_id)[0])
        print(f"The old key {a.key_id} works for {a.grace_hours:g} more hours.")
    elif a.what == "revoke":
        share.revoke_key(a.key_id)
        print(f"{a.key_id}: revoked")
    else:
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
        rest = ", ".join(f"{k} {v}" for k, v in e.items() if k not in ("t", "by", "action"))
        rows.append((time.strftime("%F %T", time.localtime(e["t"])), e["by"], e["action"], rest))
    _table(rows) if len(rows) > 1 else print("No changes yet.")


def _monitor(a) -> None:
    from . import monitor
    r = monitor.report(a.period, a.user, a.model, min(max(0, a.requests), 1000))
    s = lambda v: "–" if v is None else f"{v:.2f} s" if v < 10 else f"{v:.0f} s"                # noqa: E731
    for w in r["warnings"]:
        print(("PROBLEM  " if w["level"] == "bad" else "WARNING  ") + w["text"])
    rows = [("MODEL", "REQUESTS", "FAILED", "OVER A LIMIT", "FIRST WORD", "SLOWEST 5%", "WHOLE ANSWER", "SLOWEST 5%", "ANSWER TOKENS")]
    for m in r["models"] + ([{"name": "all", **r["total"]}] if len(r["models"]) > 1 else []):
        rows.append((m["name"] or "(unknown)", m["requests"], f"{m['failed']} ({m['failed_share']:.1%})", m["limited"], s(m["first_typical"]), s(m["first_slow"]), s(m["total_typical"]), s(m["total_slow"]), m["out"]))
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


def main(argv: Optional[list[str]] = None) -> int:
    a = _parser().parse_args(argv)
    try:
        if a.cmd == "run":
            return run(a.host, a.port, a.cert, a.key, max(1, a.per_server), a.allow_http, a.trusted_proxy)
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
        elif a.cmd == "usage":
            rows = [("NAME", "REQUESTS", "QUESTION TOKENS", "ANSWER TOKENS", "ERRORS")] + [(n, v["requests"], v["in"], v["out"], v["errors"]) for n, v in sorted(share.usage(max(1, a.days)).items())]
            _table(rows) if len(rows) > 1 else print("No requests in this period.")
        else:
            rows = [("NAME", "JOB", "MODEL", "WHERE", "ENDS")] + [(e["share"], e["id"], f"{e['model']}{' + ' + e['adapter'] if e.get('adapter') else ''}", f"{e['host']}:{e['port']}",
                    time.strftime("%d %b %H:%M", time.localtime(e["ends"])) if e.get("ends") else "–") for e in share.endpoints()]
            _table(rows) if len(rows) > 1 else print("No shared chat server is running: ./submit.sh serve ... --share <name>")
        return 0
    except (share.ShareError, OSError) as e:
        print(f"error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
