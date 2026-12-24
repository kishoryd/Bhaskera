"""What the gateway and the chat servers do when callers, servers or files misbehave."""
from __future__ import annotations

import errno
import http.client
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from bhaskera.launcher import asker, gateway, openai_api, serve, serve_vllm, share
from bhaskera.launcher.tests.test_gateway import Echo, call, code, folder, setup, user, wait  # noqa: F401
from bhaskera.launcher.tests.test_openai_api import vllm  # noqa: F401

QUESTION = {"model": "helpdesk", "messages": [{"role": "user", "content": "hi"}]}


def raw(srv, data: bytes, seconds: float = 10) -> bytes:
    """What comes back for exactly these bytes."""
    with socket.create_connection(("127.0.0.1", srv.server_port), timeout=seconds) as s:
        s.sendall(data)
        out = b""
        while got := s.recv(65536):
            out += got
        return out


def post(key: str, body: bytes, *more: str) -> bytes:
    head = ["POST /v1/chat/completions HTTP/1.1", "Host: x", f"Authorization: Bearer {key}", *more]
    return "\r\n".join(head).encode() + b"\r\n\r\n" + body


# ---- chat servers prove who they are ----

class Impostor(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.server.seen.append(dict(self.headers))
        body = json.dumps({"status": "ready", "proof": "made up"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_another_program_on_the_port_gets_neither_the_token_nor_a_question(setup):  # noqa: F811
    fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Impostor)
    fake.seen = []
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    setup.closing.append(fake)
    rec = {"id": "1", "share": "helpdesk", "host": "127.0.0.1", "port": fake.server_port, "started": 1, "token": "very-secret-token"}
    g = setup.gate(find=lambda: [rec])
    _, key = user()
    assert code(call(g, key)) == (503, "model_not_running")
    assert fake.seen and "very-secret-token" not in json.dumps(fake.seen)


def test_every_chat_server_has_its_own_token(setup):  # noqa: F811
    setup.chat(job="1")
    setup.chat(job="2")
    a, b = share.endpoints()
    assert a["token"] != b["token"] and len(a["token"]) > 30
    assert "token" not in json.dumps(setup.gate().pool.state())


# ---- callers ----

def test_a_caller_who_leaves_frees_the_model(setup):  # noqa: F811
    host = Echo()
    host.gate = threading.Event()
    setup.chat(host=host)
    g = setup.gate()
    _, key = user()
    s = socket.create_connection(("127.0.0.1", g.server_port))
    body = json.dumps(QUESTION).encode()
    s.sendall(post(key, body, f"Content-Length: {len(body)}"))
    people = g.RequestHandlerClass.people
    wait(lambda: people.busy() == 1)
    s.close()
    wait(lambda: people.busy() == 0, 5)
    host.gate.set()
    assert share.usage(1)["asha"]["requests"] == 1


def test_leaving_is_noticed_even_with_something_unread():
    a, b = socket.socketpair()
    assert not asker.has_left(a)
    b.sendall(b"more")
    assert not asker.has_left(a)
    b.close()
    assert asker.has_left(a)
    a.close()


@pytest.mark.parametrize("more, status", [(["Transfer-Encoding: chunked"], 411), ([], 411), (["Content-Length: 5", "Content-Length: 6"], 411), (["Content-Length: -1"], 413), (["Content-Length: 99999999999"], 413)])
def test_the_length_must_be_clear(setup, more, status):  # noqa: F811
    g = setup.gate()
    _, key = user()
    out = raw(g, post(key, b"", *more))
    assert out.startswith(b"HTTP/1.1 %d " % status) and out.count(b"HTTP/1.1") == 1


def test_a_body_after_get_is_not_taken_for_a_second_request(setup):  # noqa: F811
    g = setup.gate()
    out = raw(g, b"GET /health HTTP/1.1\r\nHost: x\r\nContent-Length: 30\r\n\r\nGET /v1/models HTTP/1.1\r\n\r\n")
    assert out.count(b"HTTP/1.1 ") == 1


def test_a_request_of_a_million_small_parts_is_refused(setup):  # noqa: F811
    g = setup.gate()
    _, key = user()
    body = b"[" * (gateway.MAX_PIECES + 1)
    assert raw(g, post(key, body, f"Content-Length: {len(body)}")).startswith(b"HTTP/1.1 413")
    assert call(g, key, {"messages": [[[[]]]]})[0] in (400, 404)


def test_headers_that_drip_in_are_cut_off(setup, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gateway, "HEADERS_S", 1)
    g = setup.gate()
    with socket.create_connection(("127.0.0.1", g.server_port), timeout=10) as s:
        began = time.monotonic()
        with pytest.raises(OSError):
            s.sendall(b"GET /health HTTP/1.1\r\n")
            while time.monotonic() - began < 6:
                s.sendall(b"X: y\r\n")
                time.sleep(0.2)
        assert time.monotonic() - began < 5


def test_too_many_connections_are_told_so(setup, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gateway, "MAX_CONNECTIONS", 1)
    g = setup.gate()
    with socket.create_connection(("127.0.0.1", g.server_port)):
        wait(lambda: g._open == 1)
        assert b" 503 " in raw(g, b"").split(b"\r\n")[0]
    wait(lambda: g._open == 0)
    assert call(g, path="/health", method="GET")[0] == 200


def test_a_question_too_many_is_told_so_and_not_cut_off(setup, monkeypatch):  # noqa: F811
    srv = setup.gate()
    monkeypatch.setattr(gateway, "MAX_CONNECTIONS", 0)
    with socket.create_connection(("127.0.0.1", srv.server_port), timeout=10) as c:
        time.sleep(0.2)                                        # refused before the question is sent
        for part in (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n", b"{}"):
            c.sendall(part)
            time.sleep(0.1)
        assert c.recv(100).startswith(b"HTTP/1.1 503 ")
    wait(lambda: not srv.leaving)


def test_everybody_may_connect_at_the_same_moment(setup):  # noqa: F811
    srv = setup.gate()
    assert srv.request_queue_size >= gateway.MAX_CONNECTIONS


def test_an_unexpected_error_is_answered(setup, monkeypatch, capfd):  # noqa: F811
    g = setup.gate()
    _, key = user()
    monkeypatch.setattr(openai_api, "estimate", lambda body: 1 / 0)
    setup.chat()
    g.pool.refresh()
    status, headers, data = call(g, key)
    assert status == 500 and b"division" not in data and headers["x-request-id"] in capfd.readouterr().out


def test_a_wrong_model_name_is_answered_with_the_names(setup):  # noqa: F811
    setup.chat()
    g = setup.gate()
    _, key = user()
    status, headers, data = call(g, key, {"model": "nothing"})
    assert status == 404 and b"yours are: helpdesk" in data and headers["x-should-retry"] is None


def test_waiting_until_midnight_is_not_worth_a_retry(setup):  # noqa: F811
    setup.chat()
    g = setup.gate()
    _, key = user(tokens_per_day=10)
    status, headers, _ = call(g, key)
    assert status == 429 and headers["x-should-retry"] == "false" and headers["Retry-After"] is None


# ---- chat servers that fail ----

def test_a_question_that_breaks_a_server_is_not_given_to_the_next(setup):  # noqa: F811
    class Dropping(serve.ChatRequestHandler):
        pass
    asked = []
    for job in ("1", "2", "3"):
        srv = setup.chat(job=job)

        def drop(self, job=job):
            asked.append(job)
            self.close_connection = True
        srv.RequestHandlerClass.do_POST = drop
    g = setup.gate()
    _, key = user()
    a = call(g, key)
    assert code(a) == (502, "server_error") and a[1]["x-should-retry"] == "false" and len(asked) == 1
    assert len(g.pool.names()) == 1                            # the servers still answer health checks, so they stay


def test_an_engine_that_is_gone_makes_the_server_unhealthy(vllm):  # noqa: F811
    assert vllm.gate.pool.names() == ["helpdesk"]
    vllm.host.backend = "http://127.0.0.1:9"
    vllm.gate.pool.refresh()
    vllm.gate.pool.refresh()
    assert vllm.gate.pool.names() == [] and vllm.gate.pool.known() == ["helpdesk"]


def test_an_announcement_can_be_missing_for_a_moment(setup):  # noqa: F811
    setup.chat()
    recs = share.endpoints()
    found = [recs, [], [], recs, [], [], [], []]
    pool = gateway.Pool(find=lambda: found.pop(0))
    for up in (True, True, True, True, True, True):
        pool.refresh()
        assert bool(pool.names()) == up
    pool.refresh()
    assert pool.names() == []


def test_a_stream_that_ends_early_says_so(setup):  # noqa: F811
    host = Echo("a b c")
    host.fail_after = 1
    setup.chat(host=host)
    g = setup.gate()
    _, key = user()
    status, _, data = call(g, key, {"stream": True})
    assert status == 200 and b"server_stopped" in data and b"[DONE]" not in data


def test_pieces_that_arrive_together_or_split_are_all_passed_on():
    events = [{"choices": [{"delta": {"content": w}}]} for w in "one two three four".split()] + [{"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 4}}]
    whole = b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events) + b"data: [DONE]\n\n"
    for size in (1, 7, 50, 10000):
        sent, parts = [], iter([whole[i:i + size] for i in range(0, len(whole), size)])
        h = object.__new__(gateway.Handler)
        h.request_version, h.request_id, h.limits, h.question, h.wants_usage = "HTTP/1.0", "req_1", {}, 9, False
        h.asked, h.first, h.tokens_out, h.status, h.code = time.monotonic(), None, 0, 200, ""
        h._head = lambda *a, **k: None
        h.server = type("S", (), {"stopping": False})
        h.wfile = type("W", (), {"write": staticmethod(sent.append)})
        h._relay_stream(type("R", (), {"status": 200, "read1": staticmethod(lambda n, parts=parts: next(parts, b""))}), "team")
        got = b"".join(sent).split(b"\n\n")
        words = [json.loads(x[6:])["choices"][0]["delta"]["content"] for x in got[:-2]]
        assert words == ["one", "two", "three", "four"] and got[-2:] == [b"data: [DONE]", b""]
        assert (h.tokens_in, h.tokens_out, h.status) == (5, 4, 200) and b"usage" not in b"".join(sent)


# ---- files ----

def test_a_broken_list_of_people_does_not_lock_everybody_out(setup, folder):  # noqa: F811
    setup.chat()
    g = setup.gate()
    _, key = user()
    assert call(g, key)[0] == 200
    good = (folder / "users.json").read_text()
    (folder / "users.json").write_text("{ not json")
    assert call(g, key)[0] == 200
    (folder / "users.json").write_text(good)
    assert call(g, key)[0] == 200


def test_a_second_gateway_is_refused(folder, monkeypatch):  # noqa: F811
    monkeypatch.setattr(share, "_runs_here", lambda pid: True)
    mine = {"pid": os.getpid(), "node": socket.gethostname(), "host": "127.0.0.1", "port": 1, "tls": False, "started": time.time(), "stops": True}
    share.claim_gateway(mine)
    with pytest.raises(share.ShareError, match="already runs"):
        share.claim_gateway({**mine, "pid": 1})
    share.claim_gateway(mine)


def test_a_key_is_replaced_only_once_and_keeps_its_length_of_life():
    key_id, _ = user()
    share.create_key("asha", "short", days=7)
    short = next(i for i, k in share.load_users()["asha"]["keys"].items() if k["label"] == "short")
    new, _ = share.rotate_key(short)
    k = share.load_users()["asha"]["keys"][new]
    assert abs(k["expires"] - time.time() - 7 * 86400) < 60
    with pytest.raises(share.ShareError, match="already replaced"):
        share.rotate_key(short)
    entry = share.read_audit()[-1]
    assert entry["user"] == "asha" and entry["key"] == short and entry["expires"] == share._until(k["expires"])


def test_all_models_can_be_allowed_again():
    user(models=["helpdesk"])
    assert share.change_user("asha", models=["all"]) and share.load_users()["asha"]["models"] == []
    assert not share.change_user("asha", models=["all"])


# ---- what reaches vLLM ----

def test_only_known_fields_of_a_message_are_passed_on():
    part = {"type": "text", "text": "hi", "uuid": "x", "image_url": {"url": "http://10.0.0.1/"}}
    m = openai_api.clean({"messages": [{"role": "user", "content": [part], "extra": 1}]}, 100)["messages"]
    assert m == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA", "detail": "low", "file": "/etc/passwd"}, "uuid": "x"}
    m = openai_api.clean({"messages": [{"role": "user", "content": [picture]}]}, 100, ["text", "image"])["messages"]
    assert m[0]["content"] == [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA", "detail": "low"}}]


@pytest.mark.parametrize("given", [{"type": "regex", "regex": "a"}, {"type": "structural_tag"}, "json", {"type": "json_schema"},
                                   {"type": "json_schema", "json_schema": {"name": "x", "schema": {"properties": {"a": {"type": "string", "pattern": "(a|b)*"}}}}},
                                   {"type": "json_schema", "json_schema": {"name": "x", "schema": {"enum": ["x" * openai_api.MAX_SCHEMA]}}}])
def test_answer_formats_that_can_block_the_model_are_refused(given):
    with pytest.raises(openai_api.BadRequest):
        openai_api.clean({"messages": QUESTION["messages"], "response_format": given}, 100)


def test_patterns_are_taken_out_of_tools_but_a_field_called_pattern_stays():
    tool = {"type": "function", "function": {"name": "grep", "parameters": {"type": "object", "properties": {"pattern": {"type": "string", "pattern": "(a|b)*"}}}}}
    out = openai_api.clean({"messages": QUESTION["messages"], "tools": [tool]}, 100)["tools"][0]
    assert out["function"]["parameters"]["properties"] == {"pattern": {"type": "string"}}


@pytest.mark.parametrize("effort, on", [("none", False), ("low", True), ("high", True), (None, False)])
def test_reasoning_effort_switches_thinking(effort, on):
    body = {"messages": QUESTION["messages"], **({"reasoning_effort": effort} if effort else {})}
    assert openai_api.clean(body, 100)["chat_template_kwargs"] == openai_api.thinking_options(on)


def test_vllm_fetches_nothing_and_has_its_own_key(monkeypatch):
    options = openai_api.server_options(100, None)
    assert options[options.index("--allowed-media-domains") + 1] == "none.invalid"
    host = serve_vllm.VllmHost("http://127.0.0.1:9", False)
    host.key = "k"
    assert host._headers()["Authorization"] == "Bearer k" and not host.alive()


def test_the_cache_in_cpu_memory_fits_what_is_free(tmp_path, monkeypatch):
    mem = tmp_path / "meminfo"
    mem.write_text(f"MemTotal: {400 << 20} kB\n")
    monkeypatch.setattr(serve_vllm.shutil, "disk_usage", lambda p: type("D", (), {"free": 50 << 30}))
    assert serve_vllm.cpu_cache_gib(0, 1, str(mem)) == 45 and serve_vllm.cpu_cache_gib(0, 2, str(mem)) == 22
    with pytest.raises(serve_vllm.VllmError, match="room for 45 GiB"):
        serve_vllm.cpu_cache_gib(60, 1, str(mem))
    monkeypatch.setattr(serve_vllm.shutil, "disk_usage", lambda p: type("D", (), {"free": 0}))
    with pytest.raises(serve_vllm.VllmError, match="is full"):
        serve_vllm.cpu_cache_gib(0, 1, str(mem))


def test_the_chat_server_answers_a_shape_nobody_thought_of(vllm, monkeypatch):  # noqa: F811
    monkeypatch.setattr(openai_api, "clean", lambda *a, **k: {}["x"])
    assert call(vllm.gate, vllm.key)[0] == 400


def test_one_question_per_connection(setup):  # noqa: F811
    srv = setup.chat(peer_ok=True)
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": QUESTION["messages"]}))
    r = c.getresponse()
    assert r.status == 200 and r.read() and r.will_close


def test_the_dashboard_starts_the_gateway_on_the_next_free_port(folder, monkeypatch):  # noqa: F811
    from bhaskera.launcher import share_page
    with socket.create_server(("127.0.0.1", 0)) as taken:
        monkeypatch.setattr(share, "GATEWAY_PORT", taken.getsockname()[1])
        assert share_page._free_port() > share.GATEWAY_PORT


def test_ray_over_several_nodes_needs_a_token():
    for script in ("serve.sbatch", "eval.sbatch"):
        text = (Path(__file__).parents[4] / "slurm" / script).read_text()
        assert "RAY_AUTH_MODE=token" in text and "RAY_AUTH_MODE=disabled" not in text


def test_a_server_with_two_copies_gets_twice_the_questions():
    recs = [{"id": "one", "share": "m", "host": "x", "port": 1, "started": 1}, {"id": "two", "share": "m", "host": "x", "port": 2, "started": 1, "copies": 2}]
    pool = gateway.Pool(per_endpoint=2, wait_s=0, find=lambda: recs)
    pool._healthy = lambda e: True
    pool.refresh()
    got = [pool.take("m", set()).id for _ in range(6)]
    assert got.count("one") == 2 and got.count("two") == 4
    with pytest.raises(gateway.Refused, match="busy"):
        pool.take("m", set())


def test_people_wait_in_the_order_they_came():
    rec = {"id": "1", "share": "m", "host": "x", "port": 1, "started": 1}
    pool = gateway.Pool(per_endpoint=2, wait_s=20, find=lambda: [rec])
    pool._healthy = lambda e: True
    pool.refresh()
    held, got = [pool.take("m", set()) for _ in range(2)], []

    def ask(i):
        e = pool.take("m", set())
        got.append(i)
        time.sleep(0.01)
        pool.give_back(e)
    threads = []
    for i in range(12):
        threads.append(threading.Thread(target=ask, args=(i,), daemon=True))
        threads[-1].start()
        wait(lambda i=i: len(pool._line["m"]) == i + 1)
    pool.give_back(held[0])                                    # one place, so one after the other
    for t in threads:
        t.join(10)
    assert got == list(range(12)) and pool._line["m"] == []


def test_a_port_used_again_at_once_does_not_lose_count_of_connections():
    server = gateway.Server(("127.0.0.1", 0), None, None)
    pairs = [socket.socketpair() for _ in range(2)]
    try:
        first, second = pairs[0][0], pairs[1][0]
        same = ("127.0.0.1", 50000)
        assert server._enter(first, same) and server._enter(second, same)
        server._leave(first)
        server._leave(second)
        assert server._open == 0 and not server._from and not server._whose
    finally:
        server.server_close()
        for a, b in pairs:
            a.close()
            b.close()


def test_no_files_left_does_not_mark_a_server_as_stopped(setup, monkeypatch):  # noqa: F811
    setup.chat()
    key = user()[1]
    srv = setup.gate()

    def full(*_):
        raise OSError(errno.EMFILE, "Too many open files")
    with monkeypatch.context() as m:
        m.setattr(srv.pool, "connect", full)
        assert code(call(srv, key)) == (503, "overloaded")
        srv.pool.refresh()
        srv.pool.refresh()
    assert srv.pool.names() == ["helpdesk"]
    assert call(srv, key)[0] == 200


def test_the_gateway_takes_the_files_it_needs():
    """Two for each connection: one to the person, one to the chat server."""
    done = subprocess.run([sys.executable, "-c", """
import resource
from bhaskera.launcher import gateway
hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
print(gateway.room(), resource.getrlimit(resource.RLIMIT_NOFILE)[0])
resource.setrlimit(resource.RLIMIT_NOFILE, (256, 700))
print(gateway.room(), resource.getrlimit(resource.RLIMIT_NOFILE)[0])
"""], capture_output=True, text=True, timeout=60)
    first, second = (list(map(int, line.split())) for line in done.stdout.splitlines())
    assert first[0] == gateway.MAX_CONNECTIONS and first[1] >= 2 * gateway.MAX_CONNECTIONS
    assert second[1] == 700 and 2 * second[0] < 700
