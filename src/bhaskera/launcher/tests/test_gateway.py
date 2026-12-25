"""Shared serving: API keys, limits, load balancing and failover, against real chat servers that answer with fixed text."""
from __future__ import annotations

import http.client
import json
import socket
import ssl
import stat
import subprocess
import threading
import time

import pytest

from bhaskera.launcher import gateway, serve, serve_pick, share


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_SHARE_DIR", str(tmp_path / "share"))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    return tmp_path / "share"


class Echo:
    def __init__(self, text="one two three"):
        self.text, self.calls, self.gate, self.fail_after = text, 0, None, None

    def generate(self, req):
        self.calls += 1
        for i, w in enumerate(self.text.split()):
            if self.fail_after is not None and i >= self.fail_after:
                raise RuntimeError("secret path /home/someone")
            if self.gate:
                self.gate.wait(20)
            yield w + " "


class Setup:
    def __init__(self, monkeypatch):
        self.mp, self.closing, self.servers = monkeypatch, [], []

    def chat(self, name="helpdesk", host=None, job=None, peer_ok=False):
        host = host or Echo()
        self.mp.setattr(serve, "SHARE_AS", name)
        if job:
            self.mp.setenv("SLURM_JOB_ID", job)
        self.mp.setattr(serve.socket, "gethostname", lambda: "127.0.0.1")
        srv = serve.serve(host, {"model": "private-base", "adapter": None}, 0, cap=64, peer_check=lambda c, s: peer_ok)
        n = len(list((share.root() / "endpoints").glob("*.json"))) if (share.root() / "endpoints").exists() else 0
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        wait(lambda: len(list((share.root() / "endpoints").glob("*.json"))) > n)
        self.closing.append(srv)
        srv.echo = host
        return srv

    def gate(self, tls=None, proxies=(), **kw):
        pool = gateway.Pool(**kw)
        pool.refresh()
        srv = gateway.Server(("127.0.0.1", 0), gateway.People(), pool, tls, proxies)
        srv.pool = pool
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.closing.append(srv)
        return srv


@pytest.fixture
def setup(monkeypatch):
    s = Setup(monkeypatch)
    yield s
    for srv in s.closing:
        srv.shutdown()
        srv.server_close()


def wait(cond, seconds=10):
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


def user(name="asha", **kw):
    share.add_user(name, **kw)
    return share.create_key(name)


def call(srv, key=None, body=None, path="/v1/chat/completions", method="POST", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
    h = dict(headers or {})
    if key:
        h["Authorization"] = f"Bearer {key}"
    if method == "POST":
        body = {"model": "helpdesk", "messages": [{"role": "user", "content": "hi"}], **(body or {})}
    c.request(method, path, json.dumps(body) if body else None, h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.headers, data


def code(answer):
    return answer[0], json.loads(answer[2])["error"]["code"]


# ---- keys ----

def test_only_a_hash_of_the_key_is_stored_and_files_are_private(folder):
    key_id, key = user()
    assert share.well_formed(key) and not share.well_formed(key[:-1] + ("a" if key[-1] != "a" else "b"))
    everything = "".join(p.read_text() for p in folder.iterdir() if p.is_file())
    assert key not in everything and share.key_hash(key) in everything and key_id in everything
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE((folder / "users.json").stat().st_mode) == 0o600


def test_new_keys_expire_after_90_days_unless_told_otherwise():
    key_id, _ = user()
    k = share.load_users()["asha"]["keys"][key_id]
    assert abs(k["expires"] - time.time() - 90 * 86400) < 60
    never, _ = share.create_key("asha", "server", days=0)
    assert share.load_users()["asha"]["keys"][never]["expires"] is None


def test_a_second_key_needs_its_own_label():
    user()
    with pytest.raises(share.ShareError, match="already has a working key"):
        share.create_key("asha")


def test_audit_log_records_changes_without_the_key():
    key_id, key = user()
    share.revoke_key(key_id)
    entries = share.read_audit()
    assert [e["action"] for e in entries] == ["user added", "key created", "key revoked"]
    assert all(e["by"] for e in entries) and key not in json.dumps(entries)


def test_missing_unknown_and_wrong_keys_are_refused(setup):
    g = setup.gate()
    for key in (None, "nonsense", share.make_key()):
        a = call(g, key)
        assert code(a) == (401, "invalid_api_key") and a[1]["WWW-Authenticate"] == "Bearer"
    assert json.loads(a[2])["error"]["type"] == "authentication_error" and a[1]["x-request-id"].startswith("req_")


def test_a_key_revoked_while_running_stops_at_once(setup):
    setup.chat()
    g = setup.gate()
    key_id, key = user()
    assert call(g, key)[0] == 200
    share.revoke_key(key_id)
    assert call(g, key)[0] == 401


def test_rotation_keeps_the_old_key_for_the_overlap(setup):
    setup.chat()
    g = setup.gate()
    old_id, old = user()
    new_id, new = share.rotate_key(old_id, grace_hours=1)
    assert call(g, old)[0] == call(g, new)[0] == 200
    g.RequestHandlerClass.people._clock = lambda: time.time() + 3700
    assert call(g, old)[0] == 401 and call(g, new)[0] == 200
    third_id, third = share.rotate_key(new_id, grace_hours=0)
    with pytest.raises(share.ShareError, match="expired"):
        share.rotate_key(new_id)


def test_switched_off_person(setup):
    setup.chat()
    g = setup.gate()
    _, key = user()
    share.change_user("asha", enabled=False)
    assert code(call(g, key)) == (403, "access_off")
    share.change_user("asha", enabled=True)
    assert call(g, key)[0] == 200


def test_models_are_limited_by_person_and_by_key(setup):
    setup.chat("helpdesk", job="1")
    setup.chat("tutor", job="2")
    g = setup.gate()
    share.add_user("asha", models=["helpdesk", "tutor"])
    _, key = share.create_key("asha", models=["tutor"])
    assert code(call(g, key)) == (404, "model_not_found")
    assert call(g, key, {"model": "tutor"})[0] == 200
    names = [m["id"] for m in json.loads(call(g, key, path="/v1/models", method="GET")[2])["data"]]
    assert names == ["tutor"]


def test_key_limited_to_a_network_and_forwarded_addresses(setup):
    import ipaddress
    setup.chat()
    share.add_user("asha")
    _, key = share.create_key("asha", networks=["10.1.0.0/16"])
    direct = setup.gate()
    assert code(call(direct, key, headers={"X-Forwarded-For": "10.1.2.3"})) == (403, "address_not_allowed")      # not a trusted proxy
    behind = setup.gate(proxies=["127.0.0.1/32"])
    assert call(behind, key, headers={"X-Forwarded-For": "10.1.2.3"})[0] == 200
    assert call(behind, key, headers={"X-Forwarded-For": "10.1.2.3, 192.168.1.1"})[0] == 403                      # the client wrote the first one itself
    assert ipaddress.ip_address("10.1.2.3") in ipaddress.ip_network("10.1.0.0/16")


def test_many_wrong_keys_are_slowed_but_a_valid_key_still_works(setup):
    setup.chat()
    g = setup.gate()
    _, key = user()
    answers = [call(g, "wrong")[0] for _ in range(gateway.WRONG_KEYS + 2)]
    assert answers[0] == 401 and answers[-1] == 429
    assert call(g, key)[0] == 200


# ---- limits ----

def test_requests_per_minute_and_headers(setup):
    setup.chat()
    g = setup.gate()
    key_id, key = user(rpm=2)
    _, second = share.create_key("asha", "other")
    first = call(g, key)
    assert (first[1]["x-ratelimit-limit-requests"], first[1]["x-ratelimit-remaining-requests"]) == ("2", "1")
    assert call(g, second)[0] == 200
    a = call(g, key)                                           # two keys share one person's limit
    assert code(a) == (429, "requests_per_minute_exceeded") and 1 <= int(a[1]["Retry-After"]) <= 60


def test_token_limits_set_the_expected_answer_aside():
    now = [1_700_000_000.0]
    p = gateway.People(lambda: now[0])
    u = {"name": "asha", "rpm": 0, "concurrent": 0, "tpm": 100, "tokens_per_day": 150}
    p.begin(u, 60)
    with pytest.raises(gateway.Refused, match="100 tokens a minute"):
        p.begin(u, 60)
    p.end(u, 10, 60)
    p.begin(u, 60)
    p.end(u, 60, 60)
    now[0] += 61
    p.begin(u, 80)
    p.end(u, 80, 80)
    now[0] += 61
    with pytest.raises(gateway.Refused, match="a day") as e:
        p.begin(u, 1)
    assert e.value.status == 429
    now[0] += 86400
    p.begin(u, 100)


def test_todays_tokens_survive_a_restart():
    share.record_use("asha", "key_1", "helpdesk", 60, 30, 1, 200, "1", "req_1")
    with pytest.raises(gateway.Refused, match="a day"):
        gateway.People().begin({"name": "asha", "rpm": 0, "concurrent": 0, "tpm": 0, "tokens_per_day": 100}, 20)


def test_requests_at_the_same_time_wait_in_line(setup):
    c = setup.chat()
    c.echo.gate = threading.Event()
    g = setup.gate()
    _, key = user(concurrent=1)
    out = []
    first = threading.Thread(target=lambda: out.append(call(g, key)))
    first.start()
    wait(lambda: c.echo.calls == 1)
    second = threading.Thread(target=lambda: out.append(call(g, key)))
    second.start()
    time.sleep(0.5)
    assert c.echo.calls == 1 and not out                       # the second waits for the first instead of being refused
    c.echo.gate.set()
    first.join()
    second.join()
    assert [o[0] for o in out] == [200, 200] and c.echo.calls == 2


def test_a_request_that_waits_too_long_for_a_place_is_refused():
    p = gateway.People(queue_s=0.2)
    u = {"name": "asha", "rpm": 0, "concurrent": 1, "tpm": 0, "tokens_per_day": 0}
    p.begin(u, 10)
    with pytest.raises(gateway.Refused) as e:
        p.begin(u, 10)
    assert e.value.status == 429 and e.value.code == "concurrent_requests_exceeded" and "waited" in e.value.message
    p.end(u, 5, 10)
    p.begin(u, 10)                                             # a place is free again


# ---- answers ----

def test_whole_answer_hides_the_base_model_and_is_counted(setup, folder):
    setup.chat()
    g = setup.gate()
    key_id, key = user()
    status, headers, data = call(g, key)
    d = json.loads(data)
    assert status == 200 and d["choices"][0]["message"]["content"] == "one two three " and d["model"] == "helpdesk"
    assert d["id"] == headers["x-request-id"] and "private-base" not in data.decode()
    wait(lambda: share.usage().get("asha", {}).get("out") == 3)
    log = "".join(p.read_text() for p in (folder / "usage").iterdir())
    assert key_id in log and "one two" not in log and key not in log


def test_streaming(setup):
    setup.chat()
    g = setup.gate()
    _, key = user()
    status, headers, data = call(g, key, {"stream": True})
    assert status == 200 and headers["Content-Type"] == "text/event-stream" and data.rstrip().endswith(b"data: [DONE]")
    wait(lambda: share.usage().get("asha", {}).get("out") == 3)


@pytest.mark.parametrize("stream", [False, True])
def test_an_error_inside_the_model_is_not_shown_to_the_person(setup, stream, capfd):
    c = setup.chat()
    c.echo.fail_after = 1
    g = setup.gate()
    _, key = user()
    status, _, data = call(g, key, {"stream": stream})
    assert status == (200 if stream else 502) and b"/home/someone" not in data and b"server_" in data
    assert c.echo.calls == 1
    assert "/home/someone" in capfd.readouterr().out


@pytest.mark.parametrize("body", [{"model": ""}, {"max_tokens": 0}, {"max_tokens": True}, {"max_tokens": "9"}, {"messages": []}])
def test_bad_requests(setup, body):
    setup.chat()
    g = setup.gate()
    _, key = user()
    assert call(g, key, body)[0] == 400
    assert call(g, key)[0] == 200


# ---- load balancing ----

def test_requests_go_to_the_least_busy_server(setup):
    servers = [setup.chat(job=str(i)) for i in range(3)]
    for s in servers:
        s.echo.gate = threading.Event()
    g = setup.gate()
    _, key = user(concurrent=0)
    threads = [threading.Thread(target=call, args=(g, key)) for _ in range(6)]
    for t in threads:
        t.start()
    wait(lambda: sum(s.echo.calls for s in servers) == 6)
    assert [s.echo.calls for s in servers] == [2, 2, 2]
    for s in servers:
        s.echo.gate.set()
    for t in threads:
        t.join()
    wait(lambda: all(e["active"] == 0 for e in g.pool.state()))      # counted down just after the caller has the answer


def test_a_stopped_server_is_left_out_and_found_again_later(setup):
    a, b = setup.chat(job="1"), setup.chat(job="2")
    g = setup.gate()
    _, key = user(rpm=0)
    record = share.root() / "endpoints" / "1.json"
    saved = record.read_text()
    setup.closing.remove(a)
    a.shutdown()
    a.server_close()
    wait(lambda: not record.exists())                         # a normal stop signs off
    record.write_text(saved)                                   # a crash does not
    assert [call(g, key)[0] for _ in range(4)] == [200] * 4
    assert b.echo.calls == 4
    c = setup.chat(job="3")
    g.pool.refresh()
    [call(g, key) for _ in range(4)]
    assert c.echo.calls >= 1


def test_nothing_running(setup):
    g = setup.gate()
    _, key = user()
    a = call(g, key)
    assert code(a) == (404, "model_not_found")
    srv = setup.chat()
    g.pool.refresh()
    srv.shutdown()
    srv.server_close()
    g.pool._all["127.0.0.1-%d" % srv.server_port].up = False      # announced, but it does not answer
    a = call(g, key)
    assert code(a) == (503, "model_not_running") and a[1]["Retry-After"]


def test_waits_in_line_when_all_are_full(setup):
    c = setup.chat()
    c.echo.gate = threading.Event()
    g = setup.gate(per_endpoint=1, wait_s=10)
    _, key = user()
    out = []
    threads = [threading.Thread(target=lambda: out.append(call(g, key)[0])) for _ in range(2)]
    for t in threads:
        t.start()
    wait(lambda: c.echo.calls == 1)
    time.sleep(0.3)
    assert c.echo.calls == 1
    c.echo.gate.set()
    for t in threads:
        t.join()
    assert out == [200, 200]
    c.echo.gate.clear()
    g.pool.wait_s = 0.2
    t = threading.Thread(target=call, args=(g, key))
    t.start()
    wait(lambda: c.echo.calls == 3)
    assert code(call(g, key)) == (503, "overloaded")
    c.echo.gate.set()
    t.join()


def test_a_job_about_to_end_gets_no_new_questions():
    now = time.time()
    recs = [{"id": i, "share": "m", "host": "x", "port": 1, "started": 1, "ends": now + left} for i, left in (("ending", 60), ("fresh", 9999))]
    pool = gateway.Pool(find=lambda: recs)
    pool._healthy = lambda e: True
    pool.refresh()
    assert {pool.take("m", set()).id for _ in range(5)} == {"fresh"}
    recs.pop()
    pool._healthy = lambda e: e.id == "ending"
    pool.refresh()
    assert pool.take("m", set()).id == "ending"                # better than none


def test_old_announcements_are_ignored():
    d = share.root() / "endpoints"
    d.mkdir()
    rec = {"id": "1", "share": "m", "host": "x", "port": 1, "started": 1, "seen": time.time() - 2 * share.STALE_S}
    (d / "1.json").write_text(json.dumps(rec))
    (d / "2.json").write_text("{broken")
    assert share.endpoints() == []


# ---- the chat server and the dashboard ----

def test_a_shared_server_is_closed_to_everyone_but_the_gateway_and_its_owner(setup):
    refused = setup.chat(job="1", peer_ok=False)
    body = {"max_tokens": 5}
    assert call(refused, body=body)[0] == 403
    assert call(refused, body=body, headers={share.GATEWAY_HEADER: "wrong"})[0] == 403
    assert call(refused, body=body, headers={share.GATEWAY_HEADER: refused.RequestHandlerClass.token})[0] == 200
    owner = setup.chat(job="2", peer_ok=True)                  # the dashboard relays from the same machine, as the same user
    assert call(owner, body=body)[0] == 200
    assert json.loads(call(owner, path="/health", method="GET")[2])["status"] == "ready"


def test_without_share_nothing_changes(setup, monkeypatch, folder):
    monkeypatch.setattr(serve, "SHARE_AS", "")
    srv = serve.serve(Echo(), {"model": "m"}, 0)
    assert srv.server_address[0] == "127.0.0.1" and srv.RequestHandlerClass.token == "" and not folder.exists()
    srv.server_close()


def test_owner_check_works_on_a_server_open_to_other_machines(setup, monkeypatch):
    monkeypatch.setattr(serve, "SHARE_AS", "helpdesk")
    srv = serve.serve(Echo(), {"model": "m"}, 0)               # the real check of who owns the connection
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    setup.closing.append(srv)
    assert call(srv)[0] == 200


def test_auto_engine_keeps_the_shared_name(monkeypatch, tmp_path):
    def pick(model, adapter, context, users):
        return {"warnings": [], "fallback_from": None, "engine": "vllm", "nodes": 1, "tensor_parallel": 1}
    monkeypatch.setattr(serve_pick, "pick_for", pick)
    out = serve_pick.resolve_args(["--model", str(tmp_path), "--engine", "auto", "--share", "helpdesk"])
    assert out[-4:] == ["--share", "helpdesk", "--engine", "vllm"]


# ---- TLS and the command ----

def test_https_and_a_silent_client_holds_nobody_up(setup, tmp_path):
    cert, pem = tmp_path / "c.pem", tmp_path / "k.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", pem, "-out", cert, "-days", "1", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost"], check=True, capture_output=True)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, pem)
    setup.chat()
    g = setup.gate(tls=tls)
    _, key = user()
    silent = socket.create_connection(("127.0.0.1", g.server_port))
    c = http.client.HTTPSConnection("localhost", g.server_port, timeout=10, context=ssl.create_default_context(cafile=str(cert)))
    c.request("GET", "/v1/models", headers={"Authorization": f"Bearer {key}"})
    assert json.loads(c.getresponse().read())["data"][0]["id"] == "helpdesk"
    c.close()
    silent.close()


def test_plain_http_on_the_network_is_refused(capsys):
    assert gateway.main(["run", "--host", "0.0.0.0"]) == 1
    assert "unencrypted" in capsys.readouterr().out


def test_command(capsys):
    def run(*a):
        status = gateway.main(list(a))
        return status, capsys.readouterr().out
    assert "Nobody" in run("users", "list")[1]
    _, out = run("users", "add", "asha", "--rpm", "5", "--label", "laptop")
    key = out.strip().splitlines()[-1]
    key_id = share._find_key(share.load_users(), out.split("(")[1].split(")")[0])[1]["hint"] and out.split("(")[1].split(")")[0]
    listing = run("keys", "list")[1]
    assert key not in listing and key_id in listing and key[-4:] in listing and "laptop" in listing
    assert run("keys", "rotate", key_id, "--grace-hours", "0")[0] == 0
    assert "expired" in run("keys", "list", "asha")[1]
    assert run("keys", "revoke", "key_nothere")[0] == 1
    assert run("users", "set", "asha", "--tpm", "500", "--models", "helpdesk")[0] == 0
    assert "500" in run("users", "list")[1] and "key rotated" in run("audit")[1]
    assert "No requests" in run("usage")[1] and "No shared" in run("servers")[1]
    assert run("users", "add", "bad name")[0] == 1 and run("users", "remove", "asha")[0] == 0
