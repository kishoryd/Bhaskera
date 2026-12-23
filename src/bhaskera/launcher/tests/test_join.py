"""One dashboard for everybody on an account: finding, starting, joining and passing connections on."""
from __future__ import annotations

import http.client
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time

import pytest

from bhaskera.launcher import join, ray_hub, share


@pytest.fixture(autouse=True)
def own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(join.paths, "state_dir", lambda *a: tmp_path)
    monkeypatch.setattr(join.paths, "run_folder", lambda *a: tmp_path / "run")


def a_page():
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda *a: ["true"])
    return hub, ray_hub.serve(hub, 0)


def free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(port, path="/api/ping", timeout=5):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request("GET", path, headers={"Host": "localhost"})
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


def until(ok, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ok():
            return True
        time.sleep(0.05)
    return False


# ssh is replaced by a program that does what `ssh -L socket:localhost:port node cat` does on one machine
FAKE_SSH = """
import socket, sys, threading
path, _, port = sys.argv[sys.argv.index("-L") + 1].rsplit(":", 2)
s = socket.socket(socket.AF_UNIX); s.bind(path); s.listen()
def pump(a, b):
    while (d := a.recv(65536)): b.sendall(d)
    b.shutdown(socket.SHUT_WR)
def go():
    while True:
        c, _ = s.accept(); u = socket.create_connection(("127.0.0.1", int(port)))
        threading.Thread(target=pump, args=(c, u), daemon=True).start(); threading.Thread(target=pump, args=(u, c), daemon=True).start()
threading.Thread(target=go, daemon=True).start()
sys.stdin.read()
"""


@pytest.fixture
def ssh(monkeypatch, tmp_path):
    procs = []
    monkeypatch.setattr(ray_hub, "private_socket_dir", lambda: str(tmp_path))
    real = subprocess.Popen

    def spawn(cmd, **k):
        if cmd[0] == "ssh":
            cmd = [sys.executable, "-c", FAKE_SSH, *cmd[1:]]
        procs.append(real(cmd, **k))
        return procs[-1]
    monkeypatch.setattr(join.Link.__init__, "__defaults__", (spawn,))
    yield procs
    for p in procs:
        p.kill()


def test_asking_a_page_does_not_count_as_using_it():
    hub, srv = a_page()
    try:
        hub.last_used -= 500
        assert join.ping(srv.server_port)["idle"] >= 500 and join.ping(srv.server_port)["idle"] >= 500
        assert not join.in_use(join.ping(srv.server_port))
        assert join.in_use(join.ping(srv.server_port, keep=True))
        assert join.in_use({"idle": 9999, "busy": True}) and not join.in_use(None)       # a download is running
    finally:
        srv.shutdown()


def test_a_page_of_this_folder_is_found_and_another_folders_is_not(tmp_path, monkeypatch):
    hub, srv = a_page()
    try:
        assert join.find() is None
        join.announce(srv.server_port)
        found = join.find()
        assert found.here and found.port == srv.server_port and found.info["folder"] == str(tmp_path / "run")
        real = hub.about
        hub.about = lambda: {**real(), "folder": "/elsewhere"}
        assert join.find() is None
    finally:
        srv.shutdown()
    monkeypatch.setattr(join.paths, "run_folder", lambda *a: tmp_path / "other")
    assert join.saved() is None                       # another run folder has its own
    monkeypatch.setattr(join.paths, "run_folder", lambda *a: tmp_path / "run")
    join.forget()
    assert join.saved() is None


def test_a_page_in_use_is_joined_even_when_the_code_is_newer_and_an_unused_one_is_replaced(monkeypatch):
    hub, srv = a_page()
    hub.stamp = "old"
    join.announce(srv.server_port)
    started = []
    monkeypatch.setattr(join.subprocess, "Popen", lambda *a, **k: started.append(a))
    monkeypatch.setattr(join, "_wait_until_up", lambda *a: "new")
    try:
        assert join.find_or_start(["x"])[1] is False and not started
        hub.last_used -= 500
        threading.Thread(target=lambda: (hub.stopping.wait(5), srv.shutdown(), srv.server_close()), daemon=True).start()
        assert join.find_or_start(["x"]) == ("new", True) and len(started) == 1 and hub.stopping.is_set()
    finally:
        srv.shutdown()


def test_ten_sessions_at_once_start_one_page(monkeypatch):
    pages = []

    def start(*a, **k):
        time.sleep(0.2)
        pages.append(a_page()[1])
        join.announce(pages[-1].server_port)

    monkeypatch.setattr(join.subprocess, "Popen", start)
    monkeypatch.setattr(join, "_wait_until_up", lambda *a: join.find())
    got = []
    ts = [threading.Thread(target=lambda: got.append(join.find_or_start(["x"]))) for _ in range(10)]
    [t.start() for t in ts]
    [t.join(40) for t in ts]
    try:
        assert len(got) == 10 and len(pages) == 1 and sum(s for _, s in got) == 1
        assert {f.port for f, _ in got} == {pages[0].server_port}
    finally:
        [p.shutdown() for p in pages]


def test_a_lock_left_by_a_killed_session_does_not_block(tmp_path):
    lock = join._file("starting")
    lock.write_text("gone 1")
    os.utime(lock, (1, 1))
    with join._starting():
        assert lock.read_text().endswith(str(os.getpid()))
    assert not lock.exists()


def test_a_page_that_does_not_start_shows_its_log(tmp_path):
    with pytest.raises(join.JoinError, match="no kit here"):
        join.find_or_start([sys.executable, "-c", "print('no kit here')"])


def test_a_page_on_another_login_node_is_reached_and_the_link_comes_back(ssh, monkeypatch):
    hub, srv = a_page()
    join.announce(srv.server_port)
    monkeypatch.setattr(join, "this_node", lambda: "login09")
    found = join.find()
    assert not found.here
    port = free()
    relay = join.Relay(port, found.target)
    assert relay.listen()
    try:
        assert get(port)[1]["app"] == "exaai"
        ssh[0].kill()
        ssh[0].wait()
        found.link._tried = 0
        assert until(lambda: found.ping()) and get(port)[1]["app"] == "exaai"
    finally:
        relay.close()
        found.close()
        srv.shutdown()
    assert until(lambda: all(p.poll() is not None for p in ssh)) and not os.path.exists(found.link.path)


def test_a_node_that_cannot_be_reached_is_said_and_not_waited_for(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ray_hub, "private_socket_dir", lambda: str(tmp_path))
    monkeypatch.setattr(join.Link.__init__, "__defaults__", (lambda cmd, **k: subprocess.Popen(["false"], **k),))
    join.announce(1)
    monkeypatch.setattr(join, "this_node", lambda: "login09")
    assert join.find() is None and "cannot be reached from login09" in capsys.readouterr().out


def test_the_second_session_takes_over_the_port_when_the_first_leaves():
    hub, srv = a_page()
    port = free()
    first, second = (join.Relay(port, lambda: srv.server_port) for _ in range(2))
    try:
        assert first.listen() and not second.listen()
        assert get(port)[0] == 200
        first.close()
        assert until(second.listen) and get(port)[0] == 200
    finally:
        second.close()
        srv.shutdown()


def test_the_relay_answers_only_this_account():
    hub, srv = a_page()
    port = free()
    r = join.Relay(port, lambda: srv.server_port, peer_check=lambda a, b: False)
    r.listen()
    try:
        with pytest.raises((http.client.HTTPException, ConnectionError)):
            get(port)
    finally:
        r.close()
        srv.shutdown()


class Stream(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = len(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        for i in range(3):
            self.wfile.write(b"part%d:%d " % (i, n))
            self.wfile.flush()
            time.sleep(0.2)

    def log_message(self, *a):
        pass


def test_the_api_goes_to_the_gateway_wherever_it_runs(ssh, monkeypatch):
    gw = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stream)
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    state = {"g": None}
    monkeypatch.setattr(share, "gateway_state", lambda: state["g"])
    port = free()
    route = join.GatewayRoute(port)
    r = join.Relay(port, route, "The gateway is not running.")
    r.listen()

    def ask():
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("POST", "/v1/chat/completions", body=b"x" * 300000)
        a = c.getresponse()
        t = time.monotonic()
        first = a.read(6)
        return a.status, first + a.read(), time.monotonic() - t
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/v1/models")
        a = c.getresponse()
        assert a.status == 503 and "not running" in json.loads(a.read())["error"]["message"]
        for here in (True, False):                                 # it starts here, then moves to another login node
            state["g"] = {"here": here, "node": "login05", "port": gw.server_port}
            status, body, _ = ask()
            assert status == 200 and body.split() == [b"part0:300000", b"part1:300000", b"part2:300000"]
        state["g"] = {"here": True, "node": "x", "port": port}     # never to itself
        assert route() is None
    finally:
        r.close()
        route.close()
        gw.shutdown()


def test_a_session_ends_when_the_page_is_stopped(capsys):
    hub, srv = a_page()
    join.announce(srv.server_port)
    found = join.find()
    t = threading.Thread(target=join._stay, args=(found, None, None, 0.05, 0.05))
    t.start()
    time.sleep(0.5)
    assert t.is_alive() and hub.about()["idle"] < 5
    srv.shutdown()
    srv.server_close()
    t.join(20)
    assert not t.is_alive() and "was stopped" in capsys.readouterr().out


def test_a_port_that_serves_another_run_folder_is_refused(ssh, monkeypatch, tmp_path):
    """Two run folders of one account, both opened through this login node with the same port."""
    (hub_a, a), (hub_b, b) = a_page(), a_page()
    port = free()
    first = join.Relay(port, lambda: a.server_port)
    first.listen()
    real = hub_a.about
    hub_a.about = lambda: {**real(), "folder": "/another/run"}
    join.announce(b.server_port)
    monkeypatch.setattr(join, "this_node", lambda: "login09")
    monkeypatch.setattr(join.signal, "signal", lambda *a: None)
    try:
        with pytest.raises(join.JoinError, match="another run folder"):
            join.session(["x"], port, None, 8265, may_listen=lambda p: True)
    finally:
        first.close()
        a.shutdown()
        b.shutdown()


def test_a_page_nobody_uses_stops_by_itself_but_not_during_a_download(monkeypatch, capsys):
    from bhaskera.launcher import dashboard
    hub, srv = a_page()
    monkeypatch.setattr(hub.stopping, "wait", lambda s: time.sleep(0.02))
    real, busy = hub.about, [True]
    hub.about = lambda: {**real(), "busy": busy[0]}
    hub.last_used -= 100
    t = threading.Thread(target=dashboard._watch, args=(hub, srv), kwargs={"quiet": True, "idle_stop": 50})
    t.start()
    time.sleep(0.5)
    assert t.is_alive()                               # a download still runs in it
    busy[0] = False
    t.join(10)
    assert not t.is_alive() and "Nobody has used the page" in capsys.readouterr().out
