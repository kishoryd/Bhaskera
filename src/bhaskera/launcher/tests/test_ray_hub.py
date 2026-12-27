"""The hub that serves the Ray Dashboards of several jobs from one address. Runs on local ports only."""
from __future__ import annotations

import http.client
import http.server
import threading

import pytest

from bhaskera.launcher import ray_hub


class _Proc:
    def __init__(self):
        self.alive, self.terminated = True, False

    def poll(self):
        return None if self.alive else 1

    def terminate(self):
        self.terminated, self.alive = True, False

    def wait(self, timeout=None):
        return 0


def _upstream(label: str):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = f"{label} host={self.headers.get('Host')} path={self.path}".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _get(port, path="/", host="localhost"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", path, headers={"Host": host})
    r = c.getresponse()
    return r.status, r.read().decode()


def test_target_from_host():
    assert ray_hub.target_from_host("job-128944.localhost:8265") == ("job", "128944")
    assert ray_hub.target_from_host("GRAFANA-7.localhost") == ("grafana", "7")
    assert ray_hub.target_from_host("mlflow.localhost:8265") == ("mlflow", "")
    assert ray_hub.target_from_host("localhost:8265") is None
    assert ray_hub.target_from_host("job-7.example.com") is None


def test_refresh_adds_and_drops_links_as_jobs_come_and_go():
    jobs = [{"id": "11", "name": "a", "nodes": "n[1-2]"}]
    procs, cmds = [], []
    ports = iter(range(50000, 50100))
    hub = ray_hub.Hub(lambda: jobs, lambda nodes: "head-" + nodes, lambda h, r, g: cmds.append((h, r, g)) or [h],
                      spawn=lambda cmd: procs.append(_Proc()) or procs[-1], pick_port=lambda: next(ports))
    added, removed = hub.refresh()
    assert [l.job_id for l in added] == ["11"] and removed == []
    assert cmds == [("head-n[1-2]", 50000, 50001)]
    jobs.append({"id": "12", "name": "b", "nodes": "m[1-2]"})
    added, _ = hub.refresh()
    assert [l.job_id for l in added] == ["12"] and len(procs) == 2          # job 11 keeps its link
    jobs.pop(0)
    _, removed = hub.refresh()
    assert removed == ["11"] and procs[0].terminated and [l.job_id for l in hub.links()] == ["12"]
    procs[1].alive = False                                                   # the ssh link died: set it up again
    hub.refresh()
    assert len(procs) == 3
    hub.close()
    assert procs[2].terminated


def test_one_port_serves_jobs_charts_mlflow_and_the_list():
    up_a, up_b, up_m = _upstream("job-A"), _upstream("job-B"), _upstream("mlflow")
    jobs = [{"id": "1", "name": "first", "nodes": "x"}, {"id": "2", "name": "second", "nodes": "y"}]
    it = iter([up_a.server_port, up_a.server_port, up_b.server_port, up_b.server_port])
    hub = ray_hub.Hub(lambda: jobs, lambda n: n, lambda h, r, g: [h], spawn=lambda cmd: _Proc(),
                      pick_port=lambda: next(it), mlflow_port=up_m.server_port)
    hub.refresh()
    srv = ray_hub.serve(hub, ray_hub.free_port())
    try:
        port = srv.server_port
        status, body = _get(port, "/api/x?y=1", host="job-1.localhost:8265")
        assert status == 200 and body.startswith("job-A") and "path=/api/x?y=1" in body
        assert "host=localhost:8265" in body                                 # the dashboard sees its own address
        assert _get(port, "/", host="job-2.localhost:8265")[1].startswith("job-B")
        assert _get(port, "/", host="grafana-1.localhost:8265")[1].startswith("job-A")
        status, body = _get(port, "/x", host="mlflow.localhost:8265")
        assert status == 200 and body.startswith("mlflow") and f"host=localhost:{up_m.server_port}" in body
        status, page = _get(port, "/", host="localhost:8265")
        assert status == 200 and "job-1.localhost:8265" in page and "grafana-2.localhost:8265" in page
        assert "mlflow.localhost:8265" in page
        for section in ("/jobs", "/datasets", "/training", "/models"):          # the page's sections have their own address, same page
            assert _get(port, section, host="localhost:8265") == (200, page)
        assert _get(port, "/", host="job-99.localhost:8265")[0] == 404
    finally:
        for s in (srv, up_a, up_b, up_m):
            s.shutdown()


def test_the_first_visit_to_mlflow_starts_it_and_gets_a_page_that_reloads():
    class Demand:
        touched = 0

        def touch(self):
            self.touched += 1
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h])
    srv = ray_hub.serve(hub, ray_hub.free_port())
    try:
        assert _get(srv.server_port, "/", host="mlflow.localhost:8265")[0] == 404      # no MLflow and none on demand
        hub.mlflow_demand = Demand()
        status, body = _get(srv.server_port, "/", host="mlflow.localhost:8265")
        assert status == 503 and "http-equiv='refresh'" in body and "MLflow is starting" in body
        assert hub.mlflow_demand.touched == 1
    finally:
        srv.shutdown()


def test_proxy_reports_a_dashboard_that_is_not_up_yet():
    jobs = [{"id": "1", "name": "a", "nodes": "x"}]
    hub = ray_hub.Hub(lambda: jobs, lambda n: n, lambda h, r, g: [h], spawn=lambda cmd: _Proc(),
                      pick_port=ray_hub.free_port)
    hub.refresh()
    srv = ray_hub.serve(hub, ray_hub.free_port())
    try:
        assert _get(srv.server_port, "/", host="job-1.localhost:8265")[0] == 502
    finally:
        srv.shutdown()


def test_serve_fails_cleanly_when_a_port_is_taken():
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h])
    busy = ray_hub.serve(hub, ray_hub.free_port())
    try:
        with pytest.raises(OSError):
            ray_hub.serve(hub, busy.server_port)
    finally:
        busy.shutdown()


def test_one_connection_carries_many_requests():
    # over an SSH tunnel each new connection is a new channel: the page must reuse a few, not open one per request
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda cmd: _Proc(), pick_port=ray_hub.free_port)
    srv = ray_hub.serve(hub, ray_hub.free_port())
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        for path in ("/", "/jobs", "/datasets", "/"):
            c.request("GET", path, headers={"Host": "localhost:8265"})
            r = c.getresponse()
            r.read()
            assert r.status == 200 and r.getheader("Connection") != "close"
        sock = c.sock
        c.request("GET", "/training", headers={"Host": "localhost:8265"})
        c.getresponse().read()
        assert c.sock is sock                                                # still the same connection
        # a body the server does not read must not be taken for the next request: that answer closes the connection
        c.request("POST", "/x", body=b"y" * 100, headers={"Host": "job-9.localhost:8265", "Content-Type": "text/plain"})
        r = c.getresponse()
        r.read()
        assert r.status >= 400 and r.getheader("Connection") == "close"
    finally:
        srv.shutdown()


def test_a_burst_of_connections_waits_its_turn_instead_of_being_cut(monkeypatch):
    # more connections than the server serves at once: the extra ones wait, none is dropped (a drop looks like a broken tunnel)
    from bhaskera.launcher import hub_guard
    monkeypatch.setattr(hub_guard, "MAX_CONNECTIONS", 4)
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda cmd: _Proc(), pick_port=ray_hub.free_port)
    srv = ray_hub.serve(hub, ray_hub.free_port())
    results = []

    def one():
        try:
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=20)
            c.request("GET", "/jobs", headers={"Host": "localhost:8265", "Connection": "close"})
            results.append(c.getresponse().status)
        except OSError as e:
            results.append(repr(e))
    try:
        ts = [threading.Thread(target=one) for _ in range(40)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        assert results.count(200) == 40, results
    finally:
        srv.shutdown()
