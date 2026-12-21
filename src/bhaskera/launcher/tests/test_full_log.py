"""View full log: the whole file of one of the user's own jobs is sent as plain text, in pieces; other jobs get a 404."""
from __future__ import annotations

import http.client

import pytest

from bhaskera.launcher import ray_hub


@pytest.fixture
def server(tmp_path):
    log = tmp_path / "bhaskera-train-x_7.out"
    log.write_bytes(b"".join(b"line %d\n" % i for i in range(300000)))       # about 3 MB: more than one piece
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda c: None, peer_check=lambda c, s: True)
    hub.state_provider = lambda: {}
    hub.log_provider = lambda job, n: {"lines": []}
    hub.log_file_provider = lambda job: log if job == "7" else None
    srv = ray_hub.serve(hub, ray_hub.free_port())
    yield srv, log
    srv.shutdown()


def _get(srv, path):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.request("GET", path, headers={"Host": "localhost:8265"})
    r = c.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def test_the_whole_log_is_sent(server):
    srv, log = server
    st, h, body = _get(srv, "/api/log?job=7&full=1")
    assert st == 200 and body == log.read_bytes()
    assert h["Content-Type"].startswith("text/plain") and h["Content-Disposition"].startswith("inline")
    st, h, _ = _get(srv, "/api/log?job=7&full=1&download=1")
    assert st == 200 and h["Content-Disposition"] == 'attachment; filename="bhaskera-train-x_7.out"'


def test_a_job_that_is_not_yours_has_no_log(server):
    srv, _ = server
    assert _get(srv, "/api/log?job=8&full=1")[0] == 404
