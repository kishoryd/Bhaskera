"""The page shows how a failed job ended with the log lines behind it, and the command each job was started with."""
from __future__ import annotations

import http.client
import json
import types

import pytest

from bhaskera.launcher import launch, ray_hub


LOG = "start\n[W1207 Warning: x]\nstep 3 loss 2.0\ntorch.OutOfMemoryError: CUDA out of memory\n=== training exit code: 1 ===\n"


@pytest.fixture
def server(tmp_path):
    log = tmp_path / "bhaskera-train-x_7.out"
    log.write_text(LOG)
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda c: None, peer_check=lambda c, s: True)
    hub.state_provider = lambda: {}
    hub.log_provider = lambda job, n: {"lines": []}
    hub.log_file_provider = lambda job: log if job == "7" else None
    hub.launcher = types.SimpleNamespace(command_for=lambda job: "cd /k && ./submit.sh r.yaml 1" if job == "7" else "")
    srv = ray_hub.serve(hub, ray_hub.free_port())
    yield srv
    srv.shutdown()


def _get(srv, path):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.request("GET", path, headers={"Host": "localhost:8265"})
    r = c.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def test_diagnose_gives_cause_line_and_command(server):
    st, d = _get(server, "/api/diagnose?job=7")
    assert st == 200 and d["command"].endswith("./submit.sh r.yaml 1")
    assert d["end"]["state"] == "failed"
    f = d["findings"][0]
    assert f["kind"] == "gpu-oom" and f["line_no"] == 4 and "OutOfMemoryError" in f["evidence"]


def test_command_only(server):
    st, d = _get(server, "/api/diagnose?job=7&log=0")
    assert d["command"] and "end" not in d


def test_lines_around_a_line(server):
    st, d = _get(server, "/api/log?job=7&around=4")
    assert [r[0] for r in d["rows"]] == [1, 2, 3, 4, 5] and "OutOfMemoryError" in d["rows"][3][1]


def test_not_your_job(server):
    assert "error" in _get(server, "/api/diagnose?job=8")[1]
    assert "error" in _get(server, "/api/log?job=8&around=3")[1]
    assert "error" in _get(server, "/api/diagnose?job=../etc")[1]


def test_command_line_is_shell_safe(tmp_path):
    lr = launch.Launcher.__new__(launch.Launcher)
    lr.kit = tmp_path / "my runs"
    c = lr.command_line(["recipes/a b.yaml", "2", "4"], {"BHASKERA_AUTO_RESTART": "0"}, dry=True)
    assert c == f"cd '{lr.kit}' && BHASKERA_AUTO_RESTART=0 DRY_RUN=1 ./submit.sh 'recipes/a b.yaml' 2 4"
