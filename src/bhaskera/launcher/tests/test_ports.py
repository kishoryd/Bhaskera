"""Ports on a shared login node: one per user, stable, and never "already in use" for the second person."""
from __future__ import annotations

import os
import socket

import pytest

from bhaskera.launcher import dashboard, join, ports


@pytest.fixture(autouse=True)
def own_state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ports.paths, "state_dir", lambda: tmp_path)


@pytest.fixture(autouse=True)
def user_with_free_ports(monkeypatch):
    """A user id whose ports no other program holds: on a shared machine the ports of the real one may be taken."""
    def free(uid):
        return all(ports.is_free(base + uid % 10000 + k) for base in (20000, 40000) for k in range(4))
    uid = next(u for u in range(os.getuid(), os.getuid() + 10000) if free(u))
    monkeypatch.setattr(os, "getuid", lambda: uid)


def busy(port):
    s = socket.socket()
    s.bind(("127.0.0.1", port))
    s.listen(1)
    return s


def test_the_port_comes_from_the_user_id_and_stays_the_same(monkeypatch):
    first, note = ports.claim("hub", 20000)
    assert first == 20000 + os.getuid() % 10000 and note == ""
    assert ports.claim("hub", 20000)[0] == first and ports.current("hub", 20000) == first


def test_a_taken_port_moves_to_the_next_free_one_and_says_so():
    want = ports.preferred(20000)
    held = busy(want)
    try:
        port, note = ports.claim("hub", 20000)
        assert port != want and ports.is_free(port) and "used by something else" in note
        assert ports.current("hub", 20000) == port                   # the tunnel command uses the port that was chosen
    finally:
        held.close()


def test_two_users_whose_ids_collide_do_not_clash(monkeypatch):
    mine = ports.preferred(40000)
    held = busy(mine)                                                  # "the other user" already listens on it
    try:
        assert ports.claim("mlflow", 40000)[0] != mine
    finally:
        held.close()


def test_a_dashboard_of_your_own_that_still_runs_keeps_its_port():
    want = ports.preferred(20000)
    held = busy(want)
    try:
        ports.remember("hub", want, os.getpid())                      # this process plays the running dashboard
        assert ports.claim("hub", 20000) == (want, "")                # kept, so the caller can say "already running"
    finally:
        held.close()


def test_a_saved_port_of_a_dead_process_is_used_again_when_free():
    ports.remember("hub", ports.preferred(20000) + 3, 999999)
    assert ports.claim("hub", 20000)[0] == ports.preferred(20000) + 3


def test_the_default_mlflow_port_is_no_longer_the_same_for_everybody(tmp_path):
    cfg = dashboard.DashboardConfig(store=str(tmp_path))
    assert dashboard.mlflow_port(cfg) == ports.current("mlflow", 40000) != dashboard._DEFAULT_PORT


def test_a_shell_without_the_module_is_told_why_its_command_looks_different(monkeypatch):
    monkeypatch.delenv("BHASKERA_LOGIN_HOST", raising=False)
    cfg = dashboard.DashboardConfig()
    assert "does not know the address" in dashboard.login_hint(cfg) and "--login-node" in dashboard.login_hint(cfg)
    monkeypatch.setenv("BHASKERA_LOGIN_HOST", "cluster.example.org")
    assert dashboard.login_hint(cfg) == ""
    monkeypatch.delenv("BHASKERA_LOGIN_HOST")
    assert dashboard.login_hint(dashboard.DashboardConfig(login_node="cluster.example.org")) == ""


def test_the_login_address_the_module_gave_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "_CONFIG_PATH", tmp_path / "mlflow-ui.json")
    monkeypatch.setenv("BHASKERA_LOGIN_HOST", "cluster.example.org")
    monkeypatch.setenv("BHASKERA_LOGIN_PORT", "4422")
    monkeypatch.setattr("sys.argv", ["bhaskera-dashboard", "status"])
    monkeypatch.setattr(dashboard, "cmd_status", lambda cfg: None)
    dashboard.main()
    saved = dashboard.DashboardConfig.load()
    assert saved.login_node == "cluster.example.org" and saved.login_port == 4422
    # a shell without the module now prints the same command
    monkeypatch.delenv("BHASKERA_LOGIN_HOST")
    monkeypatch.delenv("BHASKERA_LOGIN_PORT")
    assert dashboard.ssh_target(saved).endswith("@cluster.example.org") and dashboard.ssh_options(saved) == "-p 4422 "


HOSTS = ["login01", "login02", "login03", "login05"]


def test_the_login_node_with_internet_is_the_same_every_time_for_one_user(monkeypatch):
    monkeypatch.setattr(dashboard.downloads, "download_hosts", lambda env=None: HOSTS)
    assert dashboard.internet_node() == dashboard.internet_node() == HOSTS[os.getuid() % 4]
    monkeypatch.setattr(dashboard.downloads, "download_hosts", lambda env=None: [])
    assert dashboard.internet_node() == ""                                # a cluster that names none: nothing changes


def test_the_printed_command_is_one_ssh_to_any_login_node(monkeypatch, capsys):
    """The page starts wherever the address lands, so the tunnel ends on the same machine: no second hop, no socket file."""
    monkeypatch.setattr(dashboard.downloads, "download_hosts", lambda env=None: HOSTS)
    monkeypatch.setenv("BHASKERA_LOGIN_HOST", "cluster.example.org")
    monkeypatch.delenv("BHASKERA_HOPPED", raising=False)
    dashboard.cmd_ray(dashboard.DashboardConfig(), None, info=True)
    out = capsys.readouterr().out
    assert "ssh -t -L 8265:localhost:" in out and "sockets" not in out and "-t -t" not in out
    assert not any(h in out for h in HOSTS)


def test_a_page_started_by_the_laptop_command_never_moves(monkeypatch):
    """Its tunnel ends on this node, so moving to a node with internet would leave the browser with nothing."""
    monkeypatch.setattr(dashboard.downloads, "download_hosts", lambda env=None: HOSTS)
    monkeypatch.setattr(dashboard.downloads, "internet_ok", lambda *a, **k: False)
    monkeypatch.setattr(dashboard, "_this_node", lambda: "login04")
    monkeypatch.setenv("BHASKERA_MODULE", "bhaskera/1.0.0")
    monkeypatch.delenv("BHASKERA_HOPPED", raising=False)
    seen = []
    monkeypatch.setattr(dashboard.os, "execvp", lambda f, argv: seen.append(argv))
    dashboard.hop_to_internet_node(["ray", "--hub-port", "20030"])
    assert seen == []


def test_a_node_without_internet_moves_on_to_one_that_has_it(monkeypatch):
    monkeypatch.setattr(dashboard.downloads, "download_hosts", lambda env=None: HOSTS)
    monkeypatch.setattr(dashboard.downloads, "internet_ok", lambda *a, **k: False)
    monkeypatch.setattr(dashboard, "_this_node", lambda: "login04")
    monkeypatch.setenv("BHASKERA_MODULE", "bhaskera/1.0.0")
    monkeypatch.delenv("BHASKERA_HOPPED", raising=False)
    monkeypatch.setattr(dashboard.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())
    seen = []
    monkeypatch.setattr(dashboard.os, "execvp", lambda f, argv: seen.append(argv))
    dashboard.hop_to_internet_node(["ray"])
    assert seen and seen[0][-2] == HOSTS[os.getuid() % 4] and "BHASKERA_HOPPED=1" in seen[0][-1] and "bhaskera-dashboard ray" in seen[0][-1]


@pytest.mark.parametrize("why", ["stay", "has_internet", "already_moved"])
def test_it_stays_when_it_should(monkeypatch, why):
    monkeypatch.setattr(dashboard.downloads, "download_hosts", lambda env=None: HOSTS)
    monkeypatch.setattr(dashboard.downloads, "internet_ok", lambda *a, **k: why == "has_internet")
    monkeypatch.setattr(dashboard, "_this_node", lambda: "login04")
    monkeypatch.setenv("BHASKERA_MODULE", "bhaskera/1.0.0")
    monkeypatch.setenv("BHASKERA_HOPPED", "1" if why == "already_moved" else "0")
    seen = []
    monkeypatch.setattr(dashboard.os, "execvp", lambda f, argv: seen.append(argv))
    dashboard.hop_to_internet_node(["ray", "--stay"] if why == "stay" else ["ray"])
    assert seen == []


def test_an_old_dashboard_of_the_same_user_is_stopped_to_keep_the_port(monkeypatch, tmp_path):
    """A dashboard whose terminal was closed keeps its port. The next one used to take another port, and the tunnel command
    typed before then pointed at a port nobody listened on."""
    monkeypatch.setattr(ports.paths, "state_dir", lambda: tmp_path)
    state = {"busy": True, "killed": []}
    monkeypatch.setattr(ports, "is_free", lambda port: not state["busy"] if port == 20029 else True)
    monkeypatch.setattr(ports, "_holder", lambda port: 4242)
    monkeypatch.setattr(ports.os, "getuid", lambda: 80029)
    monkeypatch.setattr(ports, "_owner", lambda pid: 80029)
    monkeypatch.setattr(ports, "_cmdline", lambda pid: b"/x/bin/python\0/x/bin/bhaskera-dashboard\0ray\0")
    monkeypatch.setattr(join, "ping", lambda port: {"app": "exaai", "idle": 1})
    assert not ports.free_own_dashboard(20029) and state["killed"] == []          # somebody uses it
    monkeypatch.setattr(join, "ping", lambda port: None)
    monkeypatch.setattr(ports.os, "kill", lambda pid, sig: (state["killed"].append(pid), state.update(busy=False)))
    port, note = ports.claim("hub", 20000)
    assert port == 20029 and note == "" and state["killed"] == [4242]


def test_another_users_process_is_never_stopped(monkeypatch, tmp_path):
    monkeypatch.setattr(ports.paths, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(ports, "is_free", lambda port: port != 20029)
    monkeypatch.setattr(ports, "_holder", lambda port: 4242)
    monkeypatch.setattr(ports.os, "getuid", lambda: 80029)
    monkeypatch.setattr(ports, "_owner", lambda pid: 12345)
    monkeypatch.setattr(ports, "_cmdline", lambda pid: b"bhaskera-dashboard")
    killed = []
    monkeypatch.setattr(ports.os, "kill", lambda pid, sig: killed.append(pid))
    port, note = ports.claim("hub", 20000)
    assert port == 20030 and "used by something else" in note and killed == []


def test_a_port_with_only_lingering_connections_counts_as_free():
    """Right after a page stops, its closed connections stay in TIME_WAIT for about a minute. The port must still count as free (the
    page's own server can bind it), or a restarted page moves away from the port its tunnel command forwards to."""
    import socket
    import time
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port))
    conn, _ = srv.accept()
    conn.close()                      # the server side closes first, as when a page stops with a browser tab open
    time.sleep(0.1)
    client.close()
    srv.close()
    assert ports.is_free(port)


def test_a_port_that_something_listens_on_is_not_free():
    import socket
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    try:
        assert not ports.is_free(srv.getsockname()[1])
    finally:
        srv.close()


def test_ray_typed_on_the_cluster_only_prints_the_laptop_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dashboard, "_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "_CONFIG_PATH", tmp_path / "mlflow-ui.json")
    seen = []
    monkeypatch.setattr(dashboard, "cmd_ray", lambda cfg, job, info, *a: seen.append(info))
    monkeypatch.setattr(dashboard, "hop_to_internet_node", lambda args: seen.append("hop"))
    monkeypatch.setattr(dashboard, "cmd_join", lambda cfg, job, laptop, port, api: seen.append((port, api)))
    for argv, want in ((["ray"], [True]), (["ray", "--hub-port", "20014", "--api-port", "10014"], [(20014, 10014)]), (["ray", "--here"], ["hop", False]), (["ray", "--info"], [True])):
        seen.clear()
        monkeypatch.setattr("sys.argv", ["bhaskera-dashboard", *argv])
        dashboard.main()
        assert seen == want, argv
    monkeypatch.setattr("sys.argv", ["bhaskera-dashboard", "ray"])
    dashboard.main()
    assert "Run that command on your laptop" in capsys.readouterr().out
