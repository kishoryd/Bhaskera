"""bhaskera-dashboard ray: command lines, ports and job selection. No Slurm or network needed."""
from __future__ import annotations

import pytest

from bhaskera.launcher import dashboard


@pytest.fixture(autouse=True)
def _no_site_settings(monkeypatch, tmp_path):
    """These tests must not depend on the shell they run in (the module sets BHASKERA_LOGIN_*) or on settings saved in ~/.bhaskera."""
    for var in ("BHASKERA_LOGIN_HOST", "BHASKERA_LOGIN_PORT", "BHASKERA_MODULE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(dashboard, "_CONFIG_DIR", tmp_path / ".bhaskera")
    monkeypatch.setattr(dashboard, "_CONFIG_PATH", tmp_path / ".bhaskera" / "mlflow-ui.json")
    monkeypatch.setattr(dashboard.ports.paths, "state_dir", lambda *a, **k: tmp_path)    # nor on the ports a real dashboard of yours remembers
    monkeypatch.setattr(dashboard.ports, "is_free", lambda port: True)                   # nor on which ports are busy on this machine
    monkeypatch.delenv("BHASKERA_WORKDIR", raising=False)                                # nor on a run folder of the person running them
    monkeypatch.setattr(dashboard.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.chdir(tmp_path)


def _cfg(login_node="paramrudra.cdacb.in", user="dlapp", login_port=4422):
    c = dashboard.DashboardConfig()
    c.login_node, c.user, c.login_port = login_node, user, login_port
    return c


def _job(id_, state="RUNNING", nodes="cbgpu[0241-0245]", comment="bhaskera", name="train", reason="None"):
    return {"id": id_, "name": name, "state": state, "nodes": nodes, "reason": reason, "comment": comment}


def test_my_jobs_parses_squeue(monkeypatch):
    monkeypatch.setattr(dashboard, "_slurm", lambda cmd: "128783|qwen|RUNNING|cbgpu[0241-0245]|None|bhaskera\n"
                                                         "128790|other|PENDING||Priority|\n |bad\n")
    jobs = dashboard.my_jobs()
    assert [(j["id"], j["state"], j["comment"]) for j in jobs] == [("128783", "RUNNING", "bhaskera"),
                                                                    ("128790", "PENDING", "")]
    assert jobs[1]["reason"] == "Priority"


def test_head_node(monkeypatch):
    monkeypatch.setattr(dashboard, "_slurm", lambda cmd: "cbgpu0241\ncbgpu0242\n")
    assert dashboard.head_node("cbgpu[0241-0242]") == "cbgpu0241"
    monkeypatch.setattr(dashboard, "_slurm", lambda cmd: "")
    assert dashboard.head_node("cbgpu[0241-0245]") == "cbgpu0241"
    assert dashboard.head_node("cbgpu[0100,0105-0107]") == "cbgpu0100"
    assert dashboard.head_node("cbgpu0300") == "cbgpu0300"


def test_ports_are_per_user_and_stable(monkeypatch):
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80029)
    assert dashboard.hub_port() == 20029
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80030)
    assert dashboard.hub_port() == 20030


def test_laptop_command_is_fixed_and_contains_no_node(monkeypatch):
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80029)
    monkeypatch.setenv("BHASKERA_MODULE", "bhaskera/1.1.0")
    cmd = dashboard.laptop_command(_cfg())
    assert cmd == ('ssh -p 4422 -t -L 8265:localhost:20029 -L 8443:localhost:10029 dlapp@paramrudra.cdacb.in '
                   '"bash -lc \'module load bhaskera/1.1.0 && bhaskera-dashboard ray --hub-port 20029 --api-port 10029\'"')
    assert "cbgpu" not in cmd


def test_forward_command_links_both_ports_to_the_head():
    cmd = dashboard.forward_command("cbgpu0241", 20029, 30029)
    assert cmd[0] == "ssh" and cmd[-1] == "cbgpu0241"
    assert "20029:localhost:8265" in cmd and "30029:localhost:3000" in cmd
    assert "ExitOnForwardFailure=yes" in cmd


def test_info_prints_the_command_and_nothing_else(monkeypatch, capsys):
    monkeypatch.setattr(dashboard, "my_jobs", lambda: pytest.fail("must not look for jobs"))
    dashboard.cmd_ray(_cfg(), None, info=True)
    out = capsys.readouterr().out
    assert "bhaskera-dashboard ray" in out and "http://localhost:8265" in out and "localhost:3000" not in out


class _FakeProc:
    def __init__(self, cmd):
        self.cmd, self.returncode, self._polls = cmd, None, 0

    def poll(self):
        self._polls += 1
        if self._polls > 2:
            self.returncode = 0
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return 0


def test_close_orphan_runs_marks_runs_of_finished_jobs(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    store = tmp_path / "runs"
    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{store}")
    exp = client.create_experiment("bhaskera")
    gone = client.create_run(exp, tags={"slurm_job": "11"}).info.run_id
    alive = client.create_run(exp, tags={"slurm_job": "22"}).info.run_id
    untagged = client.create_run(exp).info.run_id
    monkeypatch.setattr(dashboard, "_active_job_ids", lambda: {"22"})
    cfg = dashboard.DashboardConfig()
    cfg.store = str(store)
    assert dashboard.close_orphan_runs(cfg) == 1
    assert client.get_run(gone).info.status == "KILLED"
    assert client.get_run(alive).info.status == "RUNNING"
    assert client.get_run(untagged).info.status == "RUNNING"
    monkeypatch.setattr(dashboard, "_active_job_ids", lambda: None)   # Slurm unavailable: change nothing
    assert dashboard.close_orphan_runs(cfg) == 0


def test_ssh_target_and_options(monkeypatch):
    monkeypatch.setenv("USER", "bob")
    monkeypatch.setenv("BHASKERA_LOGIN_HOST", "paramrudra")
    monkeypatch.delenv("BHASKERA_LOGIN_PORT", raising=False)
    assert dashboard.ssh_target(_cfg(login_node="", user="")) == "bob@paramrudra"
    assert dashboard.ssh_target(_cfg(login_node="gateway", user="alice")) == "alice@gateway"
    assert dashboard.ssh_options(_cfg(login_port=0)) == ""
    assert dashboard.ssh_options(_cfg(login_port=4422)) == "-p 4422 "
    monkeypatch.setenv("BHASKERA_LOGIN_PORT", "4422")
    assert dashboard.ssh_options(_cfg(login_port=0)) == "-p 4422 "
    monkeypatch.setenv("BHASKERA_LOGIN_PORT", "not-a-number")
    assert dashboard.ssh_options(_cfg(login_port=0)) == ""


def test_mlflow_tunnel_ends_on_the_node_the_page_runs_on(capsys, monkeypatch):
    monkeypatch.setattr(dashboard, "_this_node", lambda: "login01")
    cfg = _cfg(login_node="paramrudra.cdacb.in", user="dlapp", login_port=4422)
    cfg.port = 5055
    dashboard._print_tunnel(cfg)
    hop = f"{dashboard.os.path.expanduser('~')}/.bhaskera/sockets/hop-5055.sock"
    out = capsys.readouterr().out
    assert f'ssh -p 4422 -t -t -L 5055:{hop} dlapp@paramrudra.cdacb.in "mkdir -p -m 700 ~/.bhaskera/sockets && ssh -t -t -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -L {hop}:localhost:5055 login01"' in out
    cfg.login_node, cfg.login_port = "login01", 0                       # the address already is this node: one hop
    dashboard._print_tunnel(cfg)
    assert "ssh -L 5055:localhost:5055 dlapp@login01" in capsys.readouterr().out


def test_ray_command_can_be_pinned_to_a_login_node(monkeypatch):
    monkeypatch.setenv("BHASKERA_MODULE", "bhaskera/1.0.0")
    cfg = _cfg(login_node="paramrudra.cdacb.in", user="dlapp", login_port=4422)
    port = dashboard.hub_port()
    plain = dashboard.laptop_command(cfg)
    assert plain.startswith(f"ssh -p 4422 -t -L 8265:localhost:{port} -L 8443:localhost:{dashboard.api_port()} dlapp@paramrudra.cdacb.in ")
    pinned = dashboard.laptop_command(cfg, node="login01")
    hop, api = (f"{dashboard.os.path.expanduser('~')}/.bhaskera/sockets/hop-{p}.sock" for p in (port, dashboard.api_port()))
    assert pinned.startswith(f"ssh -p 4422 -t -t -L 8265:{hop} -L 8443:{api} dlapp@paramrudra.cdacb.in \"mkdir -p -m 700 ~/.bhaskera/sockets && ssh -t -t -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -L {hop}:localhost:{port} -L {api}:localhost:{dashboard.api_port()} login01 ")
    assert "module load bhaskera/1.0.0 && bhaskera-dashboard ray" in pinned and "ssh -J" not in pinned


def test_ssh_config_block(monkeypatch):
    monkeypatch.setenv("BHASKERA_LOGIN_HOST", "login.example.org")
    monkeypatch.setenv("BHASKERA_LOGIN_PORT", "4422")
    monkeypatch.setenv("BHASKERA_MODULE", "bhaskera/1.1.0")
    monkeypatch.setenv("USER", "alice")
    block = dashboard.ssh_config_block(dashboard.DashboardConfig())
    assert "Host bhaskera-ray" in block
    assert "HostName login.example.org" in block and "User alice" in block and "Port 4422" in block
    assert "LocalForward 8265 localhost:" in block and f"LocalForward 8443 localhost:{dashboard.api_port()}" in block and block.count("LocalForward") == 2
    assert "module load bhaskera/1.1.0" in block and "ServerAliveInterval 30" in block


def test_remote_command_without_module_uses_tool_path(monkeypatch):
    monkeypatch.delenv("BHASKERA_MODULE", raising=False)
    monkeypatch.setattr(dashboard.shutil, "which", lambda name: "/home/u/venv/bin/bhaskera-dashboard")
    assert dashboard._remote_command() == "bash -lc '/home/u/venv/bin/bhaskera-dashboard ray'"


def test_mlflow_port_is_per_user_unless_chosen(monkeypatch):
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80029)
    cfg = dashboard.DashboardConfig()
    assert dashboard.mlflow_port(cfg) == 40029
    cfg.port = 5055
    assert dashboard.mlflow_port(cfg) == 5055


def test_ensure_mlflow_starts_it_once(monkeypatch, capsys):
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80029)
    started = []
    monkeypatch.setattr(dashboard, "_read_pid", lambda: None)
    monkeypatch.setattr(dashboard, "cmd_start", lambda c, show_tunnel=True: started.append(c.port))
    dashboard.ensure_mlflow(dashboard.DashboardConfig())
    assert started == [40029]
    monkeypatch.setattr(dashboard, "_read_pid", lambda: 123)
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: True)
    dashboard.ensure_mlflow(dashboard.DashboardConfig())
    assert started == [40029] and "MLflow is running" in capsys.readouterr().out


def test_the_api_is_left_out_when_the_page_uses_its_port_on_the_laptop():
    taken = dashboard.laptop_command(_cfg(), local_port=8443)
    assert taken.count("-L ") == 1 and "--api-port" not in taken


def test_hub_jobs_are_the_running_bhaskera_jobs_or_the_one_asked_for():
    jobs = [_job("1", comment=""), _job("2"), _job("3", state="PENDING", nodes=""), _job("4", comment="other"),
            _job("5")]
    assert [j["id"] for j in dashboard.hub_jobs(jobs)] == ["2", "5"]
    assert [j["id"] for j in dashboard.hub_jobs(jobs, "4")] == ["4"]       # any running job, by id
    assert dashboard.hub_jobs(jobs, "3") == []                              # queued: nothing to link yet


def test_mlflow_page_state():
    assert dashboard.mlflow_page_state(1, fetch=lambda p: (200, b"<html>MLflow</html>")) is True
    assert dashboard.mlflow_page_state(1, fetch=lambda p: (200, b"Unable to display MLflow UI - landing page (index.html) not found.")) is False
    assert dashboard.mlflow_page_state(1, fetch=lambda p: (500, b"error")) is False
    assert dashboard.mlflow_page_state(1, fetch=lambda p: (_ for _ in ()).throw(OSError("refused"))) is None


def test_a_broken_mlflow_on_the_port_is_left_alone_and_a_new_one_starts_elsewhere(monkeypatch, tmp_path, capsys):
    started = []
    monkeypatch.setattr(dashboard, "_read_pid", lambda: None)
    monkeypatch.setattr(dashboard, "close_orphan_runs", lambda cfg: 0)
    monkeypatch.setattr(dashboard, "mlflow_page_state", lambda port, fetch=None: False)
    monkeypatch.setattr(dashboard.ray_hub, "free_port", lambda: 45678)
    monkeypatch.setattr(dashboard, "cmd_start", lambda cfg, show_tunnel=True: started.append((cfg.port, cfg.host)))
    cfg = _cfg(login_node="x", user="u")
    cfg.port = 5055
    dashboard.ensure_mlflow(cfg)
    assert started == [(45678, "127.0.0.1")] and "does not work" in capsys.readouterr().out
    assert dashboard.mlflow_port(cfg) == 45678, "the hub follows the new port"


def test_a_working_mlflow_on_the_port_is_reused(monkeypatch, capsys):
    started = []
    monkeypatch.setattr(dashboard, "_read_pid", lambda: None)
    monkeypatch.setattr(dashboard, "close_orphan_runs", lambda cfg: 0)
    monkeypatch.setattr(dashboard, "mlflow_page_state", lambda port, fetch=None: True)
    monkeypatch.setattr(dashboard, "cmd_start", lambda cfg, show_tunnel=True: started.append(cfg.port))
    cfg = _cfg(login_node="x", user="u")
    cfg.port = 5055
    dashboard.ensure_mlflow(cfg)
    assert started == [5055] and "does not work" not in capsys.readouterr().out


def test_the_middle_hop_is_a_socket_only_you_can_open():
    """A port on the first login node could be opened by every user of that node, and reached your page through your own tunnel;
    a socket file in ~/.bhaskera/sockets (created 0600 by ssh, in a 0700 folder) only by you."""
    cfg = _cfg(login_node="paramrudra.cdacb.in", user="dlapp", login_port=4422)
    cmd = dashboard.tunnel_command(cfg, 8265, 20029, node="login01")
    assert ".bhaskera/sockets/hop-20029.sock" in cmd and "-L 8265:/" in cmd and "localhost:4" not in cmd


def test_a_recorded_mlflow_that_shows_no_page_is_replaced(monkeypatch, capsys):
    """The pid file named an old MLflow (started from a source checkout, so it has no web files) that was still alive:
    the page used to say "MLflow is running" and send you to its error text. Now a new one is started on a free port."""
    started, cleared = [], []
    monkeypatch.setattr(dashboard, "_read_pid", lambda: 123)
    monkeypatch.setattr(dashboard, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(dashboard, "_clear_pid", lambda: cleared.append(True))
    monkeypatch.setattr(dashboard, "close_orphan_runs", lambda cfg: 0)
    monkeypatch.setattr(dashboard, "mlflow_page_state", lambda port, fetch=None: False)
    monkeypatch.setattr(dashboard.ray_hub, "free_port", lambda: 45678)
    monkeypatch.setattr(dashboard, "cmd_start", lambda cfg, show_tunnel=True: started.append(cfg.port))
    cfg = _cfg(login_node="x", user="u")
    cfg.port = 5055
    dashboard.ensure_mlflow(cfg)
    out = capsys.readouterr().out
    assert started == [45678] and cleared and "does not work" in out and "MLflow is running" not in out


def test_the_page_listens_on_the_port_the_typed_command_forwards_to(monkeypatch, capsys, tmp_path):
    """A tunnel command typed earlier names its port. The page must use exactly that port (stopping an old page of the user's that holds
    it), so the browser never gets 'Connection refused' from a port that moved."""
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80029)
    monkeypatch.setattr(dashboard.ports.paths, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(dashboard, "ensure_mlflow", lambda cfg: None)
    monkeypatch.setattr(dashboard, "_make_hub", lambda *a, **k: type("Hub", (), {"mlflow_port": None})())
    monkeypatch.setattr(dashboard, "_watch", lambda *a, **k: None)
    served = []
    monkeypatch.setattr(dashboard.ray_hub, "serve", lambda hub, port: served.append(port) or type("S", (), {"shutdown": lambda self: None})())
    freed = []
    monkeypatch.setattr(dashboard.ports, "is_free", lambda port: False if port == 20030 and not freed else True)
    monkeypatch.setattr(dashboard.ports, "free_own_dashboard", lambda port: freed.append(port) or True)
    dashboard.cmd_ray(_cfg(), None, wanted_port=20030)
    assert served == [20030] and freed == [20030]
    out = capsys.readouterr().out
    assert "ssh " not in out and "localhost:8265" in out      # started by the laptop command: it is not printed again


def test_a_port_held_by_someone_else_is_reported_with_the_command_that_fits(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80029)
    monkeypatch.setattr(dashboard.ports.paths, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(dashboard.ports, "is_free", lambda port: port != 20030)
    monkeypatch.setattr(dashboard.ports, "free_own_dashboard", lambda port: False)
    with pytest.raises(SystemExit):
        dashboard.cmd_ray(_cfg(), None, wanted_port=20030)
    out = capsys.readouterr()
    assert "--hub-port 20029" in out.out and "20030" in out.err and "Ctrl-C" in out.err


def test_the_page_starts_without_mlflow_and_starts_it_on_the_first_visit(monkeypatch, capsys, tmp_path):
    """Most visits never open MLflow, so the page listens at once without it; the first visit to MLflow's pages starts it."""
    import types
    monkeypatch.setattr(dashboard.os, "getuid", lambda: 80029)
    monkeypatch.setattr(dashboard.ports.paths, "state_dir", lambda: tmp_path)
    order = []
    hub = types.SimpleNamespace(mlflow_port=None)

    def mlflow(cfg):
        order.append("mlflow")
        return types.SimpleNamespace(poll=lambda: None, terminate=lambda: order.append("stopped")), "/home/u/.bhaskera/sockets/n-mlflow.sock"

    monkeypatch.setattr(dashboard, "start_private_mlflow", mlflow)
    monkeypatch.setattr(dashboard, "_warm_mlflow", lambda sock: None)
    monkeypatch.setattr(dashboard, "_make_hub", lambda *a, **k: hub)

    def visit(*a, **k):                                              # somebody opens MLflow while the page runs
        assert order == ["serve"] and hub.mlflow_port is None
        hub.mlflow_demand.touch()
        _until(lambda: hub.mlflow_port)
    monkeypatch.setattr(dashboard, "_watch", visit)
    monkeypatch.setattr(dashboard.ray_hub, "serve", lambda h, port: order.append("serve") or object())
    dashboard.cmd_ray(_cfg(), None)
    assert order == ["serve", "mlflow", "stopped"]                   # listening first; MLflow on the visit; stopped with the page
    assert hub.mlflow_port == "/home/u/.bhaskera/sockets/n-mlflow.sock"     # a socket file only you can open


class _FakeProc:
    def __init__(self):
        self.alive, self.terminated = True, 0

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.terminated += 1
        self.alive = False


def _demand(idle_s=60.0):
    import types
    now, started = [0.0], []

    def start(cfg):
        started.append(_FakeProc())
        return started[-1], f"/s/{len(started)}.sock"
    hub = types.SimpleNamespace(mlflow_port=None)
    d = dashboard.MlflowOnDemand(None, hub, idle_s=idle_s, start=start, clock=lambda: now[0], check_every=3600)
    return d, hub, now, started


def _until(cond):
    import threading
    for _ in range(300):
        if cond():
            return
        threading.Event().wait(0.01)
    raise AssertionError("timed out")


def test_mlflow_on_demand_starts_once_and_stops_when_idle(monkeypatch):
    monkeypatch.setattr(dashboard, "_warm_mlflow", lambda sock: None)
    d, hub, now, started = _demand()
    for _ in range(5):
        d.touch()                                    # many requests at once start one MLflow
    _until(lambda: hub.mlflow_port)
    assert len(started) == 1 and hub.mlflow_port == "/s/1.sock"
    now[0] = 59
    assert d.check_idle() is False and hub.mlflow_port
    d.touch()                                        # a visit keeps it running
    now[0] = 100
    assert d.check_idle() is False
    now[0] = 160
    assert d.check_idle() is True and hub.mlflow_port is None and started[0].terminated == 1
    d.touch()                                        # the next visit starts it again
    _until(lambda: hub.mlflow_port)
    assert len(started) == 2 and hub.mlflow_port == "/s/2.sock"
    started[1].alive = False                         # it ended by itself: the next visit starts a new one
    d.touch()
    _until(lambda: hub.mlflow_port == "/s/3.sock")
    d.stop()
    assert started[2].terminated == 1


def test_mlflow_on_demand_survives_a_failed_start(monkeypatch, capsys):
    import types
    hub = types.SimpleNamespace(mlflow_port=None)
    d = dashboard.MlflowOnDemand(None, hub, idle_s=60, start=lambda cfg: None, check_every=3600)
    d.touch()
    _until(lambda: not d.starting)
    assert hub.mlflow_port is None and "could not be started" in capsys.readouterr().out
    d.stop()


def test_mlflow_runs_as_one_process_when_it_is_in_this_environment(tmp_path):
    import os
    import sys
    exe = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "mlflow")
    cmd, _ = dashboard.mlflow_ui_command(exe, tmp_path, ["--host", "127.0.0.1"], cached=False)
    assert cmd[:3] == [sys.executable, "-m", "bhaskera.launcher.mlflow_exec"] and "ui" not in cmd
    cmd, _ = dashboard.mlflow_ui_command("/elsewhere/bin/mlflow", tmp_path, [], cached=False)
    assert cmd[:2] == ["/elsewhere/bin/mlflow", "ui"]


def test_the_laptop_command_and_the_move_keep_the_run_folder(monkeypatch, tmp_path):
    run = tmp_path / "work-1"
    run.mkdir()
    (run / "submit.sh").write_text("")
    monkeypatch.setenv("BHASKERA_WORKDIR", str(run))
    monkeypatch.setenv("BHASKERA_MODULE", "bhaskera/1.0.0")
    assert dashboard._remote_command(20001) == f"bash -lc 'module load bhaskera/1.0.0 && bhaskera-dashboard ray --hub-port 20001 --workdir {run}'"
    odd = tmp_path / "it's here"
    odd.mkdir()
    (odd / "submit.sh").write_text("")
    monkeypatch.setenv("BHASKERA_WORKDIR", str(odd))                       # cannot go inside the quotes: left out
    assert "--workdir" not in dashboard._remote_command(20001)


def test_workdir_sets_up_a_new_folder_and_refuses_a_full_one(monkeypatch, tmp_path):
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "submit.sh").write_text("#!/bin/bash\n")
    monkeypatch.setenv("BHASKERA_KIT", str(kit))
    monkeypatch.delenv("BHASKERA_WORKDIR", raising=False)
    new = dashboard._use_workdir(str(tmp_path / "fresh"))
    assert (new / "submit.sh").is_file() and dashboard.os.environ["BHASKERA_WORKDIR"] == str(new)
    full = tmp_path / "full"
    full.mkdir()
    (full / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit):
        dashboard._use_workdir(str(full))
