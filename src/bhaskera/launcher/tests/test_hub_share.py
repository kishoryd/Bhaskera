"""The dashboard's API access page: what it shows, what it changes, and who may ask."""
from __future__ import annotations

import http.client
import json
import os
import time

import pytest

from bhaskera.launcher import gateway, hub_ui, launch, ray_hub, share


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_SHARE_DIR", str(tmp_path / "share"))
    return tmp_path / "share"


@pytest.fixture
def page():
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], peer_check=lambda c, s: True)
    hub.state_provider = lambda: {}
    srv = ray_hub.serve(hub, 0)
    yield srv
    srv.shutdown()
    srv.server_close()


OURS = {"X-Requested-With": "bhaskera"}


def ask(srv, form=None, headers=OURS, path="/api/share"):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
    c.request("GET" if form is None else "POST", path, None if form is None else json.dumps(form), {"Host": f"localhost:{srv.server_port}", **headers})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, (json.loads(body) if r.getheader("Content-Type", "").startswith("application/json") else body.decode())


def test_looking_at_the_page_creates_nothing(page, folder):
    status, d = ask(page)
    assert status == 200 and d["used"] is False and d["people"] == [] and not folder.exists()
    assert "API access" in ask(page, path="/access")[1]


def test_a_person_from_adding_to_removing(page):
    status, d = ask(page, {"action": "add", "name": "asha", "label": "laptop", "days": "30", "rpm": 5, "models": ["helpdesk"]})
    assert status == 200 and share.well_formed(d["key"])
    everything = json.dumps(ask(page)[1])
    p = json.loads(everything)["people"][0]
    assert d["key"] not in everything and share.key_hash(d["key"]) not in everything      # neither the key nor its hash reaches the page again
    assert p["limits"]["rpm"] == 5 and p["models"] == ["helpdesk"] and 29 < (p["keys"][0]["expires"] - time.time()) / 86400 <= 30
    assert ask(page, {"action": "limits", "name": "asha", "rpm": 0, "models": []})[0] == 200
    second = ask(page, {"action": "key", "name": "asha", "label": "site", "days": "0", "networks": ["10.0.0.0/8"]})[1]
    rotated = ask(page, {"action": "rotate", "key": second["id"]})[1]
    assert share.well_formed(rotated["key"]) and rotated["id"] != second["id"]
    assert ask(page, {"action": "revoke", "key": rotated["id"]})[0] == 200
    assert ask(page, {"action": "off", "name": "asha"})[0] == 200
    p = ask(page)[1]["people"][0]
    assert p["enabled"] is False and p["limits"]["rpm"] == 0 and {k["id"]: k["state"] for k in p["keys"]}[rotated["id"]] == "revoked"
    assert ask(page, {"action": "remove", "name": "asha"})[0] == 200
    d = ask(page)[1]
    assert d["people"] == [] and d["changes"][0]["action"] == "user removed"


@pytest.mark.parametrize("form", [{"action": "add", "name": "bad name"}, {"action": "add", "name": "x", "rpm": "many"}, {"action": "add", "name": "x", "days": -1},
                                  {"action": "add", "name": {"a": 1}}, {"action": "limits", "name": "nobody", "rpm": 1}, {"action": "revoke", "key": "key_x"}, {"action": "nothing"}, {}])
def test_wrong_input_is_refused_and_changes_nothing(page, form):
    status, d = ask(page, form)
    assert status == 400 and d["error"] and share.load_users() == {}


def test_other_web_sites_cannot_change_access(page):
    assert ask(page, {"action": "add", "name": "x"}, headers={})[0] == 403
    assert ask(page, {"action": "add", "name": "x"}, headers={**OURS, "Origin": "https://evil.example"})[0] == 403
    assert share.load_users() == {}


def test_only_real_changes_are_logged():
    share.add_user("asha")
    share.change_user("asha", rpm=share.LIMITS["rpm"], tpm=500, models=[])
    share.change_user("asha", tpm=500)
    changes = [e for e in share.read_audit() if e["action"] == "user changed"]
    assert len(changes) == 1 and changes[0]["tpm"] == 500 and "rpm" not in changes[0] and "models" not in changes[0]


def test_use_per_day_and_per_person(page):
    now = time.time()
    share.add_user("asha")
    share.record_use("asha", "k", "m", 10, 5, 1, 200, "1", "r")
    share.record_use("asha", "k", "m", 100, 50, 1, 502, "1", "r", now=now - 3 * 86400)
    d = ask(page)[1]
    assert len(d["days"]) == 30 and d["days"][-1]["in"] == 10 and d["days"][-4]["errors"] == 1
    assert d["people"][0]["today"]["tokens"] == 15 and d["people"][0]["month"]["tokens"] == 165


def test_two_models_under_one_name_are_pointed_out(page):
    d = share.root() / "endpoints"
    d.mkdir()
    for job, model in (("1", "a"), ("2", "b")):
        (d / f"{job}.json").write_text(json.dumps({"id": job, "share": "helpdesk", "host": "n1", "port": 1, "model": model, "adapter": None, "started": 1, "seen": time.time()}))
    m = ask(page)[1]["models"][0]
    assert m["mixed"] is True and [s["up"] for s in m["servers"]] == [None, None]


def test_gateway_started_and_stopped_from_the_page(page, capsys):
    port = _free()
    status, d = ask(page, {"action": "start", "port": port})
    assert (status, d) == (200, {"ok": True})
    try:
        g = ask(page)[1]["gateway"]
        assert g["port"] == port and g["private"] and g["here"]
        assert ask(page, {"action": "start"})[0] == 400                              # one gateway at a time
        assert gateway.main(["run", "--port", str(_free())]) == 1 and "already runs" in capsys.readouterr().out
    finally:
        assert ask(page, {"action": "stop"})[0] == 200
    assert ask(page)[1]["gateway"] is None and ask(page, {"action": "stop"})[0] == 400


@pytest.mark.parametrize("how", ["page", "terminal"])
def test_gateway_on_another_login_node_is_stopped_from_here(page, monkeypatch, capsys, how):
    assert ask(page, {"action": "start", "port": _free()})[0] == 200
    real = share.gateway_state()
    try:
        monkeypatch.setattr(share.socket, "gethostname", lambda: "another-login-node")
        monkeypatch.setattr(share.os, "kill", lambda *a: pytest.fail("a process number of another node was used here"))
        g = ask(page)[1]["gateway"]
        assert g["here"] is False and g["stops"] is True
        if how == "page":
            assert ask(page, {"action": "stop"})[0] == 200
        else:
            assert gateway.main(["stop"]) == 0 and real["node"] in capsys.readouterr().out
        assert ask(page)[1]["gateway"] is None and not (share.root() / "gateway-stop.json").exists()
        assert gateway.main(["stop"]) == 1
    finally:
        monkeypatch.undo()
        if share._runs_here(real["pid"]):
            os.kill(real["pid"], 9)


def test_a_stop_request_is_only_for_the_gateway_it_names():
    record = {"pid": 5, "node": "n1", "started": 10.5}
    assert not share.stop_asked(record)
    (share.root() / "gateway-stop.json").write_text(json.dumps(record))
    assert share.stop_asked({**record, "port": 1})
    assert not any(share.stop_asked({**record, **new}) for new in ({"pid": 6}, {"node": "n2"}, {"started": 11.0}))


def test_a_gateway_that_cannot_be_asked_says_where_to_stop_it(page):
    share.save_gateway({"pid": 5, "node": "far-node", "host": "127.0.0.1", "port": 1, "started": 1.0})       # started by an older version
    assert not ask(page)[1]["gateway"]["stops"]
    status, d = ask(page, {"action": "stop"})
    assert status == 400 and "far-node" in d["error"] and not (share.root() / "gateway-stop.json").exists()


def test_a_stale_gateway_file_never_stops_another_program(page):
    import socket
    share.save_gateway({"pid": os.getpid(), "node": socket.gethostname(), "host": "127.0.0.1", "port": 1})      # the number now belongs to this test run
    assert share.gateway_state() is None and ask(page, {"action": "stop"})[0] == 400


def _free():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_share_name_in_the_start_form():
    launcher = object.__new__(launch.Launcher)
    launcher._env = {"BHASKERA_VLLM_PYTHON": __import__("sys").executable}
    args = launch.Launcher._serve_engine_args(launcher, {"share": "helpdesk", "engine": "vllm"})
    assert args == ["--engine", "vllm", "--share", "helpdesk"]
    for bad in ("--help", "a b", ["x"], "x;y"):
        with pytest.raises(launch.LaunchError):
            launch.Launcher._serve_engine_args(launcher, {"share": bad, "engine": "vllm"})
    for field in ("f-share", "f-servers", "f-gpus", "f-srestart"):
        assert field in hub_ui.INDEX_HTML


def test_the_share_name_is_read_from_the_command_that_started_the_job():
    from types import SimpleNamespace as NS
    from bhaskera.launcher import hub_state
    said = lambda text: lambda *a, **k: NS(stdout=text)
    assert hub_state.share_name("7", said("sbatch --comment=bhaskera-serve serve.sbatch --model /m/Qwen --share sample_API --gpus 2\n")) == "sample_API"
    assert hub_state.share_name("7", said("sbatch serve.sbatch --model /m/x --shared-other\n")) == ""
    assert hub_state.share_name("7", said("")) is None                  # not in the accounts yet

    def broken(*a, **k):
        raise OSError("no sacct")
    assert hub_state.share_name("7", broken) is None


def test_the_page_is_told_which_endpoints_are_shared_and_slurm_is_asked_once(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS
    from bhaskera.launcher import hub_state
    asked, answer, now = [], [None], [1000.0]
    monkeypatch.setattr(hub_state, "share_name", lambda j: asked.append(j) or answer[0])
    b = hub_state.StateBuilder(NS(links=lambda: []), str(tmp_path), "me", clock=lambda: now[0])
    assert b._share_of("7") == "" and b._share_of("7") == "" and asked == ["7"]
    now[0] += 30
    answer[0] = "helpdesk"
    assert [b._share_of("7") for _ in range(3)] == ["helpdesk"] * 3 and asked == ["7", "7"]


def test_tunnel_prints_the_laptop_command_for_the_gateway(monkeypatch, capsys):
    from bhaskera.launcher import dashboard
    monkeypatch.setattr(dashboard.DashboardConfig, "load", classmethod(lambda cls: cls(login_node="login01", user="asha", login_port=22)))
    monkeypatch.setattr(share, "gateway_state", lambda: {"node": "login02", "port": 8444, "tls": False})
    assert gateway.main(["tunnel"]) == 0
    out = capsys.readouterr().out
    assert "asha@login01" in out and "login02" in out and "localhost:8444" in out and "http://localhost:8443/v1" in out
    monkeypatch.setattr(share, "gateway_state", lambda: None)              # another account cannot read the gateway's file
    assert gateway.main(["tunnel"]) == 1 and "--node <login node>" in capsys.readouterr().out
    assert gateway.main(["tunnel", "--node", "login01", "--port", "8450"]) == 0
    out = capsys.readouterr().out
    assert "-L 8443:localhost:8450 asha@login01" in out and "https if the gateway has a certificate" in out
