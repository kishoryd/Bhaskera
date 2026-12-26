"""More or fewer copies of a shared model: the decision, the Slurm commands and the settings."""
from __future__ import annotations

import subprocess

import pytest

from bhaskera.launcher import scale, share


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_SHARE_DIR", str(tmp_path / "share"))
    (tmp_path / "share").mkdir(mode=0o700)
    scale._last_tick[0] = 0.0
    return tmp_path / "share"


SHOW = ("JobId=77 JobName=bhaskera-serve-qwen3 SubmitLine=sbatch --parsable -A proj --reservation=demo --exclude=gpu9 "
        "--time=2:00:00 serve.sbatch --model /m/Qwen3 --share helpdesk WorkDir=/home/me/kit StdOut=/x")


class Slurm:
    """Answers squeue, scontrol, sbatch and scancel like Slurm would, and keeps what it was asked."""

    def __init__(self, queued=(), refuse=False):
        self.queued, self.refuse, self.asked, self.next = set(queued), refuse, [], 90

    def __call__(self, cmd, **kw):
        self.asked.append((cmd, kw.get("cwd")))
        out, rc = "", 0
        if cmd[0] == "squeue":
            out = "\n".join(j for j in cmd[-1].split(",") if j in self.queued)
        elif cmd[0] == "scontrol":
            out = SHOW
        elif cmd[0] == "sbatch":
            rc, out = (1, "") if self.refuse else (0, str(self.next))
            self.queued.add(out)
        elif cmd[0] == "scancel":
            self.queued.discard(cmd[1])
        return subprocess.CompletedProcess(cmd, rc, out, "refused" if rc else "")


def servers(monkeypatch, rows):
    monkeypatch.setattr(scale, "servers", lambda name, now=None: [r for r in rows if r["share"] == name])
    monkeypatch.setattr(scale, "_all_servers", lambda now: rows)


def srv(job, up=True, waiting=0, running=0):
    return {"share": "helpdesk", "job": job, "up": up, "waiting": waiting, "running": running}


def test_a_copy_is_the_first_job_submitted_again_with_its_reservation_and_folder(monkeypatch):
    servers(monkeypatch, [srv("77")])
    slurm = Slurm()
    assert scale.add("helpdesk", runner=slurm, now=1000.0) == "90"
    cmd, cwd = slurm.asked[-1]
    assert cmd[:3] == ["sbatch", "--parsable", "--export=ALL,BHASKERA_COPY_OF=77"] and cwd == "/home/me/kit"
    assert "--reservation=demo" in cmd and "--exclude=gpu9" in cmd and cmd[-4:] == ["--model", "/m/Qwen3", "--share", "helpdesk"]
    assert scale.load()["helpdesk"]["added"] == ["90"] and share.read_audit()[-1]["action"] == "scale_add"


def test_the_most_copies_is_kept_and_a_refused_sbatch_says_so(monkeypatch):
    servers(monkeypatch, [srv("77")])
    scale.configure("helpdesk", low=1, high=1)
    with pytest.raises(share.ShareError, match="most allowed"):
        scale.add("helpdesk", runner=Slurm())
    scale.configure("helpdesk", high=3)
    with pytest.raises(share.ShareError, match="sbatch refused"):
        scale.add("helpdesk", runner=Slurm(refuse=True))


def test_only_copies_added_here_are_stopped_and_never_below_the_fewest(monkeypatch):
    servers(monkeypatch, [srv("77"), srv("90")])
    slurm = Slurm(queued={"90", "91"})
    with pytest.raises(share.ShareError, match="started by hand"):
        scale.remove("helpdesk", runner=slurm)
    data = scale.load()
    scale.settings(data, "helpdesk")["added"] = ["90", "91"]
    scale.save(data)
    assert scale.remove("helpdesk", runner=slurm) == "91" and ["scancel", "91"] in [c for c, _ in slurm.asked]
    scale.configure("helpdesk", low=2)
    with pytest.raises(share.ShareError, match="fewest allowed"):
        scale.remove("helpdesk", runner=slurm)


def test_settings_are_checked():
    with pytest.raises(share.ShareError):
        scale.configure("helpdesk", low=3, high=2)
    with pytest.raises(share.ShareError):
        scale.configure("bad name!")
    assert scale.configure("helpdesk", auto=True, low=1, high=6) == {"auto": True, "min": 1, "max": 6, "added": []}


def test_busy_for_a_minute_adds_a_copy_and_a_burst_does_not():
    s = {"auto": True, "min": 1, "max": 4, "added": []}
    busy = [srv("77", waiting=9, running=8)]
    assert scale.decide(s, busy, None, 1000.0)[0] == ""                  # a burst
    action, why = scale.decide(s, busy, None, 1000.0 + scale.UP_FOR_S)
    assert action == "add" and "9 requests wait" in why
    slow = {"auto": True, "min": 1, "max": 4, "added": []}
    scale.decide(slow, [srv("77", running=2)], 12.0, 0.0)
    assert scale.decide(slow, [srv("77", running=2)], 12.0, 100.0)[0] == "add"


def test_no_copy_is_added_while_one_loads_in_the_cooldown_or_at_the_most():
    busy = [srv("77", waiting=9), srv("90", up=False)]
    s = {"auto": True, "min": 1, "max": 4, "added": ["90"], "busy_since": 0.0}
    assert scale.decide(s, busy, None, 5000.0)[0] == ""                  # 90 is still loading
    s = {"auto": True, "min": 1, "max": 4, "added": [], "busy_since": 0.0, "changed": 4900.0}
    assert scale.decide(s, [srv("77", waiting=9)], None, 5000.0) == ("", "waiting after the last change")
    s = {"auto": True, "min": 1, "max": 1, "added": [], "busy_since": 0.0}
    assert scale.decide(s, [srv("77", waiting=9)], None, 5000.0)[0] == ""


def test_quiet_for_15_minutes_removes_an_added_copy_down_to_the_fewest():
    idle = [srv("77"), srv("90")]
    s = {"auto": True, "min": 1, "max": 4, "added": ["90"]}
    assert scale.decide(s, idle, None, 0.0)[0] == ""
    assert scale.decide(s, idle, None, scale.DOWN_IDLE_S)[0] == "remove"
    s = {"auto": True, "min": 2, "max": 4, "added": ["90"], "idle_since": 0.0}
    assert scale.decide(s, idle, None, 5000.0)[0] == ""


def test_tick_adds_a_copy_for_a_name_that_scales_by_itself(monkeypatch):
    servers(monkeypatch, [srv("77", waiting=20, running=8)])
    from bhaskera.launcher import monitor
    monkeypatch.setattr(monitor, "report", lambda *a, **k: {"total": {"first_slow": 1.0}})
    scale.configure("helpdesk", auto=True)
    slurm = Slurm()
    assert scale.tick(now=10_000.0, runner=slurm) == []                 # busy, but not for long yet
    assert scale.tick(now=10_010.0, runner=slurm) == []                 # the gateway looks only every TICK_S
    done = scale.tick(now=10_000.0 + scale.UP_FOR_S + 1, runner=slurm)
    assert done and "added copy 90" in done[0] and scale.load()["helpdesk"]["added"] == ["90"]


def test_overview_and_the_command(monkeypatch, capsys):
    from bhaskera.launcher import gateway
    servers(monkeypatch, [srv("77", waiting=3)])
    monkeypatch.setattr(scale, "_queued", lambda jobs, runner=None: set(jobs))
    assert scale.overview()[0] == {"name": "helpdesk", "copies": 1, "ready": 1, "waiting": 3, "auto": False, "min": 1, "max": 4, "added": []}
    assert gateway.main(["scale", "helpdesk", "--auto", "on", "--max", "3"]) == 0
    assert gateway.main(["scale"]) == 0
    out = capsys.readouterr().out
    assert "scales by itself, 1 to 3 copies" in out and "by itself" in out and "needs the gateway" in out


def test_the_page_lists_copies_and_changes_settings(monkeypatch):
    from bhaskera.launcher.tests.test_hub_share import ask
    from bhaskera.launcher import ray_hub
    servers(monkeypatch, [srv("77")])
    monkeypatch.setattr(scale, "_queued", lambda jobs, runner=None: set(jobs))
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], peer_check=lambda c, s: True)
    page = ray_hub.serve(hub, 0)
    try:
        status, d = ask(page, path="/api/scale")
        assert status == 200 and d["models"][0]["name"] == "helpdesk" and d["gateway"] is False
        status, d = ask(page, {"name": "helpdesk", "action": "settings", "auto": True, "min": "1", "max": "5"}, path="/api/scale")
        assert status == 200 and d["settings"]["auto"] is True and d["settings"]["max"] == 5
        assert ask(page, {"name": "helpdesk", "action": "remove"}, path="/api/scale")[0] == 400       # nothing added here yet
        assert ask(page, {"name": "helpdesk", "action": "explode"}, path="/api/scale")[0] == 400
        assert ask(page, {"name": "helpdesk", "action": "add"}, headers={}, path="/api/scale")[0] == 403
    finally:
        page.shutdown()
        page.server_close()


def test_requests_held_in_the_gateway_count_as_waiting(monkeypatch):
    """The gateway gives each copy only so many answers at once; the rest wait in the gateway, not in vLLM."""
    import threading
    import time
    from bhaskera.launcher import gateway
    recs = [{"id": "77", "share": "helpdesk", "host": "x", "port": 1, "started": 1}]
    pool = gateway.Pool(per_endpoint=1, find=lambda: recs)
    pool._healthy = lambda e: True
    pool.refresh()
    first = pool.take("helpdesk", set())
    held = [threading.Thread(target=lambda: pool.give_back(pool.take("helpdesk", set())), daemon=True) for _ in range(5)]
    for t in held:
        t.start()
    for _ in range(100):
        if pool.queued() == {"helpdesk": 5}:
            break
        time.sleep(0.02)
    assert pool.queued() == {"helpdesk": 5}
    share.save_gateway({"pid": 1, "node": "elsewhere", "queued": pool.queued()})
    assert scale.queued("helpdesk") == 5 and scale.queued("coder") == 0
    s = scale.settings({}, "helpdesk")
    busy = [srv("77", running=1)]                                         # vLLM itself has nothing waiting
    scale.decide(s, busy, None, 0.0, held=5)
    assert scale.decide(s, busy, None, scale.UP_FOR_S, held=5) == ("add", "5 requests wait for 1 copy")
    servers(monkeypatch, busy)
    assert scale.overview()[0]["waiting"] == 5
    pool.give_back(first)
    for t in held:
        t.join(5)
    assert pool.queued() == {}
