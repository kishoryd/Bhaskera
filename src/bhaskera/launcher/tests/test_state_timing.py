"""The page's state: slow lookups never hold up a refresh, overlapping refreshes share one lookup, and every part is timed."""
from __future__ import annotations

import threading
import time

from bhaskera.launcher import hub_state


class _Hub:
    def links(self):
        return []


def _builder(**kw):
    kw = {"list_jobs": lambda: [], "job_files": lambda j: {}, "bad_nodes": lambda: {}, "partitions": lambda k: [], **kw}
    return hub_state.StateBuilder(_Hub(), "/nonexistent-store", "u", **kw)


def test_overlapping_lookups_ask_once():
    calls, gate = [], threading.Event()

    def slow():
        calls.append(1)
        gate.wait(5)
        return ["x"]
    sb = _builder()
    out = []
    threads = [threading.Thread(target=lambda: out.append(sb._cached("k", 30, slow))) for _ in range(5)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(5)
    assert calls == [1] and out == [["x"]] * 5


def test_a_slow_ended_list_never_holds_up_the_page(monkeypatch):
    now, gate, calls = [1000.0], threading.Event(), []

    def ended():
        calls.append(1)
        if len(calls) > 1:
            gate.wait(5)                                 # the second look is slow
        return [{"id": str(len(calls)), "name": "bhaskera-train-a", "state": "COMPLETED", "workdir": "", "kind": "train"}]
    sb = _builder(list_ended=ended, clock=lambda: now[0])
    monkeypatch.setattr(hub_state, "hidden_jobs", lambda: set())
    first = sb.build()
    assert [j["id"] for j in first["ended"]] == ["1"]   # the first answer was quick, so the page waited for it
    now[0] += 31
    t = time.perf_counter()
    again = sb.build()
    assert time.perf_counter() - t < 1 and [j["id"] for j in again["ended"]] == ["1"]     # the old list at once, a new one on its way
    gate.set()
    for _ in range(100):
        if [j["id"] for j in sb.build()["ended"]] == ["2"]:
            break
        time.sleep(0.02)
    assert [j["id"] for j in sb.build()["ended"]] == ["2"] and len(calls) == 2


def test_every_build_says_how_long_each_part_took(monkeypatch):
    monkeypatch.setattr(hub_state, "hidden_jobs", lambda: set())
    sb = _builder(list_jobs=lambda: time.sleep(0.05) or [], list_ended=lambda: [])
    timing = sb.build()["timing"]
    assert timing["squeue"] >= 50 and timing["total"] >= timing["squeue"] and "runs" in timing
    assert sb.build()["timing"].get("squeue", 0) == 0     # remembered for a few seconds: no time spent


def test_answers_say_how_long_they_took_and_the_log_has_one_line_each(tmp_path, monkeypatch):
    import http.client
    from bhaskera.launcher import ray_hub
    log = tmp_path / "timing.log"
    monkeypatch.setenv("BHASKERA_TIMING_LOG", str(log))
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h])
    hub.state_provider = lambda: {"jobs": [], "timing": {"squeue": 12.5, "ended": 0, "total": 13.0}}
    srv = ray_hub.serve(hub, ray_hub.free_port())
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        c.request("GET", "/api/state?x=secret", headers={"Host": "localhost:8265", "X-Requested-With": "bhaskera"})
        r = c.getresponse()
        r.read()
        st = r.getheader("Server-Timing")
        assert r.status == 200 and st.startswith("squeue;dur=12.5, app;dur=") and "ended" not in st      # parts that took no time are left out
        c.request("GET", "/", headers={"Host": "localhost:8265"})
        r = c.getresponse()
        r.read()
        assert r.getheader("Server-Timing").startswith("app;dur=")
    finally:
        srv.shutdown()
    lines = log.read_text().splitlines()
    assert len(lines) == 2 and " request GET localhost /api/state 200 " in lines[0] and "secret" not in lines[0] and lines[0].endswith("ms")


def test_start_up_steps_are_logged_with_seconds_since_the_process_started(tmp_path, monkeypatch):
    from bhaskera.launcher import timing
    monkeypatch.setenv("BHASKERA_TIMING_LOG", str(tmp_path / "t.log"))
    timing.startup("listening on 20014")
    line = (tmp_path / "t.log").read_text().strip()
    assert " start listening on 20014 " in line and line.endswith("s") and 0 <= float(line.rsplit(" ", 1)[1][:-1]) < 600
    monkeypatch.delenv("BHASKERA_TIMING_LOG")
    timing.startup("nothing written")                     # no log asked for: nothing happens
