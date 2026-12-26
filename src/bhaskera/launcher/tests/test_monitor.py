"""The Monitoring page's numbers: what the gateway writes down, and what is made of it."""
from __future__ import annotations

import io
import json
import os
import time

import pytest

from bhaskera.launcher import gateway, monitor, serve_vllm, share
from bhaskera.launcher.tests.test_gateway import Echo, Setup, call, setup, user, wait  # noqa: F401
from bhaskera.launcher.tests.test_hub_share import ask, page  # noqa: F401


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_SHARE_DIR", str(tmp_path / "share"))
    monkeypatch.setenv("TZ", "Asia/Kolkata")                    # half an hour off, so bars at whole local hours are really tested
    time.tzset()
    monitor._DAYS.clear()
    yield tmp_path / "share"
    monkeypatch.undo()
    time.tzset()


NOW = 1_798_096_620.0                                            # 24 December 2026, 13:27 in India


def use(ago, who="asha", model="helpdesk", seconds=2.0, status=200, first=0.5, tokens=(100, 50), **kw):
    share.record_use(who, "key_1", model, *tokens, seconds, status, "77", "req_1", now=NOW - ago, first=first, **kw)


def lines(folder):
    return [json.loads(x) for p in sorted((folder / "usage").glob("*.jsonl")) for x in p.read_text().splitlines()]


# ---- the report ----

def test_looking_creates_nothing(folder):
    r = monitor.report()
    assert r["used"] is False and r["total"]["requests"] == 0 and r["bars"] == [] and not folder.exists()


def test_every_outcome_is_counted_in_its_own_place():
    share.record_refused("asha", "helpdesk", 429, "requests_per_minute_exceeded", 6, now=NOW - 50)
    use(40, status=502, code="server_stopped")
    use(30, status=400, code="bad_request")
    use(20, status=499)
    use(10)
    r = monitor.report("hour", now=NOW)
    t = r["total"]
    assert (t["requests"], t["ok"], t["left"], t["refused"], t["failed"], t["limited"]) == (10, 1, 1, 1, 1, 6) and t["failed_share"] == 0.1
    assert r["reasons"][0] == {"why": "Limit of requests a minute", "n": 6} and {x["why"] for x in r["reasons"][1:]} == {"The chat server stopped", "The request was not valid"}
    assert [(q["outcome"], q["n"]) for q in r["requests"]] == [("ok", 1), ("left", 1), ("refused", 1), ("failed", 1), ("limited", 6)]


def test_requests_over_a_limit_are_not_use():
    use(10)
    share.record_refused("asha", "helpdesk", 429, "daily_tokens_exceeded", 6, now=NOW - 5)
    assert share.usage(1, NOW)["asha"]["requests"] == 1


def test_typical_and_slowest_times_come_from_answers_only():
    for i in range(1, 101):
        use(i, seconds=i / 10, first=i / 100)
    use(5, seconds=900, status=502, code="server_stopped")
    t = monitor.report("hour", now=NOW)["total"]
    assert t["total_typical"] == pytest.approx(5.0, rel=0.05) and t["total_slow"] == pytest.approx(9.5, rel=0.05)
    assert t["first_typical"] == pytest.approx(0.5, rel=0.05) and t["first_slow"] == pytest.approx(0.95, rel=0.05)


def test_records_from_before_the_first_word_was_measured_still_count():
    use(10, first=None)
    t = monitor.report("hour", now=NOW)["total"]
    assert t["ok"] == 1 and t["first_typical"] is None and t["total_typical"] is not None


@pytest.mark.parametrize("period, bars, inside, outside", [("hour", 12, 3000, 4000), ("day", 24, 80000, 90000), ("week", 28, 6 * 86400, 8 * 86400), ("month", 30, 28 * 86400, 31 * 86400)])
def test_periods(period, bars, inside, outside):
    use(60)
    use(inside)
    use(outside)
    r = monitor.report(period, now=NOW)
    assert len(r["bars"]) == bars and r["total"]["requests"] == 2 == sum(b["requests"] for b in r["bars"]) and r["bars"][-1]["requests"] == 1
    assert r["bars"][-1]["t"] <= NOW < r["bars"][-1]["t"] + r["width"]
    begins = time.localtime(r["bars"][-1]["t"])
    assert begins.tm_min % 5 == 0 and (period == "hour" or begins.tm_min == 0) and (period != "month" or begins.tm_hour == 0)


def test_filters_keep_the_full_list_of_names():
    use(10)
    use(20, who="meena", model="coder")
    r = monitor.report("day", user="meena", now=NOW)
    assert r["total"]["requests"] == 1 and [m["name"] for m in r["models"]] == ["coder"] and [q["user"] for q in r["requests"]] == ["meena"]
    assert r["names"] == {"people": ["asha", "meena"], "models": ["coder", "helpdesk"]}
    assert monitor.report("day", model="helpdesk", now=NOW)["people"][0]["name"] == "asha"
    with pytest.raises(share.ShareError, match="period"):
        monitor.report("year")


def test_new_lines_are_added_and_a_half_written_one_waits(folder):
    use(10)
    assert monitor.report("hour", now=NOW)["total"]["requests"] == 1
    path = next((folder / "usage").iterdir())
    line = path.read_text().replace("req_1", "req_2")
    with open(path, "a") as f:
        f.write("not a record\n" + line[:40])
    assert monitor.report("hour", now=NOW)["total"]["requests"] == 1
    with open(path, "a") as f:
        f.write(line[40:])
    assert monitor.report("hour", now=NOW)["total"]["requests"] == 2
    path.write_text(line)                                        # the file was replaced by a shorter one
    assert monitor.report("hour", now=NOW)["total"]["requests"] == 1


def test_the_list_holds_the_newest_requests_first():
    for i in reversed(range(30)):
        use(i * 7200, tokens=(i, 0))
    assert [q["in"] for q in monitor.report("week", last=20, now=NOW)["requests"]] == list(range(20))


# ---- servers and warnings ----

def announce(folder, now, job="77", name="helpdesk", ends=None, up=True, **load):
    d = share.root() / "endpoints"
    d.mkdir(exist_ok=True)
    (d / f"{job}.json").write_text(json.dumps({"id": job, "share": name, "model": "Qwen", "host": "n1", "port": 9000, "seen": now, "ends": ends}))
    share.save_gateway({"node": "elsewhere", "pid": 1, "port": 8443, "private": True, "tls": False, "servers": [{"id": job, "share": name, "up": up, "active": 2, "load": load}]})


def texts(now):
    return [(w["level"], w["text"]) for w in monitor.report(now=now)["warnings"]]


def test_a_healthy_server_gives_no_warning(folder):
    now = time.time()
    announce(folder, now, ends=now + 90000, running=3, waiting=0, cache=0.99)
    r = monitor.report(now=now)
    assert r["warnings"] == [] and r["servers"] == [{"share": "helpdesk", "job": "77", "model": "Qwen", "node": "n1", "ends": now + 90000, "up": True, "active": 2, "running": 3, "waiting": 0, "cache": 0.99}]


def test_warnings(folder):
    user("asha")
    share.create_key("asha", "phone", days=3)
    now = time.time()
    announce(folder, now, ends=now + 1200, running=30, waiting=4, cache=0.97)
    for i in range(25):
        share.record_use("asha", "k", "helpdesk", 1, 1, 1.0, 502 if i < 5 else 200, "77", "r", now=now - 30)
    found = texts(now)
    assert found[0] == ("bad", "helpdesk: 5 of 25 requests failed in the last 15 minutes")
    assert ("warn", "helpdesk stops in 20 minutes, when its job ends") in found and any("4 requests wait" in t for _, t in found) and any("“phone” of asha expires in 3 days" in t for _, t in found)
    assert len(found) == 4                                       # the key with 90 days left is not mentioned
    announce(folder, now, up=False)
    assert texts(now)[0] == ("bad", "helpdesk: the chat server of job 77 does not answer")
    (folder / "gateway.json").unlink()
    assert "gateway is stopped" in texts(now)[0][1]


# ---- what the gateway writes ----

def test_the_gateway_writes_the_first_word_and_the_reason_but_not_the_words(setup, folder):  # noqa: F811
    _, key = user()
    srv = setup.chat(host=Echo("private words"))
    gw = setup.gate()
    assert call(gw, key, {"stream": True})[0] == 200 and call(gw, key)[0] == 200
    srv.echo.fail_after = 1
    call(gw, key, {"stream": True})
    wait(lambda: len(lines(folder)) == 3)
    streamed, whole, broken = lines(folder)
    assert 0 <= streamed["first"] <= streamed["s"] + 0.01 and "first" not in whole and "code" not in streamed
    assert broken["status"] == 502 and broken["code"] == "server_stopped" and "private" not in json.dumps(lines(folder))


def test_requests_over_a_limit_are_written_once_with_their_number(setup, folder):  # noqa: F811
    _, key = user(rpm=1)
    setup.chat()
    gw = setup.gate()
    assert [call(gw, key)[0] for _ in range(4)] == [200, 429, 429, 429]
    gw.RequestHandlerClass.people.save()
    gw.RequestHandlerClass.people.save()
    over = [x for x in lines(folder) if x["status"] == 429]
    assert [(x["n"], x["code"], x["user"], x["model"]) for x in over] == [(3, "requests_per_minute_exceeded", "asha", "")]      # refused before the question is read


def test_the_load_reaches_the_gateway_and_nobody_else(setup, folder):  # noqa: F811
    host = Echo()
    host.load = lambda: {"running": 2, "waiting": 1, "cache": 0.4}
    srv = setup.chat(host=host, peer_ok=True)
    gw = setup.gate()
    assert gw.pool.state()[0]["load"] == {"running": 2, "waiting": 1, "cache": 0.4}
    assert "load" not in json.loads(call(srv, path="/health", method="GET")[2])


def test_vllm_numbers_are_added_up_over_its_copies():
    text = "".join(f'vllm:num_requests_running{{engine="{i}",model_name="m"}} {r}\nvllm:num_requests_waiting{{engine="{i}",model_name="m"}} {w}\nvllm:kv_cache_usage_perc{{engine="{i}"}} {c}\n'
                   for i, (r, w, c) in enumerate([("3.0", "0.0", "0.25"), ("4.0", "2.0", "1e-05")]))
    host = object.__new__(serve_vllm.VllmHost)
    host.backend = "http://x"
    host._open = lambda url, **kw: io.BytesIO(("# HELP vllm:num_requests_running n\n" + text + 'vllm:num_requests_waiting_by_reason{reason="a"} 9.0\n').encode())
    assert host.load() == {"running": 7, "waiting": 2, "cache": 0.25}
    host._open = lambda url, **kw: io.BytesIO(b"something else\n")
    assert host.load() == {}

    def gone(url, **kw):
        raise OSError
    host._open = gone
    assert host.load() == {}


# ---- the page and the command ----

def test_the_page_asks_and_gets_numbers(page):  # noqa: F811
    share.record_use("asha", "k", "helpdesk", 10, 5, 1.0, 200, "77", "req_9")
    status, d = ask(page, path="/api/monitor?period=hour&model=helpdesk&user=")
    assert status == 200 and d["total"]["requests"] == 1 and d["requests"][0]["request"] == "req_9"
    assert ask(page, path="/api/monitor?period=year")[0] == 400
    assert 'data-view="monitoring"' in ask(page, path="/monitoring")[1]


def test_command(capsys, folder):
    assert gateway.main(["monitor"]) == 0 and "No requests" in capsys.readouterr().out and not os.path.exists(folder)
    for status, code in ((200, ""), (502, "server_stopped")):
        share.record_use("asha", "k", "helpdesk", 10, 5, 1.0, status, "77", "req_9", code=code)
    share.record_use("asha", "k", "coder", 10, 5, 1.0, 200, "77", "req_9")
    assert gateway.main(["monitor", "--period", "hour", "--requests", "5"]) == 0
    out = capsys.readouterr().out
    assert "1 (50.0%)" in out and "The chat server stopped" in out and "answered" in out and "\nall " in out


def test_old_days_are_gzipped_and_still_counted(folder):
    use(20 * 86400, tokens=(10, 5))
    use(2 * 86400)
    use(60)                                                      # the first line of a new day compresses the old ones
    names = sorted(p.name for p in (folder / "usage").iterdir())
    assert any(n.endswith(".jsonl.gz") for n in names) and len([n for n in names if n.endswith(".jsonl")]) == 2
    assert oct((folder / "usage" / next(n for n in names if n.endswith(".gz"))).stat().st_mode & 0o777) == "0o600"
    old = share._day(NOW - 20 * 86400)
    assert share._read_day(old)["asha"]["tokens"] == 15        # read the same from the .gz
    r = monitor.report("month", now=NOW)
    assert r["total"]["requests"] == 3 and len(r["requests"]) == 3


# ---- live view: time per token, people, minute bars ----

def test_time_per_token_comes_from_the_answer_after_its_first_word():
    use(30, seconds=5.5, first=0.5, tokens=(100, 101))           # 5 s for the 100 tokens after the first: 50 ms each
    use(20, seconds=2.0, first=0.5, tokens=(100, 1))              # one token: says nothing about the time per token
    t = monitor.report("hour", now=NOW)["total"]
    assert 0.045 <= t["tpot_typical"] <= 0.055 and t["tpot_slow"] == t["tpot_typical"] == t["tpot_p99"]
    assert t["first_p99"] is not None and t["total_p99"] is not None


def test_live_shows_the_last_15_minutes_minute_by_minute_with_the_people():
    for who in ("asha", "ravi", "asha"):
        use(5, who=who, tokens=(10, 120))
    use(16 * 60)                                                  # before the window
    r = monitor.report("live", now=NOW)
    minute = [b for b in r["bars"] if b["t"] <= NOW - 5 < b["t"] + 60][0]
    assert len(r["bars"]) == 15 and r["width"] == 60 and r["total"]["requests"] == 3
    assert minute["users"] == 2 and minute["tok_s"] == 6.0 and r["bars"][-1]["t"] <= NOW < r["bars"][-1]["t"] + 60


def test_command_live_shows_minutes_and_tpot(capsys):
    share.record_use("asha", "k", "helpdesk", 10, 41, 3.0, 200, "77", "req_1", first=1.0)
    assert gateway.main(["monitor", "--period", "live"]) == 0
    out = capsys.readouterr().out
    assert "MINUTE" in out and "TPOT P50" in out and ("50 ms" in out or "51 ms" in out)       # times are kept 5 % apart


def test_the_page_shares_one_answer_among_everybody_who_asks_at_once(monkeypatch):
    import threading
    made, gate = [], threading.Event()

    def slow_report(period, user, model):
        made.append((period, user, model))
        gate.wait(5)
        return {"period": period, "n": len(made)}
    monkeypatch.setattr(monitor, "report", slow_report)
    t = [0.0]
    clock = lambda: t[0]                                                   # noqa: E731
    got = []
    askers = [threading.Thread(target=lambda: got.append(monitor.page_report("month", clock=clock))) for _ in range(20)]
    for a in askers:
        a.start()
    gate.set()
    for a in askers:
        a.join(5)
    assert len(made) == 1 and len(got) == 20 and all(g == {"period": "month", "n": 1} for g in got)
    assert monitor.page_report("day", clock=clock)["n"] == 2                # another view is worked out on its own
    t[0] = monitor.PAGE_REUSE_S - 0.1
    assert monitor.page_report("month", clock=clock)["n"] == 1              # still fresh
    t[0] = monitor.PAGE_REUSE_S + 0.1
    assert monitor.page_report("month", clock=clock)["n"] == 3              # worked out again
    monkeypatch.undo()
    with pytest.raises(share.ShareError):
        monitor.page_report("year")                                         # a wrong period is still refused
