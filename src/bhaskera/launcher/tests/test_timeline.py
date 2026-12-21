"""The job's stages are recorded with their times and given to the page's Timeline tab."""
from __future__ import annotations

import http.client
import json

from bhaskera.launcher import hub_state, ray_hub
from bhaskera.utils import timeline


def test_mark_writes_only_with_the_variable_and_on_rank_0(tmp_path, monkeypatch):
    f = tmp_path / "timeline_7.tsv"
    monkeypatch.delenv("BHASKERA_TIMELINE", raising=False)
    timeline.mark("phase", "load model")
    assert not f.exists()
    monkeypatch.setenv("BHASKERA_TIMELINE", str(f))
    timeline.mark("phase", "load\tmodel\n")
    timeline.mark("eval", "rank 1 does not write", rank=1)
    timeline.mark("checkpoint", "step 5")
    ev = timeline.read(f)
    assert [e["event"] for e in ev] == ["phase", "checkpoint"] and ev[0]["detail"] == "load model"


def test_a_bad_line_or_missing_file_is_skipped(tmp_path):
    f = tmp_path / "t.tsv"
    f.write_text("x\tbroken\n12.5\tray\tstarting\n")
    assert [e["event"] for e in timeline.read(f)] == ["ray"]
    assert timeline.read(tmp_path / "none.tsv") == []


def test_a_failed_write_never_stops_training(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_TIMELINE", str(tmp_path / "no" / "such" / "dir" / "t.tsv"))
    timeline.mark("phase", "x")          # no exception


def test_sacct_gives_submit_and_start():
    line = "7|bhaskera-train-x|COMPLETED|0:0|2026-12-07T17:33:36|/w|gpu-debug|1|00:15:00|2026-12-07T17:09:00|2026-12-07T17:18:36"
    j = hub_state.parse_sacct(line)[0]
    assert j["submitted"] == "2026-12-07T17:09:00" and j["started"] == "2026-12-07T17:18:36"
    old = hub_state.parse_sacct("7|bhaskera-train-x|COMPLETED|0:0|2026-12-07T17:33:36|/w|gpu-debug|1|00:15:00")[0]
    assert old["submitted"] == "" and old["started"] == ""


def test_api_gives_the_events_next_to_the_log(tmp_path):
    log = tmp_path / "bhaskera-train-x_7.out"; log.write_text("x\n")
    (tmp_path / "timeline_7.tsv").write_text("100.0\tnode-check\t\n101.5\tnode-check-ok\tall nodes healthy\n")
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda c: None, peer_check=lambda c, s: True)
    hub.state_provider = lambda: {}
    hub.log_provider = lambda job, n: {"lines": []}
    hub.log_file_provider = lambda job: log if job == "7" else None
    srv = ray_hub.serve(hub, ray_hub.free_port())
    try:
        def get(p):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            c.request("GET", p, headers={"Host": "localhost:8265"}); return json.loads(c.getresponse().read())
        assert [e["event"] for e in get("/api/timeline?job=7")["events"]] == ["node-check", "node-check-ok"]
        assert get("/api/timeline?job=8")["events"] == []
    finally:
        srv.shutdown()


def test_job_stage_from_the_log():
    s = hub_state.job_stage
    assert s("=== bhaskera: job 1 ===\n=== node check ===\n") == {"stage": "setup", "label": "checking the nodes"}
    assert s("=== all 2 nodes are healthy\n")["label"] == "starting Ray on the nodes"
    assert s("(W) [startup] 'distributed init' took 3s; now 'build_model'")["label"] == "loading the model"
    assert s("(W) [epoch 0][step 3] loss=1.5 lr=1 tok/s=3\n")["stage"] == "training"
    assert s("[x] INFO Training finished | best")["stage"] == "finishing"
    assert s("") == {}
