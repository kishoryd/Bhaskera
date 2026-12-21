"""Jobs that ended: which ones the page lists, and the reason it shows (from the real logs of two failed jobs)."""
from __future__ import annotations

from bhaskera.launcher import hub_state

SACCT = """139520|my-run|FAILED|3:0|2026-12-03T19:00:26|/home/u/bhaskera-runs|gpu-debug|4
139524|bhaskera-train-qwen3-14b-lora-fsdp|FAILED|143:0|2026-12-03T19:07:14|/scratch/elsewhere|gpu-debug|4
139531|bhaskera-probe|FAILED|1:0|2026-12-03T19:20:00|/home/u/bhaskera-runs|gpu-debug|1
139266|interactive|TIMEOUT|0:0|2026-12-03T14:22:23|/home/u|gpu-debug|1
139600|bhaskera-serve-qwen3-vl-8b|CANCELLED by 80014|0:15|2026-12-03T20:00:00|/home/u/bhaskera-runs|gpu-debug|1
139601|bhaskera-train-x|RUNNING|0:0|Unknown|/home/u/bhaskera-runs|gpu-debug|1
"""

NODE_CHECK_LOG = """=== bhaskera: job 139520, 4 nodes, 8 GPUs ===
=== node check ===
  cbgpu0093    PROBLEM: only 95 GiB of host memory free
  cbgpu0094    PROBLEM: only 94 GiB of host memory free
  cbgpu0096    ok
=== 2 faulty node(s): cbgpu0093, cbgpu0094
    They are remembered: jobs you submit with submit.sh now keep away from them.
    Resubmit the same job; to also exclude by hand: BHASKERA_EXCLUDE=cbgpu0093,cbgpu0094
=== stopped before training: resubmit the job (the faulty nodes are now skipped) ===
Terminated
"""

DIAGNOSED_LOG = """(RayTrainWorker pid=1) fatal error: stdlib.h: No such file or directory
=== training exit code: 143 ===
=== why the job failed ===
  the GPU kernels (Triton, used by Liger) could not be compiled: the node has no C headers
  Not a fault of the node.
=== auto restart: not restarted: no hardware fault found in the log ===
"""


def test_only_exaai_jobs_that_ended_newest_first():
    jobs = hub_state.parse_sacct(SACCT, "/home/u/bhaskera-runs")
    assert [j["id"] for j in jobs] == ["139600", "139524", "139520"]          # not the probe, the interactive shell or a running job
    assert jobs[0]["state"] == "CANCELLED" and jobs[0]["kind"] == "serve" and jobs[1]["kind"] == "train" and jobs[2]["node_count"] == 4


def test_reason_from_the_node_check():
    why = hub_state.failure_reason(NODE_CHECK_LOG)
    assert any("cbgpu0093" in w and "95 GiB" in w for w in why) and any(w.startswith("stopped before training") for w in why)


def test_reason_from_the_diagnosis_section():
    why = hub_state.failure_reason(DIAGNOSED_LOG)
    assert why[0].startswith("the GPU kernels") and why[-1].startswith("auto restart")


def test_state_lists_ended_jobs_with_reason_and_serves_their_log(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "my-run_139520.out").write_text(NODE_CHECK_LOG)
    ended = [{"id": "139520", "name": "my-run", "state": "FAILED", "exit_code": "3:0", "end": "", "workdir": str(tmp_path),
              "partition": "p", "node_count": 4, "kind": "train"}]

    class Hub:
        def links(self):
            return []
    sb = hub_state.StateBuilder(Hub(), str(tmp_path / "store"), "u", list_jobs=lambda: [], job_files=lambda j: {},
                                bad_nodes=lambda: {}, partitions=lambda k: [], list_ended=lambda: ended)
    item = sb._ended()[0]
    assert item["log"].endswith("my-run_139520.out") and any("cbgpu0093" in r for r in item["reason"])
    log = sb.log("139520")
    assert log["path"].endswith("my-run_139520.out") and any("stopped before training" in l for l in log["lines"])


def test_ended_jobs_taken_off_the_list_stay_off(tmp_path, monkeypatch):
    monkeypatch.setattr(hub_state, "_hidden_file", lambda: tmp_path / "hidden_jobs.json")
    ended = [{"id": str(i), "name": "n", "state": "COMPLETED", "exit_code": "0:0", "end": "", "workdir": str(tmp_path),
              "partition": "p", "node_count": 1, "kind": "tool"} for i in (5, 4, 3)]

    class Hub:
        def links(self):
            return []
    sb = hub_state.StateBuilder(Hub(), str(tmp_path / "store"), "u", list_jobs=lambda: [], job_files=lambda j: {},
                                bad_nodes=lambda: {}, partitions=lambda k: [], list_ended=lambda: ended)
    assert [j["id"] for j in sb._ended()] == ["5", "4", "3"]
    assert hub_state.hide_jobs(["4", "x", "4"]) == 1 and hub_state.hide_jobs(["4"]) == 0
    assert [j["id"] for j in sb._ended()] == ["5", "3"]


def test_sacct_elapsed_is_how_long_the_job_ran():
    text = ("12|bhaskera-train-a|COMPLETED|0:0|2026-12-10T13:00:00|/w|gpu|2|01:02:03\n"
            "13|bhaskera-train-b|CANCELLED by 1|0:0|2026-12-10T13:00:00|/w|gpu|2|00:00:00\n"
            "14|bhaskera-train-c|FAILED|3:0|2026-12-10T13:00:00|/w|gpu|2|1-00:00:10\n"
            "15|bhaskera-train-d|COMPLETED|0:0|2026-12-10T13:00:00|/w|gpu|2\n")
    got = {j["id"]: j["elapsed_s"] for j in hub_state.parse_sacct(text)}
    assert got == {"12": 3723, "13": None, "14": 86410, "15": None}      # never started, or an older sacct line: no time
