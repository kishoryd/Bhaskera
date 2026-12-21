"""Automatic restart: only node faults, only within limits, never in a loop."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bhaskera.launcher import autorestart as ar
from bhaskera.launcher import bad_nodes

GPU_ERR = "srun: error: cbgpu0042: task 3: Exited with exit code 1\nCUDA error: uncorrectable ECC error encountered"
NET = "[rank5] Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE)\nsrun: error: cbgpu0007: task 5: Exited with exit code 1"
OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"
NODE_FAIL = "slurmstepd: error: *** JOB 55 ON cbgpu0100 CANCELLED DUE TO NODE FAILURE ***\nNODE_FAIL"


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_BAD_NODES", str(tmp_path / "bad"))
    monkeypatch.delenv("BHASKERA_AUTO_RESTART", raising=False)


def recipe(tmp_path, steps=(), enabled=True):
    save = tmp_path / "ck"
    save.mkdir(exist_ok=True)
    for s in steps:
        d = save / f"step_{s:07d}"
        d.mkdir(exist_ok=True)
        (d / ".complete").write_text("")
    cfg = tmp_path / "r.yaml"
    cfg.write_text(f"checkpoint:\n  enabled: {str(enabled).lower()}\n  save_dir: {save}\n")
    return str(cfg)


def test_a_gpu_fault_restarts_from_the_last_checkpoint_and_avoids_the_node(tmp_path):
    d = ar.decide(GPU_ERR, config=recipe(tmp_path, [100, 200]), job="1", state_dir=tmp_path)
    assert d["action"] == "requeue" and d["exclude"] == ["cbgpu0042"] and d["step"] == 200
    assert "from step 200" in d["why"] and "cbgpu0042" in d["why"] and "restart 1 of 2" in d["why"]
    assert ar.line(d) == "requeue cbgpu0042"
    assert "cbgpu0042" in bad_nodes.load()                        # the next jobs of the user keep away from it


def test_network_and_slurm_node_failures_restart_too(tmp_path):
    assert ar.decide(NET, config=recipe(tmp_path, [50]), job="2", state_dir=tmp_path)["action"] == "requeue"
    d = ar.decide(NODE_FAIL, config=recipe(tmp_path, [50]), job="3", state_dir=tmp_path)
    assert d["action"] == "requeue"


@pytest.mark.parametrize("log,word", [(OOM, "ran out of memory"), ("No space left on device", "disk is full"),
                                       ("slurmstepd: DUE TO TIME LIMIT", "time limit"), ("Traceback: KeyError: 'model'", "no hardware fault")])
def test_other_causes_are_not_restarted(tmp_path, log, word):
    d = ar.decide(log, config=recipe(tmp_path, [10]), job="4", state_dir=tmp_path)
    assert d["action"] == "stop" and word in d["why"] and ar.line(d).startswith("stop")


def test_a_hardware_fault_with_a_memory_error_is_left_alone(tmp_path):
    d = ar.decide(NET + "\n" + OOM, config=recipe(tmp_path, [10]), job="5", state_dir=tmp_path)
    assert d["action"] == "stop" and "would not fix" in d["why"]


def test_the_restart_limit(tmp_path):
    cfg = recipe(tmp_path, [100, 200])
    assert ar.decide(NET, config=cfg, job="6", restarts=0, state_dir=tmp_path)["action"] == "requeue"
    (tmp_path / "ck" / "step_0000300").mkdir()
    (tmp_path / "ck" / "step_0000300" / ".complete").write_text("")
    assert ar.decide(NET, config=cfg, job="6", restarts=1, state_dir=tmp_path)["action"] == "requeue"
    d = ar.decide(NET, config=cfg, job="6", restarts=2, state_dir=tmp_path)
    assert d["action"] == "stop" and "limit" in d["why"]
    assert ar.decide(NET, config=cfg, job="7", restarts=2, max_restarts=3, state_dir=tmp_path)["action"] == "requeue"


def test_no_progress_between_restarts_is_not_a_node_fault(tmp_path):
    cfg = recipe(tmp_path, [100])
    assert ar.decide(NET, config=cfg, job="8", restarts=0, state_dir=tmp_path)["action"] == "requeue"
    d = ar.decide(NET, config=cfg, job="8", restarts=1, state_dir=tmp_path)                 # still step 100
    assert d["action"] == "stop" and "no new checkpoint" in d["why"]
    (tmp_path / "ck" / "step_0000150").mkdir()
    (tmp_path / "ck" / "step_0000150" / ".complete").write_text("")
    assert ar.decide(NET, config=cfg, job="8", restarts=1, state_dir=tmp_path)["action"] == "requeue"     # it made progress


def test_without_checkpoints_one_restart_from_the_beginning(tmp_path):
    cfg = recipe(tmp_path, [])
    d = ar.decide(NET, config=cfg, job="9", restarts=0, state_dir=tmp_path)
    assert d["action"] == "requeue" and d["step"] is None and "beginning" in d["why"]
    assert ar.decide(NET, config=cfg, job="9", restarts=1, state_dir=tmp_path)["action"] == "stop"
    off = recipe(tmp_path, [100], enabled=False)
    assert ar.decide(NET, config=off, job="10", restarts=0, state_dir=tmp_path)["step"] is None


def test_switch_off_and_relative_save_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_AUTO_RESTART", "0")
    assert ar.decide(NET, config=recipe(tmp_path, [1]), job="11", state_dir=tmp_path)["action"] == "stop"
    monkeypatch.delenv("BHASKERA_AUTO_RESTART")
    (tmp_path / "rel").mkdir()
    (tmp_path / "rel" / "ck" / "step_0000005").mkdir(parents=True)
    (tmp_path / "rel" / "ck" / "step_0000005" / ".complete").write_text("")
    cfg = tmp_path / "rel.yaml"
    cfg.write_text("checkpoint:\n  save_dir: rel/ck\n")
    d = ar.decide(NET, config=str(cfg), job="12", state_dir=tmp_path, submit_dir=str(tmp_path))
    assert d["step"] == 5


def test_cli_prints_a_machine_line_first(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("BHASKERA_STATE_DIR", str(tmp_path / "state"))
    log = tmp_path / "job.out"
    log.write_text(GPU_ERR)
    assert ar.main(["decide", "--log", str(log), "--config", recipe(tmp_path, [9]), "--job", "13", "--restarts", "0"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "requeue cbgpu0042" and "auto restart" in err
    assert ar.main(["decide", "--log", str(tmp_path / "missing")]) == 0
    assert capsys.readouterr().out.strip() == "stop -"


SHOWN = ("JobId=77 JobName=bhaskera UserId=u(1) Account=acct Partition=gpu-small NumNodes=8 Command=/home/u/run/train.sbatch "
         "SubmitLine=sbatch --parsable -A acct --exclude=cbgpu0001 --partition=gpu-small --gres=gpu:2 --comment=bhaskera-job --time=12:00:00 "
         "train.sbatch /home/u/run/recipes/my run.yaml WorkDir=/home/u/run StdErr= StdOut=/home/u/run/logs/bhaskera_77.out")


def test_replacement_command_replays_the_submit_line_away_from_the_node():
    cmd, workdir = ar.replacement_command(SHOWN, ["cbgpu0042"], restarts=0, chain="77")
    assert workdir == "/home/u/run"
    assert cmd[:3] == ["sbatch", "--parsable", "--export=ALL,BHASKERA_RESTARTS=1,BHASKERA_RESTART_CHAIN=77"]
    assert "--exclude=cbgpu0001,cbgpu0042" in cmd and cmd.count("--exclude=cbgpu0001") == 0           # merged with the node excluded before
    assert cmd[-3:] == ["train.sbatch", "/home/u/run/recipes/my", "run.yaml"] and "-A" in cmd and "--time=12:00:00" in cmd
    cmd2, _ = ar.replacement_command(SHOWN.replace("--exclude=cbgpu0001", "-x cbgpu0003"), [], restarts=1, chain="77")
    assert "--exclude=cbgpu0003" in cmd2 and "BHASKERA_RESTARTS=2" in cmd2[2]
    with pytest.raises(ValueError, match="submit line"):
        ar.replacement_command("JobId=1 Command=x", [], 0, "1")
    with pytest.raises(ValueError, match="not submitted with sbatch"):
        ar.replacement_command("SubmitLine=salloc -N1 WorkDir=/x", [], 0, "1")


def test_resubmit_runs_scontrol_then_sbatch(monkeypatch):
    import subprocess
    monkeypatch.delenv("BHASKERA_RESTART_CHAIN", raising=False)
    calls = []

    def runner(cmd, **kw):
        calls.append((cmd, kw.get("cwd")))
        if cmd[0] == "scontrol":
            return subprocess.CompletedProcess(cmd, 0, SHOWN, "")
        return subprocess.CompletedProcess(cmd, 0, "9001;cluster\n", "")
    assert ar.resubmit("77", ["cbgpu0042"], 0, runner) == "9001"
    assert calls[0][0] == ["scontrol", "show", "job", "-o", "77"] and calls[1][1] == "/home/u/run" and "--exclude=cbgpu0001,cbgpu0042" in calls[1][0]

    def refusing(cmd, **kw):
        if cmd[0] == "scontrol":
            return subprocess.CompletedProcess(cmd, 0, SHOWN, "")
        return subprocess.CompletedProcess(cmd, 1, "", "sbatch: error: QOSMaxSubmitJobPerUserLimit")
    with pytest.raises(ValueError, match="refused"):
        ar.resubmit("77", [], 0, refusing)
    with pytest.raises(ValueError, match="could not describe"):
        ar.resubmit("77", [], 0, lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "invalid job id"))


def test_the_chain_remembers_progress_across_replacement_jobs(tmp_path, monkeypatch):
    cfg = recipe(tmp_path, [100])
    monkeypatch.setenv("BHASKERA_RESTART_CHAIN", "500")
    assert ar.decide(NET, config=cfg, job="501", restarts=0, state_dir=tmp_path)["action"] == "requeue"
    d = ar.decide(NET, config=cfg, job="502", restarts=1, state_dir=tmp_path)          # a different job id, the same chain, no new checkpoint
    assert d["action"] == "stop" and "no new checkpoint" in d["why"]
