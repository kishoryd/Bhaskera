"""Start inference: GPUs, sharing, automatic restart, and an engine that dies."""
from __future__ import annotations

import http.server
import json
import os
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from bhaskera.launcher import autorestart, flow, launch, serve, serve_vllm

SBATCH = Path(__file__).resolve().parents[4] / "slurm" / "serve.sbatch"


def used(**kw):
    a = Namespace(**{"gpus": 0, "replicas": 0, "tp": 0, "nodes": 1, "engine": "ray", **kw})
    serve._use_gpus(a)
    return a.tp, a.replicas


@pytest.fixture(autouse=True)
def two_gpus(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "2")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("BHASKERA_BAD_NODES", str(tmp_path / "bad"))
    monkeypatch.setattr(serve, "SHARE_AS", "")


@pytest.mark.parametrize("given,want", [
    ({}, (0, 0)), ({"engine": "vllm"}, (0, 2)), ({"engine": "vllm", "tp": 2}, (2, 0)), ({"engine": "vllm", "nodes": 2}, (0, 0)),
    ({"engine": "vllm", "replicas": 1}, (0, 1)), ({"gpus": 2}, (1, 2)), ({"gpus": 2, "tp": 2}, (2, 1)), ({"gpus": 1, "nodes": 3}, (1, 3)), ({"gpus": 2, "nodes": 3}, (1, 6)),
    ({"gpus": 2, "engine": "vllm"}, (1, 2)), ({"gpus": 2, "engine": "vllm", "nodes": 2}, (2, 0)), ({"gpus": 2, "engine": "transformers"}, (2, 0))])
def test_gpus_become_copies_or_one_split_copy(given, want):
    assert used(**given) == want


def test_a_server_handed_one_gpu_of_the_node_starts_one_copy(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")             # how a judge job starts its two servers
    assert used(engine="vllm") == (0, 0)
    with pytest.raises(serve._UsageError, match="this node has 1"):
        used(gpus=2)


@pytest.mark.parametrize("given,word", [({"gpus": 3}, "this node has 2"), ({"gpus": 1, "tp": 2}, "shared out"), ({"gpus": 2, "replicas": 2}, "not both"),
                                        ({"gpus": 2, "engine": "auto"}, "chooses the GPUs itself"), ({"gpus": -1}, "1 or more")])
def test_gpus_that_do_not_work_out_are_refused(given, word):
    with pytest.raises(serve._UsageError, match=word):
        used(**given)


def test_shared_models_run_on_vllm_only(capsys, monkeypatch):
    assert serve.main(["--model", "/m", "--share", "helpdesk", "--engine", "ray"]) == 1
    assert "runs on vLLM" in capsys.readouterr().out
    seen = []
    monkeypatch.setattr(serve, "_serve", lambda a: seen.append(a.engine) or 0)
    serve.main(["--model", "/m", "--share", "helpdesk"])
    monkeypatch.setattr(serve, "SHARE_AS", "")
    serve.main(["--model", "/m"])
    assert seen == ["vllm", "ray"]
    assert flow.describe("serve", args=["serve", "--share", "x"])["engine"] == "vllm"


def test_the_drawing_of_a_job_counts_the_copies():
    f = lambda *a: (lambda d: (d["tp"], d["replicas"]))(flow.describe("serve", args=["serve", *a]))
    assert f("--gpus", "2") == (1, 2) and f("--engine", "vllm", "--gpus", "2", "--tensor-parallel", "2") == (2, 1)
    assert f("--engine", "vllm", "--gpus", "2", "--nodes", "2") == (2, 1)


def form(**kw):
    me = object.__new__(launch.Launcher)
    me._env = {"BHASKERA_VLLM_PYTHON": os.sys.executable}
    return launch.Launcher._serve_engine_args(me, kw)


def test_the_form_sends_gpus_and_restart(monkeypatch):
    monkeypatch.setattr(launch.Launcher, "_profile_for", staticmethod(lambda f: Namespace(gpus_per_node=2)))
    assert form(engine="vllm", gpus="2", share="helpdesk", auto_restart=True) == ["--engine", "vllm", "--share", "helpdesk", "--auto-restart", "--gpus", "2"]
    assert form(engine="auto", gpus="2") == ["--engine", "auto"]
    for bad in ({"gpus": "3"}, {"gpus": "1", "tensor_parallel": "2"}, {"gpus": "2", "replicas": "2"}, {"engine": "ray", "share": "x"}):
        with pytest.raises(launch.LaunchError):
            form(**bad)


def test_the_form_sends_the_vllm_switches():
    assert form(engine="vllm", speculative=True, cpu_cache=True) == ["--engine", "vllm", "--speculative", "--cpu-cache"]
    assert form(engine="vllm", mix_thinking=True) == ["--engine", "vllm", "--reasoning-parser", "none"]
    for bad in ({"engine": "ray", "speculative": True}, {"engine": "vllm", "cpu_cache": True, "nodes": 2}):
        with pytest.raises(launch.LaunchError):
            form(**bad)
    assert serve.main(["--model", "/m", "--speculative"]) == 1                    # Ray Serve has no such switch


UP = "=== serving on n1:8000 (vLLM) ===\n"


@pytest.mark.parametrize("log,restarts,action", [(UP + "error: vLLM stopped by itself", 0, "requeue"), (UP + "Killed", 2, "stop"),
                                                 ("KeyError: 'model'", 0, "stop"), ("CUDA error: uncorrectable ECC error encountered", 0, "requeue")])
def test_a_crashed_server_is_started_again_only_if_that_can_help(log, restarts, action):
    assert autorestart.decide_serve(log, restarts=restarts)["action"] == action


def test_the_new_job_gets_the_time_that_was_left():
    shown = "JobId=5 SubmitLine=sbatch --parsable --time=2:00:00 --job-name=x serve.sbatch --share a --auto-restart WorkDir=/w"
    cmd, folder = autorestart.replacement_command(shown, ["n1"], 0, "5", "55:40")
    assert folder == "/w" and [c for c in cmd if c.startswith("--time")] == ["--time=55:40"]
    assert "--exclude=n1" in cmd and cmd[-4:] == ["serve.sbatch", "--share", "a", "--auto-restart"]
    assert "--time=2:00:00" in autorestart.replacement_command(shown, [], 0, "5")[0]


class Proc:
    returncode = None

    def poll(self):
        return self.returncode


def test_the_server_ends_when_its_engine_dies(capsys):
    srv, proc = http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler), Proc()
    proc.returncode = -9
    assert serve_vllm.serve_while_alive(srv, proc, "vLLM", every=0.05) == 3
    assert "vLLM stopped by itself" in capsys.readouterr().out
    srv.server_close()


@pytest.mark.parametrize("flags,code,state,again", [("--auto-restart", 3, "RUNNING", True), ("", 3, "RUNNING", False), ("--auto-restart", 0, "RUNNING", False),
                                                    ("--auto-restart", 1, "CANCELLED", False), ("--auto-restart", 1, "TIMEOUT", False)])
def test_the_job_script_restarts_only_a_crash(tmp_path, flags, code, state, again):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (tmp_path / "bhaskera-activate.sh").write_text("")
    log = tmp_path / "job.out"
    log.write_text(UP)
    calls = tmp_path / "calls"
    for name, body in {"python": f'echo "$*" >> {calls}\ncase "$*" in *launcher.serve*) exit {code};; *"autorestart decide"*) echo "requeue -";; *"autorestart resubmit"*) echo 77;; esac',
                       "scontrol": f'echo "JobState={state} Reason=None"; echo "   StdOut={log}"', "squeue": "echo 55:40", "sleep": "exit 0"}.items():
        (bin_ / name).write_text("#!/bin/bash\n" + body + "\n")
        (bin_ / name).chmod(0o755)
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "BHASKERA_DIR": str(tmp_path), "SLURM_JOB_ID": "5", "HOME": str(tmp_path)}
    out = subprocess.run(["bash", str(SBATCH), "--model", "/m", *flags.split()], capture_output=True, text=True, env=env, timeout=30)
    assert out.returncode == code and f"exit code: {code}" in out.stdout
    assert ("started again as job 77, for the 55:40 that were left" in out.stdout) is again
    assert ("resubmit --job 5 --exclude - --time 55:40" in calls.read_text()) is again


@pytest.mark.parametrize("more, says", [([], "use --engine ray"), (["--share", "helpdesk"], "cannot be shared with API keys")])
def test_a_model_vllm_cannot_run_is_refused_before_it_loads(capsys, monkeypatch, tmp_path, more, says):
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(serve_vllm, "model_problem", lambda model: "the installed vLLM does not support this model (X)")
    monkeypatch.setattr(serve, "_run_vllm", lambda *a: pytest.fail("started"))
    assert serve.main(["--model", str(tmp_path), "--engine", "vllm", *more]) == 1
    assert says in capsys.readouterr().out


def test_speculative_method_and_8_bit_weights(tmp_path):
    from bhaskera.launcher import serve_vllm
    cmd = serve_vllm.build_command("py", "/m", None, 1, speculative="mtp", fp8=True)
    assert json.loads(cmd[cmd.index("--speculative-config") + 1]) == {"method": "mtp", "num_speculative_tokens": 2}
    assert cmd[cmd.index("--quantization") + 1] == "fp8"
    with pytest.raises(serve_vllm.VllmError):
        serve_vllm.build_command("py", "/m", None, 1, fp8=True, four_bit=True)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"mtp_num_hidden_layers": 1}}))
    assert serve_vllm.has_mtp(str(tmp_path)) and not serve_vllm.has_mtp(str(tmp_path / "none"))
    assert form(engine="vllm", speculative="mtp", fp8=True) == ["--engine", "vllm", "--speculative", "mtp", "--fp8"]
    for bad in ({"engine": "vllm", "speculative": "eagle"}, {"engine": "vllm", "fp8": True, "four_bit": True}):
        with pytest.raises(launch.LaunchError):
            form(**bad)


def test_models_whose_code_cannot_be_compiled_start_eagerly(tmp_path):
    from bhaskera.launcher import serve_vllm
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "sarvam_moe"}))
    assert "--enforce-eager" in serve_vllm.build_command("py", str(tmp_path), None, 1, trust_remote_code=True)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    assert "--enforce-eager" not in serve_vllm.build_command("py", str(tmp_path), None, 1)
    assert "--enforce-eager" not in serve_vllm.build_command("py", str(tmp_path / "missing"), None, 1)
