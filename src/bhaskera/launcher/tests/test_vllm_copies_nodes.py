"""vLLM copies on several nodes behind one address (--copies-over-nodes)."""
from __future__ import annotations

from argparse import Namespace

import pytest

from bhaskera.launcher import launch, serve, serve_vllm


@pytest.fixture(autouse=True)
def two_gpus(monkeypatch):
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "2")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def used(**kw):
    a = Namespace(**{"gpus": 0, "replicas": 0, "tp": 0, "nodes": 2, "engine": "vllm", "spread": True, **kw})
    serve._use_gpus(a)
    return a.tp, a.replicas


def test_copies_go_on_every_gpu_of_every_node():
    assert used() == (0, 4)
    assert used(gpus=2) == (1, 4)
    assert used(gpus=2, tp=2) == (2, 2)
    assert used(spread=False, gpus=2) == (2, 0)                    # without it: one copy split over the nodes, as before


def test_the_command_places_copies_with_ray():
    cmd = serve_vllm.build_command("py", "/m", None, 1, tensor_parallel=1, replicas=4, copies_nodes=2)
    assert cmd[cmd.index("--data-parallel-size") + 1] == "4"
    assert cmd[cmd.index("--data-parallel-size-local") + 1] == "2"
    assert cmd[cmd.index("--data-parallel-backend") + 1] == "ray"
    assert "--pipeline-parallel-size" not in cmd


def test_copies_on_one_node_stay_as_they_were():
    cmd = serve_vllm.build_command("py", "/m", None, 1, replicas=2)
    assert "--data-parallel-backend" not in cmd and "--data-parallel-size-local" not in cmd


def spread_args(**kw):
    return Namespace(**{"replicas": 4, "speculative": False, "cpu_cache": None, **kw})


@pytest.mark.parametrize("given,per_copy,says", [
    ({"replicas": 1}, 1, "at least 2 copies"),
    ({"speculative": "ngram"}, 1, "--speculative and --cpu-cache"),
    ({}, 4, "a node has 2"),
    ({"replicas": 5}, 1, "2 nodes have 4"),
])
def test_what_does_not_fit_is_refused(given, per_copy, says):
    with pytest.raises(serve._UsageError, match=says):
        serve._check_spread_copies(spread_args(**given), per_copy, 2)


def test_only_vllm_takes_it(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    assert serve.main(["--model", str(tmp_path), "--engine", "ray", "--nodes", "2", "--copies-over-nodes"]) == 1


def test_the_form_sends_it_for_vllm_on_several_nodes(tmp_path):
    py = tmp_path / "vllm-py"
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    calls = []

    def run(argv, **kw):
        import subprocess
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "submitted job 5: x", "")
    run_id = "a" * 32
    env = {"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a", "BHASKERA_VLLM_PYTHON": str(py)}
    m = launch.Launcher(tmp_path, runs=lambda: [{"run_id": run_id, "name": "r", "status": "FINISHED", "has_adapter": True}],
                        env=env, run=run)
    m.launch({"action": "start", "kind": "serve", "run": run_id, "engine": "vllm", "nodes": "2", "gpus": "2", "spread": True})
    assert "--copies-over-nodes" in calls[0]
    m2 = launch.Launcher(tmp_path, runs=lambda: [{"run_id": run_id, "name": "r", "status": "FINISHED", "has_adapter": True}],
                         env=env, run=run, clock=lambda: 5000.0)
    m2.launch({"action": "start", "kind": "serve", "run": run_id, "engine": "vllm", "nodes": "1", "spread": True})
    assert "--copies-over-nodes" not in calls[1]                       # one node: nothing to spread over
