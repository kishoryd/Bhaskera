"""Hyperparameter sweeps from the page: trial recipes are written, checked and queued with the same guards as a training start."""
from __future__ import annotations

import json
import subprocess

import pytest
import yaml

from bhaskera.launcher import launch, qos

GOOD = "model:\n  name: /m/Qwen3-14B\n  quantization: qlora\nlora:\n  enabled: true\ntraining:\n  distributed:\n    strategy: ddp\n"
PARAMS = {"training.lr": [1e-4, 2e-4], "lora.r": [8, 16]}


@pytest.fixture
def kit(tmp_path):
    (tmp_path / "recipes").mkdir()
    (tmp_path / "submit.sh").write_text("#!/bin/bash\n")
    (tmp_path / "recipes" / "ok.yaml").write_text(GOOD)
    return tmp_path


class Fake:
    def __init__(self, fail=()):
        self.calls, self.fail = [], fail

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        name = argv[2].rsplit("/", 1)[-1]
        if any(f in name for f in self.fail):
            return subprocess.CompletedProcess(argv, 1, "preflight FAIL\n", "")
        return subprocess.CompletedProcess(argv, 0, f"submitted job {300 + len(self.calls)}: x\n", "")


def make(kit, fake, now=1000.0):
    return launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=fake, clock=lambda: now)


def form(**kw):
    return {"kind": "sweep", "action": "start", "recipe": "ok.yaml", "name": "lr-rank", "nodes": 2, "hours": 3, "mode": "grid", "params": PARAMS, **kw}


@pytest.fixture(autouse=True)
def no_queue_limits(monkeypatch):
    monkeypatch.setattr(qos, "partition_for", lambda n: ("gpu", None))
    monkeypatch.setattr(qos, "limits_for", lambda p: qos.QosLimits(p))
    monkeypatch.setattr(qos, "user_jobs", lambda p: (0, 0))


def test_check_lists_the_trials_and_writes_them_but_submits_nothing(kit):
    fake = Fake()
    out = make(kit, fake).launch(form(action="check"))
    assert out["ok"] and out["dry"] and fake.calls == []
    assert "4 trials of ok.yaml" in out["output"] and "lr-rank-04" in out["output"] and "0.0002" in out["output"]
    trial = yaml.safe_load((kit / "sweeps" / "lr-rank" / "lr-rank-01.yaml").read_text())
    assert trial["training"]["lr"] == 1e-4 and trial["lora"]["r"] == 8 and trial["logging"]["group"] == "lr-rank"


def test_start_queues_every_trial_as_its_own_job(kit):
    fake = Fake()
    out = make(kit, fake).launch(form())
    assert out["ok"] and out["jobs"] == ["301", "302", "303", "304"] and out["job"] == "301"
    argv, kw = fake.calls[0]
    assert argv[:2] == ["bash", str(kit / "submit.sh")] and argv[3:] == ["2", "3"]
    assert "DRY_RUN" not in kw["env"] and kw["cwd"] == kit
    again = make(kit, Fake()).launch(form())                         # nothing is queued twice
    assert again["jobs"] == [] and not again["ok"]


def test_failures_are_reported_and_the_rest_continue(kit):
    fake = Fake(fail=("-02",))
    out = make(kit, fake).launch(form())
    assert not out["ok"] and out["jobs"] == ["301", "303", "304"] and "lr-rank-02: NOT submitted" in out["output"] and "preflight FAIL" in out["output"]


def test_random_mode_and_ranges(kit):
    out = make(kit, Fake()).launch(form(action="check", mode="random", trials=3, params={"training.lr": {"loguniform": [1e-5, 1e-3]}, "lora.r": [8, 16, 32]}))
    assert out["ok"] and "3 trials" in out["output"]
    with pytest.raises(launch.LaunchError, match="trials"):
        make(kit, Fake()).launch(form(action="check", mode="random", params={"lora.r": [8]}))


@pytest.mark.parametrize("bad,match", [
    ({"name": "bad name!"}, "sweep name"), ({"name": ""}, "sweep name"), ({"mode": "bayes"}, "grid or random"),
    ({"params": {}}, "between one and six"), ({"params": {"a b": [1]}}, "not an option name"),
    ({"params": {"lora.r": []}}, "between one and twelve"), ({"params": {"lora.r": {"uniform": [1, 2]}}}, "only works in random mode"),
    ({"params": {"lora.r": [{"x": 1}]}}, "between one and twelve"), ({"nodes": 0}, "nodes"), ({"recipe": "../x.yaml"}, "recipe"),
    ({"params": {"training.lerning_rate": [1, 2]}}, "do nothing"),
])
def test_bad_forms_are_refused_before_anything_is_written(kit, bad, match):
    fake = Fake()
    with pytest.raises(launch.LaunchError, match=match):
        make(kit, fake).launch(form(**bad))
    assert fake.calls == [] and not (kit / "sweeps" / "bad name!").exists()


def test_too_many_trials_for_one_hour_of_starts(kit):
    fake = Fake()
    big = {"training.lr": [i * 1e-5 for i in range(1, 11)], "lora.r": [4, 8, 16]}            # 30 trials
    with pytest.raises(launch.LaunchError, match="more jobs may be started"):
        make(kit, fake).launch(form(params=big))
    assert fake.calls == []
    assert make(kit, fake).launch(form(action="check", params=big))["ok"]                       # looking is always allowed


def test_options_report_the_kind_and_a_second_start_is_throttled(kit):
    assert "sweep" in launch.KINDS
    m = make(kit, Fake())
    assert m.launch(form())["ok"]
    with pytest.raises(launch.LaunchError, match="just now"):
        m.launch(form(name="another"))


def test_without_a_cluster_profile_the_sweep_refuses_instead_of_guessing_the_partition(kit, monkeypatch):
    monkeypatch.setattr(qos, "partition_for", lambda n: (_ for _ in ()).throw(qos.NoPartitionTable()))
    fake = Fake()
    out = make(kit, fake).launch(form())
    assert fake.calls == [] and "BHASKERA_CLUSTER_PROFILE" in out["output"] + str(out.get("error", ""))
