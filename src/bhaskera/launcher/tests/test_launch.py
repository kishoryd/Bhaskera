"""The Start buttons: what the form may ask for, and that nothing else reaches submit.sh."""
import json
import subprocess
import time
from pathlib import Path

import pytest

from bhaskera.launcher import launch

RUN = "a" * 32
GOOD = "model:\n  name: /m/Qwen3-14B\n  quantization: qlora\nlora:\n  enabled: true\ndistributed:\n  strategy: ddp\n"


@pytest.fixture
def kit(tmp_path):
    (tmp_path / "recipes").mkdir()
    (tmp_path / "submit.sh").write_text("#!/bin/bash\n")
    (tmp_path / "recipes" / "ok.yaml").write_text(GOOD)
    (tmp_path / "recipes" / "template.yaml").write_text(GOOD.replace("/m/", "/scratch/<project>/<username>/"))
    (tmp_path / "recipes" / "tokenize-chatml.yaml").write_text("data:\n  name: local\n")
    return tmp_path


class Fake:
    def __init__(self, out="submitted job 42: x", code=0):
        self.calls, self.out, self.code = [], out, code

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        return subprocess.CompletedProcess(argv, self.code, self.out, "")


def make(kit, fake=None, env=None, now=lambda: 1000.0):
    env = {"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "acct", **(env or {})}
    runs = lambda: [{"run_id": RUN, "name": "r", "status": "FINISHED", "has_adapter": True},
                    {"run_id": "b" * 32, "name": "n", "status": "FINISHED", "has_adapter": False}]
    return launch.Launcher(kit, runs=runs, env=env, run=fake or Fake(), clock=now)


def test_recipes_are_described_and_placeholders_blocked(kit):
    by = {r["file"]: r for r in launch.list_recipes(kit, {})}
    assert by["ok.yaml"]["ready"] and by["ok.yaml"]["method"] == "QLoRA" and by["ok.yaml"]["model"] == "Qwen3-14B"
    assert not by["template.yaml"]["ready"] and "placeholders" in by["template.yaml"]["why"]
    assert by["tokenize-chatml.yaml"]["tokenize"] and not by["tokenize-chatml.yaml"]["ready"]


def test_placeholders_in_comments_do_not_block(kit):
    (kit / "recipes" / "commented.yaml").write_text("# replace every <project>/<username> and REPLACE_ lines\n" + GOOD)
    assert {r["file"]: r for r in launch.list_recipes(kit, {})}["commented.yaml"]["ready"]


def test_train_arguments_and_clean_environment(kit):
    fake = Fake()
    out = make(kit, fake, {"SKIP_PREFLIGHT": "1", "SKIP_QOS_CHECK": "1"}).launch({"action": "start", "kind": "train", "recipe": "ok.yaml", "nodes": "2", "hours": "1"})
    argv, kw = fake.calls[0]
    assert argv == ["bash", str(kit / "submit.sh"), str(kit / "recipes" / "ok.yaml"), "2", "1"]
    assert "SKIP_PREFLIGHT" not in kw["env"] and "SKIP_QOS_CHECK" not in kw["env"] and "DRY_RUN" not in kw["env"]
    assert out["ok"] and out["job"] == "42"


def test_check_is_a_dry_run(kit):
    fake = Fake(out="dry run: every check passed; nothing was submitted")
    out = make(kit, fake).launch({"action": "check", "kind": "train", "recipe": "ok.yaml", "nodes": 1})
    assert fake.calls[0][1]["env"]["DRY_RUN"] == "1" and out["ok"] and out["dry"] and out["job"] is None


def test_serve_and_eval(kit):
    fake = Fake()
    m = make(kit, fake)
    m.launch({"action": "start", "kind": "serve", "run": RUN, "hours": 3, "four_bit": True})
    argv, kw = fake.calls[-1]
    assert argv[2:] == ["serve", "--run", RUN, "--4bit"] and kw["env"]["SERVE_HOURS"] == "3"
    m._last = 0
    m.launch({"action": "start", "kind": "eval", "run": RUN, "tasks": "arc_easy,gsm8k", "limit": "50"})
    argv, kw = fake.calls[-1]
    assert argv[2:] == ["eval", "--run", RUN, "--tasks", "arc_easy,gsm8k", "--limit", "50"] and kw["env"]["EVAL_HOURS"] == "2"
    m._last = 0
    m.launch({"action": "start", "kind": "eval", "run": RUN, "samples": True})
    assert "--save-samples" in fake.calls[-1][0]
    m._last = 0
    m.launch({"action": "start", "kind": "eval", "run": RUN, "samples": "yes"})
    assert "--save-samples" not in fake.calls[-1][0]


@pytest.mark.parametrize("form", [
    {"kind": "shell"}, {"kind": "train", "recipe": "../../etc/passwd", "nodes": 1}, {"kind": "train", "recipe": "ok.yaml;rm -rf", "nodes": 1},
    {"kind": "train", "recipe": "missing.yaml", "nodes": 1}, {"kind": "train", "recipe": "template.yaml", "nodes": 1},
    {"kind": "train", "recipe": "ok.yaml", "nodes": "2 --x"}, {"kind": "train", "recipe": "ok.yaml", "nodes": 0},
    {"kind": "train", "recipe": "ok.yaml", "nodes": 5000}, {"kind": "train", "recipe": "ok.yaml", "nodes": True},
    {"kind": "train", "recipe": "ok.yaml", "nodes": 1, "hours": -3},
    {"kind": "serve", "run": "nope"}, {"kind": "serve", "run": "b" * 32}, {"kind": "serve", "run": RUN + "; ls"},
    {"kind": "eval", "run": RUN, "tasks": "a b; rm"}, {"kind": "eval", "run": RUN, "limit": "1e9"},
])
def test_bad_forms_never_reach_the_script(kit, form):
    fake = Fake()
    with pytest.raises(launch.LaunchError):
        make(kit, fake).launch({"action": "start", **form})
    assert fake.calls == []


def test_disabled_without_account_or_kit_or_switch(kit):
    for env, word in (({"BHASKERA_DIR": ""}, "BHASKERA_DIR"), ({"BHASKERA_HUB_LAUNCH": "0"}, "turned off")):
        m = make(kit, env=env)
        assert word in m.options()["reason"] and not m.options()["enabled"]
        with pytest.raises(launch.LaunchError):
            m.launch({"action": "start", "kind": "train", "recipe": "ok.yaml", "nodes": 1})
    assert not launch.Launcher(None, runs=lambda: [], env={}).options()["enabled"]


def test_runaway_guard(kit):
    t = [1000.0]
    m = make(kit, now=lambda: t[0])
    form = {"action": "start", "kind": "train", "recipe": "ok.yaml", "nodes": 1}
    m.launch(form)
    with pytest.raises(launch.LaunchError, match="just now"):
        m.launch(form)
    for _ in range(launch.STARTS_PER_HOUR - 1):
        t[0] += 5
        m.launch(form)
    t[0] += 5
    with pytest.raises(launch.LaunchError, match="last hour"):
        m.launch(form)
    t[0] += 3600
    assert m.launch(form)["ok"]


def test_failure_output_is_returned(kit):
    out = make(kit, Fake(out="preflight reported FAIL", code=1)).launch({"action": "start", "kind": "train", "recipe": "ok.yaml", "nodes": 1})
    assert not out["ok"] and "FAIL" in out["output"]


def test_find_kit(kit, tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert launch.find_kit({"BHASKERA_WORKDIR": str(kit)}, tmp_path_factory.mktemp("c")) == kit.resolve()
    assert launch.find_kit({}, tmp_path_factory.mktemp("d")) is None
    mine = launch.find_kit({"BHASKERA_KIT": str(kit)}, tmp_path_factory.mktemp("e"))
    assert mine == (home / "bhaskera-runs").resolve() and (mine / "submit.sh").is_file()      # the user's own copy, not the shared kit


def test_the_slurm_account_is_the_login_name_unless_one_is_set(kit, monkeypatch):
    import getpass
    from bhaskera.launcher import account
    monkeypatch.setattr(getpass, "getuser", lambda: "kishoryd")
    monkeypatch.setattr(account, "_ask_slurm", lambda args, run=None: "")          # Slurm lists no account: the login name is used (test_account.py covers the rest)
    assert launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_DIR": "/x"})._env["SLURM_ACCOUNT"] == "kishoryd"
    assert launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "proj"})._env["SLURM_ACCOUNT"] == "proj"
    assert launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_DIR": "/x"}).options()["reason"] == ""


STOPPED = "e" * 32


def make_with_stopped(kit, fake=None, describe=None):
    runs = lambda: [{"run_id": STOPPED, "name": "crashed", "status": "FAILED", "job": "55"},
                    {"run_id": "f" * 32, "name": "slow", "status": "RUNNING", "stale": True, "job": "56"},
                    {"run_id": "1" * 32, "name": "fine", "status": "FINISHED", "job": "57"},
                    {"run_id": "2" * 32, "name": "unknown-job", "status": "FAILED", "job": ""}]
    return launch.Launcher(kit, runs=runs, env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=fake or Fake(), describe=describe)


def test_stopped_runs_are_listed_and_resumed(kit):
    fake = Fake()
    m = make_with_stopped(kit, fake)
    assert [(r["name"], r["status"]) for r in m.options()["stopped"]] == [("crashed", "FAILED"), ("slow", "STALLED")]
    m.launch({"action": "start", "kind": "resume", "run": STOPPED})
    assert fake.calls[-1][0][2:] == ["resume", "--run", STOPPED]
    m._last = 0
    m.launch({"action": "start", "kind": "resume", "run": STOPPED, "step": "200", "nodes": 8, "hours": "6"})
    assert fake.calls[-1][0][2:] == ["resume", "--run", STOPPED, "--step", "200", "--nodes", "8", "--hours", "6"]


@pytest.mark.parametrize("form", [
    {"kind": "resume", "run": "1" * 32}, {"kind": "resume", "run": "nope"}, {"kind": "resume"}, {"kind": "resume", "run": STOPPED, "step": "-1"},
    {"kind": "resume", "run": STOPPED, "nodes": "9999"}, {"kind": "resume", "run": STOPPED + "; ls"},
])
def test_only_stopped_runs_can_be_resumed(kit, form):
    fake = Fake()
    with pytest.raises(launch.LaunchError):
        make_with_stopped(kit, fake).launch({"action": "start", **form})
    assert fake.calls == []


def test_resume_info_reports_what_the_run_left(kit):
    info = {"run_id": STOPPED, "name": "crashed", "status": "FAILED", "recipe": "r.yaml", "nodes": 4, "hours": 12, "steps": [100, 200],
            "latest": 200, "max_steps": "400", "resumable": True, "why": "", "recipe_path": "/secret/path", "save_dir": "/secret/ckpt"}
    out = make_with_stopped(kit, describe=lambda store, run: info).resume_info(STOPPED)
    assert out["steps"] == [100, 200] and out["resumable"] and "recipe_path" not in out and "save_dir" not in out, "paths stay on the server"
    with pytest.raises(launch.LaunchError):
        make_with_stopped(kit, describe=lambda s, r: info).resume_info("1" * 32)
    from bhaskera.launcher import resume

    def broken(store, run):
        raise resume.ResumeError("Slurm no longer knows job 55")
    out = make_with_stopped(kit, describe=broken).resume_info(STOPPED)
    assert not out["resumable"] and "no longer knows" in out["why"]


def test_register_runs_the_command_here_not_as_a_job(kit):
    fake = Fake(out="registered my-model version 2 (alias champion)")
    m = make(kit, fake)
    out = m.launch({"action": "start", "kind": "register", "run": RUN, "name": "my-model", "alias": "champion"})
    argv, kw = fake.calls[-1]
    assert argv[1:] == ["-m", "bhaskera.launcher.register", "add", "--run", RUN, "--name", "my-model", "--alias", "champion"]
    assert out["ok"] and out["job"] is None and "version 2" in out["output"]
    m.launch({"action": "start", "kind": "register", "run": RUN, "name": "other"})
    assert "--alias" not in fake.calls[-1][0]


def test_register_check_changes_nothing(kit):
    fake = Fake()
    out = make(kit, fake).launch({"action": "check", "kind": "register", "run": RUN, "name": "my-model", "alias": "champion"})
    assert out["ok"] and out["dry"] and "my-model" in out["output"] and fake.calls == []


@pytest.mark.parametrize("form", [
    {"kind": "register", "run": RUN, "name": "bad name"}, {"kind": "register", "run": RUN, "name": "x; ls"}, {"kind": "register", "run": RUN},
    {"kind": "register", "run": RUN, "name": "ok", "alias": "1bad"}, {"kind": "register", "run": "b" * 32, "name": "ok"},
    {"kind": "register", "run": RUN, "name": "ok", "alias": ["a"]},
])
def test_register_refuses_bad_fields(kit, form):
    fake = Fake()
    with pytest.raises(launch.LaunchError):
        make(kit, fake).launch({"action": "start", **form})
    assert fake.calls == []


JOBS = [{"id": "501", "name": "my-train", "state": "RUNNING", "comment": "bhaskera"},
        {"id": "502", "name": "bhaskera-serve", "state": "RUNNING", "comment": "bhaskera-serve"},
        {"id": "503", "name": "bhaskera-eval", "state": "PENDING", "comment": "bhaskera-eval"},
        {"id": "900", "name": "someone-elses", "state": "RUNNING", "comment": ""},
        {"id": "901", "name": "other-tool", "state": "RUNNING", "comment": "nextflow"}]


def make_with_jobs(kit, fake=None):
    return launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=fake or Fake(), jobs=lambda: JOBS)


@pytest.mark.parametrize("job", ["501", "502", "503"])
def test_own_bhaskera_jobs_can_be_cancelled(kit, job):
    fake = Fake(out="")
    out = make_with_jobs(kit, fake).launch({"action": "start", "kind": "cancel", "job": job})
    assert fake.calls[-1][0] == ["scancel", job] and out["ok"] and out["job"] == job and not out["dry"]


def test_cancel_check_changes_nothing(kit):
    fake = Fake()
    out = make_with_jobs(kit, fake).launch({"action": "check", "kind": "cancel", "job": "501"})
    assert out["ok"] and out["dry"] and "my-train" in out["output"] and fake.calls == []


@pytest.mark.parametrize("job", ["900", "901", "999", "501; scancel 900", "-u dlapp", "", None, 501, "5" * 20])
def test_nothing_else_can_be_cancelled(kit, job):
    fake = Fake()
    with pytest.raises(launch.LaunchError):
        make_with_jobs(kit, fake).launch({"action": "start", "kind": "cancel", "job": job})
    assert fake.calls == []


def test_cancel_without_a_job_list_is_refused(kit):
    with pytest.raises(launch.LaunchError):
        make(kit).launch({"action": "start", "kind": "cancel", "job": "501"})


def test_scancel_failing_is_reported(kit):
    out = make_with_jobs(kit, Fake(out="scancel: error: Invalid job id", code=1)).launch({"action": "start", "kind": "cancel", "job": "501"})
    assert not out["ok"] and "Invalid job id" in out["output"]


@pytest.mark.parametrize("line", ["submitted job 4711: prepare data (CPU)", "skipping nodes that failed before: cbgpu0024\nSubmitted batch job 4711"])
def test_both_ways_submit_reports_a_job_are_recognised(line):
    """Prepare data once queued its job but the page called it a failure, because sbatch's own 'Submitted batch job N' was not read."""
    assert launch.SUBMITTED.search(line).group(1) == "4711"


def test_a_cancelled_run_can_be_resumed_at_once(kit):
    """scancel kills the job before it can tell MLflow, so its run still says RUNNING; once the job has left the queue it is stopped."""
    runs = lambda: [{"run_id": "a" * 32, "name": "cancelled", "status": "RUNNING", "job": "61"},
                    {"run_id": "b" * 32, "name": "still-running", "status": "RUNNING", "job": "62"}]
    m = launch.Launcher(kit, runs=runs, env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=Fake(),
                        jobs=lambda: [{"id": "62", "name": "still-running", "comment": "bhaskera"}])
    assert [(r["name"], r["status"]) for r in m.options()["stopped"]] == [("cancelled", "STOPPED")]
    no_slurm = launch.Launcher(kit, runs=runs, env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=Fake())
    assert no_slurm.options()["stopped"] == [], "without the job list nothing is guessed"


def test_the_page_gets_the_form_options_at_once_and_a_change_clears_them(kit, monkeypatch):
    L = make(kit)
    builds = []
    real = L.options
    monkeypatch.setattr(L, "options", lambda: builds.append(1) or real())
    first = L.options_fast()
    assert L.options_fast() is first and len(builds) == 1          # the second call is answered from the last build
    L._opts_at -= launch.OPTIONS_TTL_S + 1                          # old: the old answer comes back now, a new one is built behind it
    assert L.options_fast() is first
    for _ in range(200):
        if len(builds) == 2 and not L._opts_lock.locked():
            break
        time.sleep(0.01)
    assert len(builds) == 2
    try:
        L.launch({"action": "nonsense"})
    except launch.LaunchError:
        pass
    L.options_fast()
    assert len(builds) == 3                                          # anything the page posts makes the next call build afresh


def test_benchmark_on_several_nodes_needs_vllm(kit, monkeypatch):
    from bhaskera.launcher import serve_vllm
    m = make(kit)
    from bhaskera.launcher import evaluate
    monkeypatch.setattr(serve_vllm, "available", lambda env=None: True)
    monkeypatch.setattr(evaluate, "api_ready", lambda: None)
    args = m.build({"kind": "eval", "run": RUN, "nodes": "4", "gpus": "2"})[0]
    assert args[args.index("--nodes") + 1] == "4" and "--gpus" not in args
    assert "--nodes" not in m.build({"kind": "eval", "run": RUN, "nodes": "1"})[0]
    with pytest.raises(launch.LaunchError, match="4-bit"):
        m.build({"kind": "eval", "run": RUN, "nodes": "2", "four_bit": True})
    monkeypatch.setattr(serve_vllm, "available", lambda env=None: False)
    with pytest.raises(launch.LaunchError, match="vLLM"):
        m.build({"kind": "eval", "run": RUN, "nodes": "2"})
    monkeypatch.setattr(serve_vllm, "available", lambda env=None: True)
    monkeypatch.setattr(evaluate, "api_ready", lambda: "tenacity missing: pip install lm-eval[api]")
    with pytest.raises(launch.LaunchError, match="lm-eval\\[api\\]"):
        m.build({"kind": "eval", "run": RUN, "nodes": "2"})


def test_training_on_a_chosen_partition_and_named_nodes(kit, monkeypatch):
    from bhaskera.launcher import cluster_profile
    rules = [cluster_profile.PartitionRule(4, "debug", 2.0), cluster_profile.PartitionRule(16, "small", 24.0)]
    monkeypatch.setattr(cluster_profile, "current", lambda: type("P", (), {"partitions": rules, "gpus_per_node": 2})())
    m = make(kit)
    monkeypatch.setattr(m, "_check_gpus", lambda *a: None)
    monkeypatch.setattr(m, "_check_data", lambda *a: None)
    monkeypatch.setattr(m, "_check_disk", lambda *a: None)
    env = m._placement({"partition": "small", "nodelist": "gpu[001-003], gpu010"}, 6)
    assert env == {"BHASKERA_JOB_PARTITION": "small", "BHASKERA_JOB_NODELIST": "gpu[001-003],gpu010"}
    assert m._placement({}, 2) == {}
    for form, nodes in (({"partition": "small"}, 2), ({"partition": "debug"}, 5), ({"partition": "a b"}, 1),
                        ({"nodelist": "gpu[001-004]"}, 2), ({"nodelist": "gpu1;rm"}, 2)):
        with pytest.raises(launch.LaunchError):
            m._placement(form, nodes)


def test_a_reservation_goes_to_every_kind_of_job(kit, monkeypatch):
    from bhaskera.launcher import cluster_profile
    rules = [cluster_profile.PartitionRule(4, "debug", 2.0), cluster_profile.PartitionRule(16, "small", 24.0)]
    monkeypatch.setattr(cluster_profile, "current", lambda: type("P", (), {"partitions": rules, "gpus_per_node": 2})())
    m = make(kit)
    assert m._placement({"reservation": " exaai_demo "}, 2) == {"BHASKERA_RESERVATION": "exaai_demo"}
    assert launch._reservation({}) == {}
    for bad in ("two words", "x;rm -rf", "a" * 65, 7):
        with pytest.raises(launch.LaunchError, match="reservation"):
            launch._reservation({"reservation": bad})


def test_submit_sh_passes_the_reservation_to_every_sbatch():
    text = (Path(launch.__file__).resolve().parents[3] / "slurm" / "submit.sh").read_text()
    assert 'sbatch --parsable "${RESV[@]}"' in text                    # every job submitted through sb()
    assert 'sbatch -A "$SLURM_ACCOUNT" "${RESV[@]}"' in text           # tokenize, which calls sbatch itself
    assert "--reservation" in text and "BHASKERA_RESERVATION" in text


def test_serve_and_benchmark_on_a_chosen_partition_and_named_nodes(kit, monkeypatch):
    from bhaskera.launcher import cluster_profile
    rules = [cluster_profile.PartitionRule(4, "debug", 2.0), cluster_profile.PartitionRule(16, "small", 24.0)]
    monkeypatch.setattr(cluster_profile, "current", lambda: type("P", (), {"partitions": rules, "gpus_per_node": 2})())
    m = make(kit)
    for kind in ("serve", "eval"):
        extra = m.build({"kind": kind, "run": RUN, "partition": "debug", "nodelist": "gpu007"})[1]
        assert extra.get("BHASKERA_JOB_PARTITION") == "debug" and extra.get("BHASKERA_JOB_NODELIST") == "gpu007"
        assert "BHASKERA_JOB_NODELIST" not in m.build({"kind": kind, "run": RUN})[1]
        with pytest.raises(launch.LaunchError):
            m.build({"kind": kind, "run": RUN, "nodelist": "gpu[001-002]"})       # two names for a one-node job


def test_a_chosen_partition_overrides_the_size_rule(monkeypatch):
    from bhaskera.launcher import cluster_profile
    prof = cluster_profile.ClusterProfile(partitions=[cluster_profile.PartitionRule(4, "debug", 2.0), cluster_profile.PartitionRule(16, "small", 24.0)])
    assert prof.partition_for(2).name == "debug"
    monkeypatch.setenv("BHASKERA_JOB_PARTITION", "small")
    assert prof.partition_for(2).name == "small" and prof.partition_for(2).max_hours == 24.0
    monkeypatch.setenv("BHASKERA_JOB_PARTITION", "other")
    assert prof.partition_for(3).name == "other" and prof.partition_for(3).max_hours is None


def test_benchmark_batch_precision_gpus_and_tests_folder(kit, tmp_path, monkeypatch):
    from bhaskera.launcher import cluster_profile
    monkeypatch.setattr(cluster_profile, "current", lambda: type("P", (), {"gpus_per_node": 4})())
    m = make(kit)
    (tmp_path / "tasks").mkdir()
    args = m.build({"kind": "eval", "run": RUN, "batch_size": "16", "dtype": "float16", "gpus": "2", "tasks_dir": str(tmp_path / "tasks")})[0]
    assert args[args.index("--batch-size") + 1] == "16" and args[args.index("--dtype") + 1] == "float16"
    assert args[args.index("--gpus") + 1] == "2" and args[args.index("--tasks-dir") + 1] == str((tmp_path / "tasks").resolve())
    plain = m.build({"kind": "eval", "run": RUN, "batch_size": "auto", "dtype": "bfloat16", "gpus": "1"})[0]
    assert not {"--batch-size", "--dtype", "--gpus", "--tasks-dir"} & set(plain)
    for bad in ({"batch_size": "0"}, {"batch_size": "x"}, {"dtype": "int8"}, {"gpus": "5"}, {"tasks_dir": str(tmp_path / "none")}):
        with pytest.raises(launch.LaunchError):
            m.build({"kind": "eval", "run": RUN, **bad})


def test_serve_and_benchmark_a_shared_base_model(kit, monkeypatch):
    m = make(kit)
    monkeypatch.setattr(m, "_model_catalog", lambda: [{"path": "/apps/models/Qwen3-8B", "name": "Qwen3-8B", "kind": "text"}])
    assert m.build({"kind": "serve", "model": "/apps/models/Qwen3-8B"})[0][:3] == ["serve", "--model", "/apps/models/Qwen3-8B"]
    args = m.build({"kind": "eval", "model": "/apps/models/Qwen3-8B", "tasks": "arc_easy", "skip_base": True})[0]
    assert args[:4] == ["eval", "--model", "/apps/models/Qwen3-8B", "--mlflow"] and "--skip-base" not in args
    for bad in ("/etc/passwd", "../x", 7):
        with pytest.raises(launch.LaunchError):
            m.build({"kind": "serve", "model": bad})
    with pytest.raises(launch.LaunchError):
        m.build({"kind": "serve", "model": "/apps/models/Qwen3-8B", "checkpoint": 200})


def test_benchmark_and_serve_a_model_folder_of_your_own(kit, tmp_path, monkeypatch):
    m = make(kit)
    monkeypatch.setattr(m, "_model_catalog", lambda: [])
    own = tmp_path / "merged-model"
    own.mkdir()
    with pytest.raises(launch.LaunchError, match="config.json"):           # a folder, but not a model
        m.build({"kind": "eval", "model": str(own)})
    (own / "config.json").write_text("{}")
    assert m.build({"kind": "eval", "model": str(own), "tasks": "arc_easy"})[0][:4] == ["eval", "--model", str(own.resolve()), "--mlflow"]
    assert m.build({"kind": "serve", "model": str(own)})[0][:3] == ["serve", "--model", str(own.resolve())]


def test_serve_options_reach_the_job(kit, tmp_path, monkeypatch):
    m = make(kit)
    monkeypatch.setattr(m, "_model_catalog", lambda: [])
    own = tmp_path / "model"
    own.mkdir()
    (own / "config.json").write_text("{}")
    args = m.build({"kind": "serve", "model": str(own), "nodes": "2", "replicas": "4", "tensor_parallel": "2",
                    "dtype": "float16", "max_answer": "2048", "trust_remote_code": True})[0]
    assert "--engine" not in args                                     # Ray Serve is the default; its nodes and replicas still count
    for pair in (["--nodes", "2"], ["--replicas", "4"], ["--tensor-parallel", "2"], ["--dtype", "float16"], ["--max-new-tokens-cap", "2048"]):
        assert " ".join(pair) in " ".join(args)
    assert "--trust-remote-code" in args
    assert "--max-model-len" not in args                              # no limit asked for
    for engine in ("ray", "transformers"):                           # (vLLM: test_serve_vllm)
        a = m.build({"kind": "serve", "model": str(own), "engine": engine, "four_bit": True, "context_len": "8192"})[0]
        assert "--4bit" in a and a[a.index("--max-model-len") + 1] == "8192"
    with pytest.raises(launch.LaunchError, match="one replica"):
        m.build({"kind": "serve", "model": str(own), "engine": "transformers", "replicas": "2"})
    with pytest.raises(launch.LaunchError, match="precision"):
        m.build({"kind": "serve", "model": str(own), "dtype": "int3"})
    with pytest.raises(launch.LaunchError, match="longest answer"):
        m.build({"kind": "serve", "model": str(own), "max_answer": "5"})


def test_shipped_recipe_is_filled_from_the_shared_model_and_data(kit, monkeypatch):
    import shutil
    from pathlib import Path as P
    src = P(__file__).resolve().parents[4] / "slurm" / "recipes" / "qwen3-14b-qlora-ddp.yaml"
    shutil.copy(src, kit / "recipes" / "qwen3-14b-qlora-ddp.yaml")
    m = make(kit)
    monkeypatch.setattr(m, "_model_catalog", lambda: [{"path": "/apps/models/Qwen3-14B", "name": "Qwen3-14B", "kind": "text"}])
    monkeypatch.setattr(m, "_caches", lambda: [{"path": "/apps/data/nemotron-chat_qwen3-14b_seq4096_train", "shared": True},
                                               {"path": "/apps/data/nemotron-chat_qwen3-14b_seq4096_val", "shared": True},
                                               {"path": "/apps/data/nemotron-chat_param-1-2.9b_seq4096_train", "shared": True}])
    rec = [r for r in m.options()["recipes"] if r["file"] == "qwen3-14b-qlora-ddp.yaml"][0]
    assert rec["ready"] is False and rec["shared"] is True
    out = m._recipe_path("qwen3-14b-qlora-ddp.yaml")
    text = out.read_text()
    assert out.name == "qwen3-14b-qlora-ddp-shared.yaml" and "<project>" not in text and "REPLACE" not in text
    assert "name: /apps/models/Qwen3-14B" in text and "tokenized_path: /apps/data/nemotron-chat_qwen3-14b_seq4096_train" in text
    assert "val_tokenized_path: /apps/data/nemotron-chat_qwen3-14b_seq4096_val" in text and str(kit / "checkpoints" / "qwen3-14b-qlora-ddp") in text
    monkeypatch.setattr(m, "_model_catalog", lambda: [])                 # the model is not shared here: stays blocked
    with pytest.raises(launch.LaunchError):
        m._recipe_path("qwen3-14b-qlora-ddp.yaml")


class Steps:
    """A runner that answers each call with the next (code, output) and records what was run."""
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        code, out = self.answers.pop(0) if self.answers else (0, "submitted job 42: x")
        return subprocess.CompletedProcess(argv, code, out, "")


def test_benchmark_test_data_is_downloaded_before_the_job(kit):
    steps = Steps((3, '{"missing": ["hellaswag"]}'), (0, "done"), (0, "submitted job 77: eval"))
    out = make(kit, steps, env={"HF_HUB_OFFLINE": "1"}).launch({"action": "start", "kind": "eval", "run": RUN, "tasks": "arc_easy,hellaswag", "wait": True})
    what = [c[0][3] if "bhaskera.launcher.evaluate" in c[0] else c[0][1] for c in steps.calls]
    assert what[:2] == ["cached", "prepare"] and steps.calls[1][0][-1] == "hellaswag" and out["job"] == "77"
    assert "HF_HUB_OFFLINE" not in steps.calls[1][1]["env"], "the download runs online"
    none = Steps((0, '{"missing": []}'), (0, "submitted job 78: eval"))
    assert make(kit, none).launch({"action": "start", "kind": "eval", "run": RUN, "wait": True})["job"] == "78" and len(none.calls) == 2


def test_benchmark_is_not_submitted_when_its_data_cannot_be_downloaded(kit):
    steps = Steps((3, '{"missing": ["arc_easy"]}'), (1, "ConnectionError: no network"))
    out = make(kit, steps).launch({"action": "start", "kind": "eval", "run": RUN, "wait": True})
    assert not out["ok"] and "evaluate prepare --tasks arc_easy" in out["output"] and len(steps.calls) == 2


def test_a_chat_server_or_benchmark_restarts_with_the_settings_it_was_started_with(kit, monkeypatch):
    from bhaskera.launcher import hub_state
    fake = Fake()
    m = make(kit, fake)
    m.launch({"action": "start", "kind": "serve", "run": RUN, "hours": 3, "four_bit": True})
    first, kw1 = fake.calls[-1]
    m._last = 0
    fake.out = "submitted job 43: x"
    m.launch({"action": "start", "kind": "restart", "job": "42"})
    again, kw2 = fake.calls[-1]
    assert again == first and kw2["env"]["SERVE_HOURS"] == "3"
    monkeypatch.setattr(hub_state, "sacct_ended", lambda h: [{"id": "77", "kind": "serve"}])
    with pytest.raises(launch.LaunchError, match="not started from this page"):
        m.build({"kind": "restart", "job": "77"})
    rec = json.loads((kit / ".bhaskera" / "launched.json").read_text())
    assert set(rec) == {"42", "43"} and rec["42"]["args"][0] == "serve"


def test_the_inference_form_gets_a_setup_for_the_model(kit, tmp_path):
    folder = tmp_path / "Qwen3-14B"
    folder.mkdir()
    (folder / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 40, "num_attention_heads": 40, "hidden_size": 5120}')
    l = make(kit, lambda *a, **k: pytest.fail("no command is run for this"))
    out = l.launch({"action": "start", "kind": "tool", "tool": "recommend", "serve": True, "model": str(folder)})
    assert out["ok"] and out["job"] is None and out["data"]["use"]["nodes"] == 1 and out["data"]["name"] == "Qwen3-14B"
    with pytest.raises(launch.LaunchError, match="not a folder"):
        l.launch({"action": "start", "kind": "tool", "tool": "recommend", "serve": True, "model": "/no/such/model"})
    with pytest.raises(launch.LaunchError):
        l.launch({"action": "start", "kind": "tool", "tool": "recommend", "serve": True, "run": "../../etc"})
