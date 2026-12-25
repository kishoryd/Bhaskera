"""The Tools tab of the page: recommend (answered at once), export and clean (CPU jobs), judge and code tests (a GPU job), and the restart switch."""
from __future__ import annotations

import subprocess

import pytest

from bhaskera.launcher import launch, recipes

RUN = "a" * 32
GOOD = "model:\n  name: /m/Qwen3-14B\n  quantization: qlora\nlora:\n  enabled: true\ntraining:\n  distributed:\n    strategy: ddp\n"


class Fake:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        if "bhaskera.launcher.recommend" in argv:
            return subprocess.CompletedProcess(argv, 0, "method QLoRA + DDP\nnodes 8\n", "")
        return subprocess.CompletedProcess(argv, 0, f"submitted job {500 + len(self.calls)}: x\n", "")


@pytest.fixture
def kit(tmp_path):
    (tmp_path / "recipes").mkdir()
    (tmp_path / "submit.sh").write_text("#!/bin/bash\n")
    (tmp_path / "recipes" / "ok.yaml").write_text(GOOD)
    return tmp_path


def make(kit, fake):
    runs = lambda: [{"run_id": RUN, "name": "r", "status": "FINISHED", "has_adapter": True}]
    return launch.Launcher(kit, runs=runs, env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=fake, clock=lambda: 1000.0)


def test_recommend_answers_at_once_and_submits_nothing(kit):
    fake = Fake()
    out = make(kit, fake).launch({"kind": "tool", "tool": "recommend", "action": "start", "model": "Qwen3-14B", "tokens": "1240000000"})
    assert out["ok"] and "QLoRA" in out["output"] and out["job"] is None
    argv = fake.calls[0][0]
    assert argv[-3:] == ["Qwen3-14B", "--tokens", "1240000000"] and "submit.sh" not in " ".join(argv)


def test_export_is_a_cpu_job_into_the_exports_folder(kit):
    fake = Fake()
    out = make(kit, fake).launch({"kind": "tool", "tool": "export", "action": "start", "run": RUN, "name": "merged-r"})
    argv = fake.calls[0][0]
    assert out["ok"] and out["job"] == "501"
    assert argv[2:7] == ["tool", "export", "merge", "--run", RUN] and argv[-1] == str(kit / "exports" / "merged-r")
    with pytest.raises(launch.LaunchError):
        make(kit, Fake()).launch({"kind": "tool", "tool": "export", "action": "start", "run": RUN, "name": "../x"})


def test_export_reuses_the_name_of_a_merge_that_did_not_finish(kit):
    out = kit / "exports" / "merged-r"
    out.mkdir(parents=True)
    (out / "model-00001.safetensors").write_text("half")              # no export_info.json: the merge stopped
    L = make(kit, Fake())
    L._jobs_using = lambda path: []
    L.launch({"kind": "tool", "tool": "export", "action": "check", "run": RUN, "name": "merged-r"})
    assert (out / "model-00001.safetensors").exists()                  # Check first moves nothing
    L.launch({"kind": "tool", "tool": "export", "action": "start", "run": RUN, "name": "merged-r"})
    kept = [p.name for p in (kit / "exports").iterdir()]
    assert not out.exists() and kept == ["merged-r.unfinished-" + kept[0].split(".unfinished-")[1]]
    assert (kit / "exports" / kept[0] / "model-00001.safetensors").read_text() == "half"   # moved aside, not deleted


def test_export_refuses_a_finished_merge_or_one_still_running(kit):
    out = kit / "exports" / "merged-r"
    out.mkdir(parents=True)
    L = make(kit, Fake())
    L._jobs_using = lambda path: ["777"]
    with pytest.raises(launch.LaunchError, match="777"):
        L.launch({"kind": "tool", "tool": "export", "action": "start", "run": RUN, "name": "merged-r"})
    (out / "export_info.json").write_text("{}")
    with pytest.raises(launch.LaunchError, match="already exists"):
        L.launch({"kind": "tool", "tool": "export", "action": "start", "run": RUN, "name": "merged-r"})
    assert out.exists()


def test_clean_checks_the_file_and_passes_the_options(kit, tmp_path):
    data = tmp_path / "train.parquet"
    data.write_text("x")
    fake = Fake()
    make(kit, fake).launch({"kind": "tool", "tool": "clean", "action": "check", "input": str(data), "format": "alpaca", "mask_pii": True, "name": "c1"})
    argv, kw = fake.calls[0]
    assert argv[2:5] == ["tool", "data_tools", "clean"] and "--mask-pii" in argv and argv[argv.index("--format") + 1] == "alpaca"
    assert kw["env"]["DRY_RUN"] == "1"                                     # Check first submits nothing
    with pytest.raises(launch.LaunchError, match="does not exist"):
        make(kit, Fake()).launch({"kind": "tool", "tool": "clean", "action": "start", "input": str(tmp_path / "nope.jsonl")})


def test_judge_needs_a_judge_folder_except_for_code_tests(kit, tmp_path):
    judge = tmp_path / "Qwen3-14B"
    judge.mkdir()
    fake = Fake()
    make(kit, fake).launch({"kind": "tool", "tool": "judge", "action": "start", "run": RUN, "mode": "pairwise", "judge_model": str(judge), "limit": "20"})
    argv = fake.calls[0][0]
    assert argv[2] == "judge" and argv[argv.index("--judge-model") + 1] == str(judge) and argv[argv.index("--limit") + 1] == "20"
    with pytest.raises(launch.LaunchError):
        make(kit, Fake()).launch({"kind": "tool", "tool": "judge", "action": "start", "run": RUN, "mode": "rubric"})
    fake2 = Fake()
    make(kit, fake2).launch({"kind": "tool", "tool": "judge", "action": "start", "run": RUN, "mode": "code"})
    assert "--judge-model" not in fake2.calls[0][0]


def test_unknown_tool_and_run_are_refused(kit):
    with pytest.raises(launch.LaunchError):
        make(kit, Fake()).launch({"kind": "tool", "tool": "rm", "action": "start"})
    with pytest.raises(launch.LaunchError):
        make(kit, Fake()).launch({"kind": "tool", "tool": "export", "action": "start", "run": "b" * 32})


def test_training_can_switch_automatic_restart_off(kit, monkeypatch):
    L = make(kit, Fake())
    monkeypatch.setattr(L, "_check_data", lambda r: None)
    monkeypatch.setattr(L, "_check_disk", lambda r: None)
    _, extra = L.build({"kind": "train", "recipe": "ok.yaml", "nodes": 1, "auto_restart": False})
    assert extra == {"BHASKERA_AUTO_RESTART": "0"}
    _, extra = L.build({"kind": "train", "recipe": "ok.yaml", "nodes": 1})
    assert extra == {}


def test_parallelism_options_are_in_the_recipe_settings():
    keys = recipes.fields()
    assert "training.distributed.expert_parallel" in keys and "training.distributed.context_parallel" in keys
    assert keys["training.distributed.expert_parallel"]["help"]


def test_a_start_answers_at_once_and_the_result_follows(kit):
    import time
    gate = []

    def slow(argv, **kw):
        while not gate:
            time.sleep(0.01)
        return subprocess.CompletedProcess(argv, 0, "submitted job 777: x\n", "")

    L = launch.Launcher(kit, runs=lambda: [{"run_id": RUN, "name": "r", "status": "FINISHED", "has_adapter": True}],
                        env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=slow, clock=lambda: 1000.0, background=True)
    t = time.time()
    out = L.launch({"kind": "tool", "tool": "export", "action": "start", "run": RUN})
    assert time.time() - t < 1 and out["pending"] and L.pending(out["pending"]) == {"done": False}
    gate.append(1)
    for _ in range(200):
        r = L.pending(out["pending"])
        if r["done"]:
            break
        time.sleep(0.01)
    assert r["done"] and r["ok"] and r["job"] == "777"
    assert L.pending("nope")["done"] and not L.pending("nope")["ok"]


def test_recommend_as_data_for_the_recipe_form(kit):
    """The recipe form asks for the answer as data, to fill in its method and tuning."""
    class Json(Fake):
        def __call__(self, argv, **kw):
            self.calls.append((argv, kw))
            return subprocess.CompletedProcess(argv, 0, '{"method": "lora", "quantization": "qlora", "strategy": "ddp", "nodes": 1, "reasons": ["fits"]}', "")

    fake = Json()
    out = make(kit, fake).launch({"kind": "tool", "tool": "recommend", "action": "start", "model": "Qwen3-14B", "json": True})
    assert out["ok"] and out["data"]["strategy"] == "ddp" and "--json" in fake.calls[0][0]


def test_the_registry_list_is_cached_so_dialogs_open_at_once(kit, monkeypatch):
    """Listing the registry imports MLflow (seconds on a login node). After the first load the dialogs get the cached list at once,
    it is refreshed in the background when old, and right after a model is registered."""
    import threading
    import time
    L = make(kit, Fake())
    calls = []
    gate = threading.Event()

    def load():
        calls.append(1)
        if len(calls) > 1:
            gate.wait(5)
        return [{"name": f"m{len(calls)}", "versions": 1}]

    monkeypatch.setattr(L, "_load_models", load)
    assert L._models()[0]["name"] == "m1" and len(calls) == 1
    assert L._models()[0]["name"] == "m1" and len(calls) == 1             # fresh: no new load
    L._models_at -= launch.MODELS_TTL_S + 1                                   # old: the cached list now, a new one in the background
    t = time.time()
    assert L._models()[0]["name"] == "m1" and time.time() - t < 0.5
    gate.set()
    for _ in range(200):
        if L._models_cache[0]["name"] == "m2":
            break
        time.sleep(0.01)
    assert L._models()[0]["name"] == "m2"


def test_an_ended_training_job_restarts_with_the_recipe_its_log_names(kit, monkeypatch, tmp_path):
    from bhaskera.launcher import hub_state
    L = make(kit, Fake())
    monkeypatch.setattr(L, "_check_data", lambda r: None)
    monkeypatch.setattr(L, "_check_disk", lambda r: None)
    log = tmp_path / "logs" / "bhaskera-train-ok_77.out"
    log.parent.mkdir()
    log.write_text("starting ['python', '-m', 'bhaskera.train', '--config', 'recipes/ok.yaml']\n")
    jobs = [{"id": "77", "name": "bhaskera-train-ok", "kind": "train", "workdir": str(tmp_path), "node_count": 2},
            {"id": "78", "name": "bhaskera-serve-x", "kind": "serve", "workdir": str(tmp_path), "node_count": 1}]
    monkeypatch.setattr(hub_state, "sacct_ended", lambda hours=24: jobs)
    args, _ = L.build({"kind": "restart", "job": "77"})
    assert args[0].endswith("ok.yaml") and args[1] == "2"
    for bad in ("78", "99", "x"):
        with pytest.raises(launch.LaunchError):
            L.build({"kind": "restart", "job": bad})


def test_restart_of_a_training_job_moves_its_old_checkpoints_aside_so_it_starts_over(kit, monkeypatch, tmp_path):
    from bhaskera.launcher import hub_state
    fake = Fake()
    L = make(kit, fake)
    monkeypatch.setattr(L, "_check_data", lambda r: None)
    monkeypatch.setattr(L, "_check_disk", lambda r: None)
    ck = tmp_path / "ck"
    (ck / "step_0000010").mkdir(parents=True)
    (ck / "step_0000010" / ".complete").write_text("")
    recipe = kit / "recipes" / "ok.yaml"
    recipe.write_text(recipe.read_text() + f"checkpoint:\n  save_dir: {ck}\n")
    log = tmp_path / "logs" / "bhaskera-train-ok_77.out"
    log.parent.mkdir()
    log.write_text("starting ['python', '-m', 'bhaskera.train', '--config', 'recipes/ok.yaml']\n")
    monkeypatch.setattr(hub_state, "sacct_ended", lambda hours=24: [{"id": "77", "name": "bhaskera-train-ok", "kind": "train", "workdir": str(tmp_path), "node_count": 1}])
    _, extra = L.build({"kind": "restart", "job": "77"})
    assert launch.SET_ASIDE in extra and ck.is_dir()               # building alone moves nothing
    out = L.launch({"action": "start", "kind": "restart", "job": "77", "wait": True})
    kept = [p for p in tmp_path.iterdir() if p.name.startswith("ck.before-restart-")]
    assert out["ok"] and not ck.exists() and len(kept) == 1 and (kept[0] / "step_0000010" / ".complete").exists()
    assert str(kept[0]) in out["output"] and launch.SET_ASIDE not in fake.calls[-1][1]["env"]
    L._last = 0                                                    # nothing to move the second time: submitted as it is
    out = L.launch({"action": "start", "kind": "restart", "job": "77", "wait": True})
    assert out["ok"] and "before-restart" not in out["output"]
