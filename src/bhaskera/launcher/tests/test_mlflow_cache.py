"""The cached MLflow store gives the same answers as MLflow's own, and notices every change."""
import os
import time
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from mlflow.entities import Metric, Param, RunTag, ViewType  # noqa: E402
from mlflow.store.tracking.file_store import FileStore  # noqa: E402

from bhaskera.launcher import dashboard, mlflow_cache  # noqa: E402


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """A cache installed on FileStore for one test, then taken off again."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    saved = {n: FileStore.__dict__[n] for n in ("_get_run_from_info",) + mlflow_cache._WRITES if n in FileStore.__dict__}
    cache = mlflow_cache.RunCache(FileStore, tmp_path / "cache.json").install()
    yield cache
    for n, f in saved.items():
        setattr(FileStore, n, f)


def _run(store, name, steps, end=True):
    exp = store.get_experiment_by_name("e") or store.get_experiment(store.create_experiment("e"))
    run = store.create_run(exp.experiment_id, "u", int(time.time() * 1000), [], name)
    rid = run.info.run_id
    for s in range(steps):
        store.log_metric(rid, Metric("loss", 10.0 - s, int(time.time() * 1000), s))
        store.log_metric(rid, Metric("eval/loss", 20.0 - s, int(time.time() * 1000), s))
    store.log_param(rid, Param("lr", "0.001"))
    if end:
        store.update_run_info(rid, "FINISHED", int(time.time() * 1000), None)
    return exp.experiment_id, rid


def _latest(run):
    objs = getattr(run.data, "_metric_objs", None) or list(run.data.metrics)    # MLflow 3: .metrics is {key: value}, the Metric objects are kept apart
    return {m.key: (m.step, m.value) for m in objs}


def _bump(path: Path):
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def test_same_answers_and_second_read_is_cached(tmp_path, cached):
    store = FileStore(str(tmp_path / "store"))
    exp, rid = _run(store, "a", 5)
    first = store.search_runs([exp], None, ViewType.ACTIVE_ONLY)
    assert _latest(first[0]) == {"loss": (4, 6.0), "eval/loss": (4, 16.0)} and first[0].info.run_name == "a"
    misses = cached.misses
    again = store.search_runs([exp], None, ViewType.ACTIVE_ONLY)
    assert cached.misses == misses and cached.hits >= 1 and _latest(again[0]) == _latest(first[0])


def test_changes_made_through_the_server_show_at_once(tmp_path, cached):
    store = FileStore(str(tmp_path / "store"))
    exp, rid = _run(store, "a", 3)
    store.get_run(rid)
    store.set_tag(rid, RunTag("mlflow.note.content", "first"))
    store.set_tag(rid, RunTag("mlflow.note.content", "second"))          # rewrites the same file: the folder does not change
    assert store.get_run(rid).data.tags["mlflow.note.content"] == "second"
    store.log_metric(rid, Metric("loss", 0.5, int(time.time() * 1000), 9))  # MLflow lets an ended run take metrics
    assert _latest(store.get_run(rid))["loss"] == (9, 0.5)
    store.delete_run(rid)
    assert store.search_runs([exp], None, ViewType.ACTIVE_ONLY) == []


def test_changes_written_from_outside_are_found_by_the_check(tmp_path, cached):
    store = FileStore(str(tmp_path / "store"))
    exp, rid = _run(store, "a", 3)
    store.get_run(rid)
    loss = Path(store._get_run_dir(exp, rid)) / "metrics" / "loss"
    with open(loss, "a") as f:                                              # another process appends to an ended run
        f.write(f"{int(time.time() * 1000)} 0.25 7\n")
    _bump(loss)
    assert cached.check() == 1
    assert _latest(store.get_run(rid))["loss"] == (7, 0.25)


def test_running_run_reads_only_new_lines(tmp_path, cached):
    store = FileStore(str(tmp_path / "store"))
    exp, rid = _run(store, "live", 3, end=False)
    assert _latest(store.get_run(rid))["loss"] == (2, 8.0)
    loss = Path(store._get_run_dir(exp, rid)) / "metrics" / "loss"
    with open(loss, "a") as f:
        f.write(f"{int(time.time() * 1000)} 7.0 3\n{int(time.time() * 1000)} 6.5 4")   # the last line is still being written
    assert _latest(store.get_run(rid))["loss"] == (3, 7.0)
    with open(loss, "a") as f:
        f.write("\n")
    assert _latest(store.get_run(rid))["loss"] == (4, 6.5)
    store.update_run_info(rid, "FINISHED", int(time.time() * 1000), None)
    assert store.get_run(rid).info.status == "FINISHED" and _latest(store.get_run(rid))["loss"] == (4, 6.5)


def test_saved_cache_is_used_after_a_restart_and_checked(tmp_path, cached):
    store = FileStore(str(tmp_path / "store"))
    exp, a = _run(store, "a", 3)
    _, b = _run(store, "b", 3)
    assert cached.warm(store) == 2
    cached.save()
    fresh = mlflow_cache.RunCache(FileStore, tmp_path / "cache.json")
    assert fresh.load() == 2
    run_a = fresh._ended[a][3]
    assert run_a.info.run_name == "a" and _latest(run_a) == {"loss": (2, 8.0), "eval/loss": (2, 18.0)}
    _bump(Path(store._get_run_dir(exp, b)) / "metrics" / "loss")
    assert fresh.check() == 1 and set(fresh._ended) == {a}


def test_page_starts_mlflow_with_the_cache_and_can_turn_it_off(tmp_path, monkeypatch):
    cmd, env = dashboard.mlflow_ui_command("mlflow", tmp_path, ["--port", "1"])
    assert cmd[-4:] == ["--app-name", "bhaskera-cache", "--workers", "1"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(mlflow_cache.APP_DIR) and env["BHASKERA_MLFLOW_CACHE_APP"] == "1"
    assert (mlflow_cache.APP_DIR / "bhaskera_mlflow_cache-1.0.dist-info" / "entry_points.txt").read_text().count("bhaskera-cache =") == 1
    monkeypatch.setenv("BHASKERA_MLFLOW_CACHE", "0")
    cmd, env = dashboard.mlflow_ui_command("mlflow", tmp_path, ["--port", "1"])
    assert "--app-name" not in cmd and "BHASKERA_MLFLOW_CACHE_APP" not in env
