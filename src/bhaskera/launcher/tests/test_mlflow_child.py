"""mlflow_child.py: the dashboard's changes to the MLflow store, made in a short-lived process so the page never loads MLflow."""
from __future__ import annotations

import pytest

from bhaskera.launcher import mlflow_child


def test_changes_are_made_by_a_child_process(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store"
    c = mlflow.tracking.MlflowClient(tracking_uri=f"file://{store}", registry_uri=f"file://{store}")
    exp = c.create_experiment("bhaskera")
    a, b, d = (c.create_run(exp).info.run_id for _ in range(3))
    c.create_registered_model("m")
    c.create_model_version("m", f"runs:/{a}/adapter", a)

    assert mlflow_child.call(str(store), "tag_version", name="m", version="1", key="bhaskera.hidden", value="1") == {"ok": True}
    assert c.get_model_version("m", "1").tags["bhaskera.hidden"] == "1"
    out = mlflow_child.call(str(store), "delete_runs", runs=[a, "f" * 32])
    assert out["done"] == [a] and list(out["failed"]) == ["f" * 32]          # one bad run does not stop the others
    assert c.get_run(a).info.lifecycle_stage == "deleted"
    assert mlflow_child.call(str(store), "terminate_runs", runs=[b])["done"] == [b]
    assert c.get_run(b).info.status == "KILLED" and c.get_run(d).info.status == "RUNNING"
    with pytest.raises(mlflow_child.MlflowChildError, match="unknown change"):
        mlflow_child.call(str(store), "drop_everything")


def test_a_child_that_gives_no_answer_is_an_error(monkeypatch):
    import subprocess
    monkeypatch.setattr(mlflow_child.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "Traceback ...\nImportError: no mlflow"))
    with pytest.raises(mlflow_child.MlflowChildError, match="no mlflow"):
        mlflow_child.call("/s", "delete_runs", runs=[])
