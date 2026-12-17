import json

from bhaskera import paths


def _setup(tmp_path, monkeypatch):
    home = tmp_path / "home"; run = home / "bhaskera-runs"
    (run / ".bhaskera").mkdir(parents=True); (home / ".bhaskera" / "runs" / "r1").mkdir(parents=True)
    (run / "submit.sh").write_text("#!/bin/sh\n")
    monkeypatch.setenv("HOME", str(home)); monkeypatch.setenv("BHASKERA_WORKDIR", str(run))
    return home / ".bhaskera", run / ".bhaskera"


def test_old_settings_are_brought_into_the_run_folder_once(tmp_path, monkeypatch):
    old, new = _setup(tmp_path, monkeypatch)
    (old / "datasets.json").write_text(json.dumps({
        "pokemon": {"versions": [{"version": 1, "hash": "p", "path": "/d/p"}]},
        "alpaca": {"versions": [{"version": 1, "hash": "a-old", "path": "/d/a-old"}, {"version": 2, "hash": "a", "path": "/d/a"}]}}))
    (new / "datasets.json").write_text(json.dumps({"alpaca": {"versions": [{"version": 1, "hash": "a", "path": "/d/a"}]}}))
    (old / "downloads.json").write_text(json.dumps([{"kind": "model", "path": "/m/1"}, {"kind": "model", "path": "/m/2"}]))
    (new / "downloads.json").write_text(json.dumps([{"kind": "model", "path": "/m/2"}]))
    (old / "model_folders.json").write_text(json.dumps({"/m/x": {"added": True}}))
    (old / "ports.json").write_text("{}")
    done = paths.merge_old_state()
    ds = json.loads((new / "datasets.json").read_text())
    assert set(ds) == {"alpaca", "pokemon"}
    assert [(v["version"], v["hash"]) for v in ds["alpaca"]["versions"]] == [(1, "a"), (2, "a-old")]
    assert [d["path"] for d in json.loads((new / "downloads.json").read_text())] == ["/m/2", "/m/1"]
    assert (new / "model_folders.json").is_file() and (new / "runs" / "r1").is_dir() and not (new / "ports.json").exists()
    assert "datasets.json" in done
    (new / "datasets.json").write_text("{}")             # removed later on purpose: not brought back
    assert paths.merge_old_state() == [] and (new / "datasets.json").read_text() == "{}"


def test_nothing_to_do_without_a_new_folder(tmp_path, monkeypatch):
    old, new = _setup(tmp_path, monkeypatch)
    new.rmdir()
    assert paths.merge_old_state() == []
