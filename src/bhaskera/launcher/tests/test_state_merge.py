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


def test_folder_made_while_the_page_runs_keeps_registered_data(tmp_path, monkeypatch):
    """A job started from the page makes <run folder>/.bhaskera (launched.json) after the page started: the data list stays."""
    old, new = _setup(tmp_path, monkeypatch)
    new.rmdir()
    (old / "datasets.json").write_text(json.dumps({"openhermes": {"versions": [{"version": 1, "hash": "h", "path": "/d/o"}]}}))
    assert paths.state_dir() == old
    new.mkdir()
    (new / "launched.json").write_text("{}")
    assert paths.state_dir() == new
    assert set(json.loads((new / "datasets.json").read_text())) == {"openhermes"}
    assert (new / ".merged-home").is_file()


def test_home_folder_itself_is_never_merged(tmp_path, monkeypatch):
    old, new = _setup(tmp_path, monkeypatch)
    new.rmdir()
    assert paths.state_dir() == old and not (old / ".merged-home").exists()
