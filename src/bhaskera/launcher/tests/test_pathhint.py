"""Path boxes suggest folders and files, so a path is picked instead of copied from a terminal."""
from __future__ import annotations

from bhaskera.launcher import pathhint


def test_an_empty_box_offers_the_starting_folders(tmp_path):
    kit = tmp_path / "bhaskera-runs"
    kit.mkdir()
    scratch = tmp_path / "scratch-me"
    scratch.mkdir()
    got = pathhint.starts(kit, {"USER": "nobody-here", "SCRATCH": str(scratch), "BHASKERA_DATA": str(tmp_path / "missing")})
    import os
    assert got == [os.path.realpath(os.path.expanduser("~")) + "/", str(scratch.resolve()) + "/"]      # home and scratch, nothing else
    assert pathhint.suggest("", "data", got) == got


def test_a_typed_path_offers_what_is_inside(tmp_path):
    d = tmp_path / "data"
    (d / "chat").mkdir(parents=True)
    (d / "train.jsonl").write_text("{}")
    (d / "notes.md").write_text("x")
    (d / ".hidden").mkdir()
    base = str(d) + "/"
    assert pathhint.suggest(base, "data", []) == [base + "chat/", base + "train.jsonl"]          # data files and folders; no hidden ones
    assert pathhint.suggest(base, "dir", []) == [base + "chat/"]
    assert pathhint.suggest(base + "tr", "data", []) == [base + "train.jsonl"]
    assert pathhint.suggest(base + "no-such/", "dir", []) == []


def test_install_folders_and_folders_you_cannot_open_are_not_offered(tmp_path):
    apps = tmp_path / "apps" / "bhaskera" / "1.1.0"
    apps.mkdir(parents=True)
    (tmp_path / "mine").mkdir()
    shut = tmp_path / "theirs"
    shut.mkdir()
    shut.chmod(0o000)
    try:
        hide = pathhint.hidden_roots({"BHASKERA_HOME": str(apps)})
        got = pathhint.suggest(str(tmp_path) + "/", "dir", [], hide)
        assert str(tmp_path) + "/mine/" in got and not any("apps" in g for g in got)
        import os
        if os.geteuid() != 0:
            assert not any("theirs" in g for g in got)
    finally:
        shut.chmod(0o755)
    # the install folder is never a starting point (checked by path: a home folder may itself have "bhaskera" in its name)
    assert not any(s.startswith(str(tmp_path / "apps")) for s in pathhint.starts(None, {"USER": "x", "BHASKERA_DATA": str(apps)}))


def test_shared_models_and_data_next_to_the_install_are_offered(tmp_path):
    """The shared models and data often sit next to the install (/home/apps/bhaskera/{models,data}): they stay visible while the install
    folders themselves (and other versions next to them) are left out."""
    top = tmp_path / "apps" / "bhaskera"
    home = top / "1.0.0"
    for d in (home / "src", top / "1.0.1", top / "models" / "text" / "Qwen3-14B", top / "data" / "text" / "nemotron-chat_train"):
        d.mkdir(parents=True)
    hide = pathhint.hidden_roots({"BHASKERA_HOME": str(home)})
    shared = [str(top / "models"), str(top / "data")]
    assert pathhint.suggest(str(tmp_path / "apps") + "/", "dir", [], hide, shared) == [str(tmp_path / "apps") + "/bhaskera/"]
    assert pathhint.suggest(str(top) + "/", "dir", [], hide, shared) == [str(top) + "/data/", str(top) + "/models/"]
    assert pathhint.suggest(str(top / "data" / "text") + "/nemo", "dir", [], hide, shared) == [str(top / "data" / "text") + "/nemotron-chat_train/"]
    assert pathhint.suggest(str(top) + "/", "dir", [], hide) == []                        # without shared folders: as before
