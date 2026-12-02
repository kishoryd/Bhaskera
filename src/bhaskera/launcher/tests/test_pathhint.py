"""Path boxes suggest folders and files, so a path is picked instead of copied from a terminal."""
from __future__ import annotations

from bhaskera.launcher import pathhint


def test_an_empty_box_offers_the_starting_folders(tmp_path):
    kit = tmp_path / "bhaskera-runs"
    kit.mkdir()
    got = pathhint.starts(kit, {"USER": "nobody-here", "BHASKERA_DATA": str(tmp_path / "missing")})
    assert got[0] == str(kit.resolve()) + "/" and all(p.endswith("/") for p in got)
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
