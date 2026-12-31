"""Tokenising puts its cache in the data list, named after the source data, the model and the sequence length."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from bhaskera import dataversions as dv
from bhaskera.launcher import tokenize


@pytest.fixture
def world(tmp_path, monkeypatch):
    home, run, data = tmp_path / "home", tmp_path / "runs", tmp_path / "data"
    for folder in (home, run, data):
        folder.mkdir()
    (run / "submit.sh").write_text("")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("BHASKERA_WORKDIR", str(run))
    raw = data / "openhermes-cleaned.jsonl"
    raw.write_text('{"conversations": []}\n')
    return tmp_path, raw


def fake_cache(folder: Path, rows: int = 10) -> str:
    """A folder that looks like a tokenised cache: metadata.json and one Parquet file."""
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"model_name": "/m/Qwen3-14B", "seq_len": 4096, "num_rows": rows}))
    (folder / "part-0.parquet").write_bytes(b"PAR1" + bytes(rows) + b"PAR1")
    return str(folder)


def recipe(raw, val=None, model="/models/text/Qwen2.5-72B-Instruct"):
    return NS(model=NS(name=model), data=NS(name="local", train_path=str(raw), val_path=val, seq_len=4096))


def test_named_after_the_registered_source(world):
    _, raw = world
    dv.add("openhermes2_5-cleaned", str(raw))
    assert tokenize.cache_name(recipe(raw), "train") == "openhermes2_5-cleaned-qwen2.5-72b-instruct-4096"


def test_named_after_the_file_when_the_source_is_not_registered(world):
    _, raw = world
    assert tokenize.cache_name(recipe(raw), "train") == "openhermes-cleaned-qwen2.5-72b-instruct-4096"
    assert tokenize.cache_name(recipe(raw, val=str(raw)), "val").endswith("-4096-val")


def test_long_names_still_fit_the_rules(world):
    _, raw = world
    name = tokenize.cache_name(recipe(raw, model="/m/" + "x" * 80), "train")
    assert len(name) <= 64 and dv.NAME.match(name)


def test_finished_cache_shows_in_the_data_list(world, capsys):
    tmp, raw = world
    cache = fake_cache(tmp / "cache" / "local_train_abc")
    tokenize.register_caches({"train": cache}, recipe(raw))
    listed = {d["name"]: d["versions"][0] for d in dv.listing()}
    name = "openhermes-cleaned-qwen2.5-72b-instruct-4096"
    assert listed[name]["kind"] == "tokenized" and listed[name]["path"] == str(Path(cache).resolve())
    assert f"registered as {name} v1" in capsys.readouterr().out
    tokenize.register_caches({"train": cache}, recipe(raw))         # tokenised again: same rows, same version
    assert "(the same rows as before)" in capsys.readouterr().out


def test_records_the_data_it_was_made_from(world):
    """The page lists a tokenized cache under the dataset it came from, by this path."""
    tmp, raw = world
    tokenize.register_caches({"train": fake_cache(tmp / "cache" / "local_train_src")}, recipe(raw))
    listed = {d["name"]: d["versions"][0] for d in dv.listing()}
    assert listed["openhermes-cleaned-qwen2.5-72b-instruct-4096"]["source"]["from"] == str(raw)


def test_a_failure_is_only_a_warning(world, capsys):
    tmp, raw = world
    tokenize.register_caches({"train": str(tmp / "missing")}, recipe(raw))
    out = capsys.readouterr().out
    assert "warning: the tokenised data" in out and "python -m bhaskera.dataversions add" in out
