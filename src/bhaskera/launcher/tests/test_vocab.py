"""Data prepared with one model's tokenizer is refused for a model with another vocabulary, before the queue (it crashed the GPU)."""
from __future__ import annotations

import json

import pytest

from bhaskera import vocab
from bhaskera.launcher import launch


def _model(root, name, words):
    d = root / name
    d.mkdir()
    (d / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {w: i for i, w in enumerate(words)}}, "added_tokens": [{"id": len(words), "content": "<eos>"}]}))
    return str(d)


def test_same_family_shares_a_vocabulary_and_another_does_not(tmp_path):
    q14 = _model(tmp_path, "Qwen3-14B", ["a", "b", "c"])
    q30 = _model(tmp_path, "Qwen3-30B-A3B", ["a", "b", "c"])
    param = _model(tmp_path, "Param-1-2.9B-Instruct", ["x", "y", "z", "w"])
    assert vocab.same_tokenizer(q14, q30) is True
    assert vocab.same_tokenizer(param, q30) is False
    assert vocab.same_tokenizer(q14, str(tmp_path / "not-here")) is None       # unknown: nothing is decided


def test_the_launcher_refuses_data_prepared_for_another_vocabulary(tmp_path):
    param = _model(tmp_path, "Param-1-2.9B-Instruct", ["x", "y", "z", "w"])
    q30 = _model(tmp_path, "Qwen3-30B-A3B", ["a", "b", "c"])
    data = tmp_path / "train_tok"
    data.mkdir()
    (data / "metadata.json").write_text(json.dumps({"model_name": param, "seq_len": 4096}))
    recipe = tmp_path / "r.yaml"
    recipe.write_text(f"model:\n  name: {q30}\ndata:\n  tokenized_path: {data}\n")
    L = launch.Launcher(tmp_path, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=lambda *a, **k: None)
    with pytest.raises(launch.LaunchError, match="Param-1-2.9B-Instruct.*Qwen3-30B-A3B"):
        L._check_data(recipe)
    recipe.write_text(f"model:\n  name: {param}\ndata:\n  tokenized_path: {data}\n")
    L._check_data(recipe)                                                         # the model it was prepared for: fine
