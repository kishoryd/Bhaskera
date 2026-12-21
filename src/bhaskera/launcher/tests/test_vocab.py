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


def _parquet(path, rows, stats=True):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq.write_table(pa.table({"input_ids": rows, "labels": rows}), str(path), write_statistics=stats)


def test_largest_token_id_comes_from_the_file_footer(tmp_path, monkeypatch):
    _parquet(tmp_path / "a.parquet", [[1, 5, 9], [2, 300]])
    _parquet(tmp_path / "b.parquet", [[7, 256004]])
    monkeypatch.setattr(vocab, "_scan_max", lambda f: pytest.fail("the data was decoded although the footer has the answer"))
    assert vocab._max_in_this_process(str(tmp_path)) == 256004
    assert vocab.max_token_id(str(tmp_path)) == 256004                      # the same number through the child process


def test_largest_token_id_without_statistics_reads_the_column(tmp_path):
    _parquet(tmp_path / "a.parquet", [[1, 5, 9], [2, 300]], stats=False)
    assert vocab.max_token_id(str(tmp_path)) == 300


def test_largest_token_id_in_a_server_thread(tmp_path):
    """The page answers every request in its own thread; the read must work there."""
    import threading
    _parquet(tmp_path / "a.parquet", [[1, 2, 3], [4, 777]])
    out = []
    threads = [threading.Thread(target=lambda: out.append(vocab.max_token_id(str(tmp_path)))) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert out == [777] * 6


def test_largest_token_id_of_an_unreadable_folder_is_unknown(tmp_path):
    (tmp_path / "bad.parquet").write_bytes(b"not parquet")
    assert vocab.max_token_id(str(tmp_path)) is None


def test_a_failed_read_leaves_the_answer_unknown(tmp_path, monkeypatch):
    """The read runs in a child process; when it fails, the answer is unknown and the page carries on."""
    _parquet(tmp_path / "a.parquet", [[1, 2, 3]])
    monkeypatch.setattr(vocab, "_CHILD", "import os; os.abort()")
    assert vocab.max_token_id(str(tmp_path)) is None


def test_a_folder_without_parquet_files_starts_no_process(tmp_path, monkeypatch):
    monkeypatch.setattr(vocab.subprocess, "run", lambda *a, **k: pytest.fail("a process was started for an empty folder"))
    assert vocab.max_token_id(str(tmp_path)) is None
