"""Training, validation and test parts: found by name, made on request, kept with the dataset version, scored at the end."""
from __future__ import annotations

import json

import pytest

from bhaskera import dataparts, dataversions
from bhaskera.launcher import evaluate
from bhaskera.launcher.uploads import model_files_problem


def rows(path, n, start=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}]}) + "\n"
                            for i in range(start, start + n)))
    return path


def test_one_file_is_all_training(tmp_path):
    f = rows(tmp_path / "d.jsonl", 5)
    assert dataparts.find(f) == {"train": str(f), "val": None, "test": None}
    assert dataparts.find(tmp_path) == {"train": str(tmp_path), "val": None, "test": None}


def test_named_files_and_folders_are_the_parts(tmp_path):
    a = tmp_path / "a"
    for n in ("train.csv", "validation.csv", "test.csv"):
        (a / n).parent.mkdir(parents=True, exist_ok=True)
        (a / n).write_text("x,y\n1,2\n")
    p = dataparts.find(a)
    assert p == {"train": str(a / "train.csv"), "val": str(a / "validation.csv"), "test": str(a / "test.csv")}
    b = tmp_path / "b"                                         # an upload with separate parts: train/, validation/, test/
    rows(b / "train" / "x.jsonl", 3), rows(b / "train" / "y.jsonl", 3), rows(b / "validation" / "v.jsonl", 2), rows(b / "test" / "t.jsonl", 2)
    p = dataparts.find(b)
    assert p["train"] == str(b / "train") and p["val"] == str(b / "validation" / "v.jsonl") and p["test"] == str(b / "test" / "t.jsonl")
    c = tmp_path / "c"                                         # shards beside each other: links in _splits
    for n in ("train-0.jsonl", "train-1.jsonl", "test-0.jsonl"):
        rows(c / n, 2)
    p = dataparts.find(c)
    assert p["train"].endswith("_splits/train") and p["val"] is None and p["test"] == str(c / "test-0.jsonl")


def test_hold_out_makes_only_the_missing_parts(tmp_path):
    f = rows(tmp_path / "all.jsonl", 1000)
    p = dataparts.hold_out(dataparts.find(f), f, 2, 3)          # percent
    r = p["rows"]
    assert sum(r.values()) == 1000 and 5 <= r["validation"] <= 40 and 10 <= r["test"] <= 55
    lines = [set(open(p[k]).read().splitlines()) for k in ("train", "val", "test")]
    assert not (lines[0] & lines[1] or lines[0] & lines[2] or lines[1] & lines[2])
    d = tmp_path / "d"
    rows(d / "train.jsonl", 500), rows(d / "test.jsonl", 20, 900)
    p = dataparts.hold_out(dataparts.find(d), d, 0.05, 0.05)    # has a test part: only validation is made, test stays
    assert p["test"] == str(d / "test.jsonl") and p["val"].endswith("validation.jsonl") and "test" not in p["rows"]
    with pytest.raises(dataparts.PartsError, match="less than 50"):
        dataparts.hold_out(dataparts.find(f), f, 30, 30)
    pics = tmp_path / "pics"
    (pics / "x.csv").parent.mkdir()
    (pics / "x.csv").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(dataparts.PartsError):
        dataparts.hold_out(dataparts.find(pics / "x.csv"), pics / "x.csv", 2, 2)


def test_a_version_keeps_its_parts(tmp_path, monkeypatch):
    monkeypatch.setenv("BHASKERA_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(dataversions, "registry_file", lambda: tmp_path / "state" / "datasets.json")
    monkeypatch.setattr(dataversions, "describe", lambda root: {"kind": "raw", "rows": 1, "seq_len": None, "tokenizer": None, "layout": "chatml"})
    d = tmp_path / "d"
    rows(d / "train.jsonl", 10), rows(d / "test.jsonl", 2)
    v = dataversions.add("demo", str(d), parts=dataparts.find(d))
    assert v["path"] == str(d) and v["parts"]["test"] == str(d / "test.jsonl") and "val" not in v["parts"]
    assert "parts" not in dataversions.add("plain", str(d / "train.jsonl"), parts=dataparts.find(d / "train.jsonl"))


def test_model_files_are_checked_before_upload():
    ok = ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json"]
    assert model_files_problem(ok) == ""
    assert "1 of 2 weight files are missing" in model_files_problem(ok[:2])
    assert "LoRA adapter" in model_files_problem(["adapter_config.json", "adapter_model.safetensors"])
    assert "GGUF" in model_files_problem(["model.Q4_K_M.gguf"])
    assert "weight files" in model_files_problem(["config.json", "training_args.bin"])
    assert model_files_problem(["config.json", "pytorch_model.bin"]) == ""


def test_held_out_test_data_becomes_a_perplexity_task(tmp_path):
    t = rows(tmp_path / "split" / "test.jsonl", 3)
    assert evaluate.main(["init-task", "--kind", "text", "--name", "my_test", "--data", str(t), "--out", str(tmp_path / "tasks")]) == 0
    y = (tmp_path / "tasks" / "my_test.yaml").read_text()
    assert "loglikelihood_rolling" in y and "word_perplexity" in y and str(t) in y
    folder = tmp_path / "parts"
    rows(folder / "0000_a.jsonl", 1), rows(folder / "0001_b.jsonl", 1)
    assert evaluate.main(["init-task", "--kind", "text", "--name", "t2", "--data", str(folder), "--out", str(tmp_path / "tasks")]) == 0
    assert str(folder) + "/*" in (tmp_path / "tasks" / "t2.yaml").read_text()
