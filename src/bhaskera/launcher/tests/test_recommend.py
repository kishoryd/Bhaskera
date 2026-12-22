"""recommend: the advice follows the PARAM Rudra benchmark for the five shipped model sizes."""
from __future__ import annotations

import json

import pytest

from bhaskera.launcher import recommend as rc


def adv(name, **kw):
    return rc.recommend(rc.guess_from_name(name), **kw)


def test_the_five_benchmarked_models_get_their_measured_best_setup():
    r = adv("Qwen3-14B")
    assert (r["strategy"], r["quantization"], r["recipe"]) == ("ddp", "qlora", "qwen3-14b-qlora-ddp")
    r = adv("Llama-3.3-70B-Instruct")
    assert (r["strategy"], r["quantization"], r["recipe"]) == ("ddp", "qlora", "llama-3.3-70b-qlora-ddp")


def test_mistral_large_and_the_moe_models():
    m = {"name": "Mistral-Large", "params_b": 123.0, "moe": False, "active_b": None, "multimodal": False}
    r = rc.recommend(m)
    assert r["recipe"] == "mistral-large-123b-qlora-ddp" and r["strategy"] == "ddp"
    r = adv("Qwen3-30B-A3B-Instruct-2507")
    assert (r["strategy"], r["quantization"], r["stages"], r["recipe"]) == ("ddp", None, None, "qwen3-30b-a3b-lora-ddp")
    r = rc.recommend({"name": "sarvam-105b", "params_b": 106.0, "moe": True, "active_b": 10.0, "multimodal": False})
    assert (r["strategy"], r["quantization"], r["recipe"]) == ("ddp", "qlora", "sarvam-105b-moe-qlora-ddp")
    r = adv("Qwen3-235B-A22B-Instruct-2507")
    assert (r["strategy"], r["stages"], r["recipe"], r["nodes_multiple"]) == ("pipeline", 16, "qwen3-235b-a22b-lora-pipeline", 8)


def test_small_gpu_pushes_big_dense_models_to_pipeline():
    r = adv("Llama-3.3-70B", gpu_mem_gb=24)
    assert r["strategy"] == "pipeline" and r["stages"] >= 8 and r["recipe"] == "llama-3.3-70b-lora-pipeline"


def test_full_fine_tuning_uses_fsdp_and_warns():
    r = adv("Qwen3-14B", full=True)
    assert r["strategy"] == "fsdp" and r["method"] == "full" and r["min_nodes"] == 2
    assert any("3-4x slower" in w for w in r["warnings"]) and any("export" in w for w in r["warnings"])


def test_time_and_nodes_estimates():
    r = adv("Qwen3-14B", tokens=1.24e9, nodes=8, peak_tflops=312)
    assert r["nodes"] == 8 and 5 < r["hours_estimate"] < 25          # the benchmark measured 12.5 h for this
    r = adv("Qwen3-14B", tokens=1.24e9, hours=1, peak_tflops=312, max_nodes=200)
    assert r["nodes"] >= 64 and r["hours_estimate"] <= 1.05
    r = adv("Qwen3-235B-A22B", tokens=1.24e9, nodes=7, peak_tflops=312)  # 7 is not a multiple of 8
    assert r["nodes"] == 8 and any("does not suit" in w for w in r["warnings"])
    r = adv("Qwen3-14B", tokens=1e9)
    assert "no time estimate" in " ".join(r["warnings"])
    r = adv("Qwen3-14B", tokens=1e12, hours=1, peak_tflops=312, max_nodes=16)
    assert r["nodes"] == 16 and any("allows 16" in w for w in r["warnings"])


def test_name_guessing_and_errors():
    assert rc.guess_from_name("Qwen3-30B-A3B")["active_b"] == 3.0 and rc.guess_from_name("Qwen3-30B-A3B")["moe"]
    assert rc.guess_from_name("meta-llama/Llama-3.3-70B-Instruct")["params_b"] == 70
    with pytest.raises(rc.RecommendError):
        rc.guess_from_name("my-model")
    assert rc.main(["my-model"]) == 1


def test_read_model_folder(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen3MoeForCausalLM"], "num_experts": 128, "num_experts_per_tok": 8,
                                                     "torch_dtype": "bfloat16", "max_position_embeddings": 40960}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 61_000_000_000}}))
    m = rc.read_model(tmp_path)
    assert m["moe"] and m["experts"] == 128 and abs(m["params_b"] - 30.5) < 0.1 and 2 < m["active_b"] < 6
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen2VLForConditionalGeneration"], "vision_config": {}}))
    assert rc.read_model(tmp_path)["multimodal"]
    with pytest.raises(rc.RecommendError):
        rc.read_model(tmp_path / "nothing")


def test_cli_output(capsys, tmp_path):
    assert rc.main(["--params", "70", "--tokens", "1.2e9", "--nodes", "8", "--peak-tflops", "312"]) == 0
    out = capsys.readouterr().out
    assert "QLoRA" in out and "llama-3.3-70b-qlora-ddp" in out and "nodes       8" in out
    assert rc.main(["--params", "14", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["strategy"] == "ddp"
    assert rc.main(["--params", "30", "--moe", "--active", "3.3"]) == 0
    assert "parallelism DDP" in capsys.readouterr().out
    assert rc.main(["--params", "235", "--moe", "--active", "22"]) == 0
    assert "PIPELINE" in capsys.readouterr().out
