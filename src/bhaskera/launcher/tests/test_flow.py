"""The settings the "How it runs" view draws (launcher/flow.py)."""
import json
from pathlib import Path

from bhaskera.launcher import flow

RECIPES = Path(__file__).resolve().parents[4] / "slurm" / "recipes"


def _model(tmp, name, cfg):
    d = tmp / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    return str(d)


def _recipe(tmp, src, model, **set_):
    import yaml
    raw = yaml.safe_load((RECIPES / src).read_text())
    raw["model"]["name"] = model
    for path, v in set_.items():
        cur = raw
        keys = path.split("__")
        for k in keys[:-1]:
            cur = cur.setdefault(k, {})
        cur[keys[-1]] = v
    p = tmp / src
    p.write_text(yaml.safe_dump(raw))
    return p


def test_moe_lora_with_expert_parallel(tmp_path):
    m = _model(tmp_path, "Qwen3-30B-A3B", {"model_type": "qwen3_moe", "num_hidden_layers": 48, "hidden_size": 2048, "num_attention_heads": 32,
                                           "num_key_value_heads": 4, "vocab_size": 151936, "num_experts": 128, "num_experts_per_tok": 8})
    d = flow.describe("train", recipe=str(_recipe(tmp_path, "qwen3-30b-a3b-lora-fsdp.yaml", m, training__distributed__expert_parallel=2)))
    assert d["model"]["experts"] == 128 and d["model"]["top_k"] == 8 and d["model"]["layers"] == 48
    assert d["method"]["lora"] and d["dist"]["strategy"] == "fsdp" and d["dist"]["ep"] == 2


def test_dense_full_and_strategies(tmp_path):
    m = _model(tmp_path, "Qwen3-14B", {"model_type": "qwen3", "num_hidden_layers": 40, "hidden_size": 5120, "num_attention_heads": 40, "vocab_size": 151936})
    d = flow.describe("train", recipe=str(_recipe(tmp_path, "qwen3-14b-lora-hsdp.yaml", m, lora__enabled=False)))
    assert "experts" not in d["model"] and not d["method"]["lora"] and d["dist"]["strategy"] == "hsdp"
    assert flow.describe("train", recipe=str(_recipe(tmp_path, "qwen3-14b-qlora-ddp.yaml", m)))["method"]["qlora"]
    assert flow.describe("train", recipe=str(_recipe(tmp_path, "qwen3-14b-lora-pipeline.yaml", m)))["dist"]["strategy"] == "pipeline"


def test_multimodal_text_config(tmp_path):
    m = _model(tmp_path, "VL", {"model_type": "qwen3_vl", "vision_config": {}, "text_config": {"num_hidden_layers": 36, "num_attention_heads": 32}})
    d = flow.describe("train", recipe=str(_recipe(tmp_path, "qwen3-14b-lora-fsdp.yaml", m)))
    assert d["model"]["multimodal"] and d["model"]["layers"] == 36 and d["model"]["encoders"] == ["vision"]


def test_missing_model_and_recipe(tmp_path):
    d = flow.describe("train", recipe=str(_recipe(tmp_path, "qwen3-14b-lora-ddp.yaml", "/nowhere/M")))
    assert d["model"] == {"name": "M"}
    assert "unknown" in flow.describe("train", recipe=str(tmp_path / "gone.yaml"))
    assert "unknown" in flow.describe("train")


def test_tokenize_serve_eval():
    tok = flow.describe("tokenize", recipe=str(RECIPES / "tokenize-chatml.yaml"))
    assert tok["kind"] == "tokenize" and tok["data"]["format"] == "chatml"
    s = flow.describe("serve", args=["serve", "--run", "r1", "--engine", "vllm", "--tensor-parallel", "2", "--replicas", "3"])
    assert (s["engine"], s["tp"], s["replicas"], s["run"]) == ("vllm", 2, 3, "r1")
    e = flow.describe("eval", args=["eval", "--run", "r1", "--tasks", "mmlu,gsm8k", "--num-fewshot", "5", "--skip-base"])
    assert e["tasks"] == ["mmlu", "gsm8k"] and e["shots"] == "5" and e["skip_base"]
    assert "unknown" in flow.describe("serve", args=None)
