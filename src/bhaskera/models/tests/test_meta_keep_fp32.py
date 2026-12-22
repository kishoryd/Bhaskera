"""The meta build keeps the tensors a model lists in _keep_in_fp32_modules_strict in fp32, as from_pretrained does on
rank 0 (Sarvam-30B: router weight and score bias). Otherwise FSDP's start-up check sees different dtypes per rank."""
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

from bhaskera.models.loader import _build_empty_model  # noqa: E402


class _FP32Gate(Qwen3MoeForCausalLM):
    _keep_in_fp32_modules_strict = ["mlp.gate.weight"]


def test_meta_build_keeps_fp32_tensors():
    cfg = Qwen3MoeConfig(vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         num_experts=8, num_experts_per_tok=2)
    m = _build_empty_model(cfg, {"torch_dtype": torch.bfloat16}, _FP32Gate)
    d = {n: p.dtype for n, p in m.named_parameters()}
    assert all(p.is_meta for p in m.parameters())
    assert d["model.layers.0.mlp.gate.weight"] == torch.float32
    assert d["model.layers.0.self_attn.q_proj.weight"] == torch.bfloat16
