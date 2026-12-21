"""LoRA with lora.include_experts: false must leave MoE experts frozen, also when transformers 5 stores them as
stacked 3-D weights (PEFT would otherwise turn "down_proj" into a target on every expert). CPU, tiny Qwen3-MoE."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

from bhaskera.introspect import introspect_model  # noqa: E402
from bhaskera.models.lora import apply_lora  # noqa: E402


def test_lora_stays_off_the_experts_and_reaches_the_dense_mlp():
    torch.manual_seed(0)
    m = Qwen3MoeForCausalLM(Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, moe_intermediate_size=16, num_experts=8, num_experts_per_tok=2,
        decoder_sparse_step=1, mlp_only_layers=[1]))            # layer 1 has a plain (dense) MLP
    cfg = NS(lora=NS(enabled=True, r=4, alpha=8, dropout=0.0, include_experts=False, modules_to_save=[], encoders=[],
                     target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]),
             training=NS(distributed=NS(strategy="ddp")))
    model = apply_lora(m, cfg, introspect_model(m))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert not any(".experts." in n for n in trainable), [n for n in trainable if ".experts." in n][:4]
    assert any("layers.1.mlp.down_proj.lora_A" in n for n in trainable)
    assert any("layers.0.self_attn.q_proj.lora_A" in n for n in trainable)
    out = model(input_ids=torch.randint(0, 64, (1, 8)), labels=torch.randint(0, 64, (1, 8)))
    out.loss.backward()
