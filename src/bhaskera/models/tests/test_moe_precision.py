"""Router precision: fp32 router logits and router buffers restored to their checkpoint dtype. CPU only."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from bhaskera.introspect import introspect_model
from bhaskera.models.moe_precision import fp32_routers, restore_router_buffers
from bhaskera.trainer.moe import RouterCapture


def _tiny():
    torch.manual_seed(0)
    return Qwen3MoeForCausalLM(Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, moe_intermediate_size=16, num_experts=8, num_experts_per_tok=2,
        decoder_sparse_step=1, mlp_only_layers=[]))


def test_fp32_routers_logits_and_hooks():
    m = _tiny().to(torch.bfloat16)
    prof = introspect_model(m)
    assert fp32_routers(m, prof.router_module_names) == 2
    assert fp32_routers(m, prof.router_module_names) == 0          # once only
    gate = m.model.layers[0].mlp.gate
    x = torch.randn(5, 32, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = gate(x)
    out = out[0] if isinstance(out, tuple) else out         # transformers 5 routers return (logits, scores, indices)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, F.linear(x.float(), gate.weight.float()))
    cap = RouterCapture(m, prof)
    cap.start()
    m(input_ids=torch.randint(0, 64, (1, 6)))
    cap.stop()
    assert len(cap.records) == 2 and all(r[0].dtype == torch.float32 for r in cap.records)
    out.sum().backward()
    assert gate.weight.grad is not None and gate.weight.grad.dtype == torch.bfloat16


def test_router_buffer_restored_from_checkpoint(tmp_path):
    m = _tiny()
    gate = "model.layers.0.mlp.gate"
    bias = torch.randn(8, dtype=torch.float32) * 1e-3 + 1.0            # bf16 cannot hold these exactly
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    sd[gate + ".e_score_correction_bias"] = bias
    save_file(sd, str(tmp_path / "model.safetensors"))
    m = m.to(torch.bfloat16)
    m.model.layers[0].mlp.gate.register_buffer("e_score_correction_bias", bias.to(torch.bfloat16))
    m.model.layers[1].mlp.gate.register_buffer("other", torch.zeros(8, dtype=torch.bfloat16))   # not in checkpoint
    m.model.norm.register_buffer("e_score_correction_bias", torch.zeros(8, dtype=torch.bfloat16))  # not a router
    prof = introspect_model(m)
    assert restore_router_buffers(m, str(tmp_path), prof.router_module_names) == 1
    got = m.model.layers[0].mlp.gate.e_score_correction_bias
    assert got.dtype == torch.float32 and torch.equal(got, bias)
    assert m.model.layers[1].mlp.gate.other.dtype == torch.bfloat16
    assert m.model.norm.e_score_correction_bias.dtype == torch.bfloat16

    with torch.device("meta"):                                          # ranks built on meta: same dtype, no data
        mm = _tiny().to(torch.bfloat16)
    mm.model.layers[0].mlp.gate.register_buffer("e_score_correction_bias",
                                                torch.empty(8, dtype=torch.bfloat16, device="meta"))
    assert restore_router_buffers(mm, str(tmp_path), prof.router_module_names) == 1
    b = mm.model.layers[0].mlp.gate.e_score_correction_bias
    assert b.is_meta and b.dtype == torch.float32


def test_no_checkpoint_no_change(tmp_path):
    m = _tiny()
    assert restore_router_buffers(m, str(tmp_path), ["model.layers.0.mlp.gate"]) == 0
    assert restore_router_buffers(m, "Qwen/not-local", ["model.layers.0.mlp.gate"]) == 0
