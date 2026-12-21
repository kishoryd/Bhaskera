"""Router hooks: the balance loss and z-loss from hooked router logits match transformers' own numbers. CPU only."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import MixtralConfig, MixtralForCausalLM, OlmoeConfig, OlmoeForCausalLM, Qwen3MoeConfig, \
    Qwen3MoeForCausalLM
from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

from bhaskera.introspect import introspect_model
from bhaskera.trainer import loop
from bhaskera.trainer.moe import (RouterCapture, captured_aux_loss, captured_z_loss, indices_balance_loss,
                                  router_z_loss)

SMALL = dict(vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             max_position_embeddings=64)


def _models():
    return {
        "qwen3moe": lambda: Qwen3MoeForCausalLM(Qwen3MoeConfig(
            **SMALL, intermediate_size=64, moe_intermediate_size=16, num_experts=8, num_experts_per_tok=2,
            decoder_sparse_step=1, mlp_only_layers=[], router_aux_loss_coef=0.0)),
        "mixtral": lambda: MixtralForCausalLM(MixtralConfig(
            **SMALL, intermediate_size=16, num_local_experts=8, num_experts_per_tok=2, router_aux_loss_coef=0.0)),
        "olmoe": lambda: OlmoeForCausalLM(OlmoeConfig(
            **SMALL, intermediate_size=16, num_experts=8, num_experts_per_tok=2, router_aux_loss_coef=0.0)),
    }


def _batch(pad: bool):
    torch.manual_seed(0)
    ids = torch.randint(0, 64, (2, 12))
    mask = torch.ones_like(ids)
    if pad:
        mask[1, 8:] = 0
    return ids, mask


@pytest.mark.parametrize("name", ["qwen3moe", "mixtral", "olmoe"])
@pytest.mark.parametrize("pad", [False, True])
def test_hook_loss_matches_transformers(name, pad):
    torch.manual_seed(0)
    model = _models()[name]().float().eval()
    prof = introspect_model(model)
    assert prof.is_moe and len(prof.router_module_names) == 3
    ids, mask = _batch(pad)
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=mask, output_router_logits=True)
    want = load_balancing_loss_func(ref.router_logits, prof.num_experts, prof.experts_per_token, mask)

    cap = RouterCapture(model, prof)
    assert len(cap.handles) == 3
    cap.start()
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask)
    cap.stop()
    assert len(cap.records) == 3
    got = captured_aux_loss(cap, prof, mask)
    torch.testing.assert_close(got, want.float(), rtol=1e-5, atol=1e-6)

    # z-loss: the same layers, padding left out
    flat = [t.reshape(-1, t.shape[-1]) for t in ref.router_logits]
    m = mask.reshape(-1)
    zwant = sum(router_z_loss(t, m) for t in flat) / len(flat)
    torch.testing.assert_close(captured_z_loss(cap, mask), zwant)


def test_hooks_disarmed_record_nothing_and_grad_flows():
    torch.manual_seed(0)
    model = _models()["qwen3moe"]()
    prof = introspect_model(model)
    cap = RouterCapture(model, prof)
    ids, mask = _batch(False)
    model(input_ids=ids, attention_mask=mask)                 # not armed: eval or checkpoint recompute
    assert cap.records == []
    cap.start()
    out = model(input_ids=ids, attention_mask=mask, labels=ids)
    cap.stop()
    aux = captured_aux_loss(cap, prof, mask)
    aux.backward()
    assert model.model.layers[0].mlp.gate.weight.grad.abs().sum() > 0
    cap.remove()
    assert cap.handles == []


def test_wrapped_names_still_hooked():
    torch.manual_seed(0)
    model = _models()["qwen3moe"]()
    prof = introspect_model(model)
    outer = torch.nn.Module()
    outer.base_model = torch.nn.Module()
    outer.base_model.model = model                            # PEFT-like prefix
    cap = RouterCapture(outer, prof)
    assert len(cap.handles) == 3


def test_indices_formula_balanced_is_k():
    # every expert chosen equally with equal weights: E x sum(f p) = k
    E, k, T = 4, 2, 8
    idx = torch.tensor([[0, 1], [2, 3]] * (T // 2))
    w = torch.full((T, k), 0.5, requires_grad=True)
    loss = indices_balance_loss([(None, idx, w)], E)
    torch.testing.assert_close(loss, torch.tensor(float(k)))
    loss.backward()
    assert w.grad is not None


def test_loop_uses_hooks_and_skips_output_router_logits():
    torch.manual_seed(0)
    model = _models()["qwen3moe"]()
    prof = introspect_model(model)
    s = SimpleNamespace(packed=False, multimodal=False, z_loss_weight=0.001)
    cap = loop._router_capture(model, prof)
    assert cap is not None and loop._router_capture(model, prof) is cap
    ids, mask = _batch(True)
    batch = {"input_ids": ids, "attention_mask": mask, "labels": ids}
    inputs = loop._model_inputs(batch, s, prof, router_logits=False)
    assert "output_router_logits" not in inputs
    cap.start()
    out = model(**inputs)
    cap.stop()
    aux, z, routers = loop._moe_losses(out, cap, batch, s, prof)
    assert aux is not None and z is not None and len(routers.router_logits) == 3
    assert cap.records == []                                  # freed before backward
    from bhaskera.trainer.moe import compute_expert_utilization
    assert "expert/load_max" in compute_expert_utilization(routers, prof)


def test_no_routers_falls_back():
    prof = SimpleNamespace(is_moe=True, router_module_names=[], num_experts=8, experts_per_token=2)
    model = torch.nn.Linear(2, 2)
    assert loop._router_capture(model, prof) is None
