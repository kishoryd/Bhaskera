"""Frozen MoE experts stored stacked for DDP / FSDP2 / HSDP (moe.expert_backend: auto): same output and the same
gradients for what is trained, experts kept as frozen parameters (so FSDP2 shards them), and the switches that leave
the model's own expert loop in place. CPU, a small randomly initialised Qwen3-MoE."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

from bhaskera.distributed.moe_experts import stack_experts_for_training  # noqa: E402
from bhaskera.introspect import introspect_model  # noqa: E402


def _model():
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
                         max_position_embeddings=64)
    m = Qwen3MoeForCausalLM(cfg).float()
    for n, p in m.named_parameters():          # LoRA-like: only the attention output projections train
        p.requires_grad = "o_proj" in n
    return m


def _native(m) -> bool:
    """transformers 5: the model already stores each block's experts as stacked 3-D weights."""
    return bool(introspect_model(m).fused_expert_modules)


def _cfg(**over):
    c = SimpleNamespace(moe=SimpleNamespace(expert_backend="auto"), model=SimpleNamespace(quantization="none"),
                        lora=SimpleNamespace(enabled=True, include_experts=False))
    for k, v in over.items():
        setattr(c, k, v)
    return c


def _run(m, ids):
    m.zero_grad()
    out = m(input_ids=ids, labels=ids, output_router_logits=True)
    out.loss.backward()
    return out.logits.detach(), [p.grad.clone() for p in m.parameters() if p.requires_grad]


def test_stacked_experts_match_the_model_and_its_gradients():
    native = _model()
    stacked = copy.deepcopy(native)
    profile = introspect_model(stacked)
    n = stack_experts_for_training(stacked, _cfg(), profile)
    assert n == 2
    ids = torch.randint(0, 97, (2, 24), generator=torch.Generator().manual_seed(1))
    from bhaskera.distributed.moe_routing import make_routing_recompute_stable
    make_routing_recompute_stable(native)         # the same routing code on both sides; only the experts differ
    a_logits, a_grads = _run(native, ids)
    b_logits, b_grads = _run(stacked, ids)
    torch.testing.assert_close(b_logits, a_logits, rtol=1e-4, atol=1e-5)
    for x, y in zip(b_grads, a_grads):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-6)


def test_experts_become_frozen_parameters_and_leave_the_per_expert_list():
    m = _model()
    if _native(m):
        pytest.skip("transformers 5 stores the experts stacked already")
    profile = introspect_model(m)
    assert profile.expert_modules
    stack_experts_for_training(m, _cfg(), profile)
    names = [n for n, _ in m.named_parameters()]
    assert any(n.endswith("_bk_gate") for n in names)
    assert not any(".experts." in n for n in names)
    assert all(not p.requires_grad for n, p in m.named_parameters() if "_bk_" in n)
    assert profile.expert_modules == []


@pytest.mark.parametrize("over", [
    {"moe": SimpleNamespace(expert_backend="native")},
    {"model": SimpleNamespace(quantization="nf4")},
    {"lora": SimpleNamespace(enabled=False, include_experts=False)},
    {"lora": SimpleNamespace(enabled=True, include_experts=True)},
])
def test_switches_that_keep_the_models_own_expert_loop(over):
    m = _model()
    assert stack_experts_for_training(m, _cfg(**over), introspect_model(m)) == 0
    assert any(".experts." in n for n, _ in m.named_parameters())


def test_an_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="expert_backend"):
        stack_experts_for_training(_model(), _cfg(moe=SimpleNamespace(expert_backend="grouped")), SimpleNamespace(is_moe=True))


def test_flops_count_only_the_active_share_of_stacked_experts():
    from bhaskera.trainer.loop import _flops_params
    m = _model()
    total = sum(p.numel() for p in m.parameters())
    native = _flops_params(m, introspect_model(m), total)
    profile = introspect_model(m)
    if _native(m):                                     # transformers 5: counted from the stacked expert weights
        experts = sum(p.numel() for e in profile.fused_expert_modules for p in e.parameters())
        assert native == total - experts + experts * 2 // 8 < total
        return
    stack_experts_for_training(m, _cfg(), profile)
    assert profile.stacked_expert_numel > 0
    assert sum(p.numel() for p in m.parameters()) == total
    stacked = _flops_params(m, profile, total)
    experts = profile.stacked_expert_numel
    assert stacked == total - experts + experts * 2 // 8
    assert stacked < total
    assert abs(stacked - native) <= 0.02 * native      # same estimate as before stacking


def test_lazy_stack_is_filled_from_the_checkpoint_files(tmp_path):
    """FSDP2 path: the stack starts empty and every tensor is read per expert from the safetensors files."""
    from bhaskera.distributed.fsdp import _read_shard_from_checkpoint, _sharded_load_plan, _stacked_sources
    src = _model()
    if _native(src):
        pytest.skip("transformers 5: see test_native_stacked_experts_are_read_from_per_expert_checkpoint_files")
    src.save_pretrained(tmp_path, safe_serialization=True)
    eager = copy.deepcopy(src)
    stack_experts_for_training(eager, _cfg(), introspect_model(eager))
    lazy = copy.deepcopy(src)
    stack_experts_for_training(lazy, _cfg(), introspect_model(lazy), lazy=True)
    stacked = _stacked_sources(lazy)
    assert len(stacked) == 2 * 3 and all(v[2] for v in stacked.values())
    named = list(lazy.named_parameters())
    plan = _sharded_load_plan(named, str(tmp_path), stacked)
    assert all(isinstance(plan[n], list) and len(plan[n]) == 8 for n in stacked)
    files: dict = {}
    for n, t in named:
        if n in stacked:
            t.data.zero_()
            _read_shard_from_checkpoint(t, files, plan[n], None, torch.device("cpu"))
    want = dict(eager.named_parameters())
    for n in stacked:
        torch.testing.assert_close(dict(named)[n], want[n], rtol=0, atol=0)


def test_native_stacked_experts_are_read_from_per_expert_checkpoint_files(tmp_path):
    """transformers 5, FSDP2 sharded load: experts.gate_up_proj / experts.down_proj are filled from the per-expert
    checkpoint tensors (gate_proj and up_proj concatenated), as transformers itself does when it loads them."""
    from safetensors.torch import save_file

    from bhaskera.distributed.fsdp import _read_shard_from_checkpoint, _sharded_load_plan
    m = _model()
    if not _native(m):
        pytest.skip("transformers 4 keeps one module per expert")
    sd = {}
    for n, t in m.state_dict().items():
        if n.endswith("experts.gate_up_proj"):
            base, half = n[: -len("gate_up_proj")], t.shape[1] // 2
            for e in range(t.shape[0]):
                sd[f"{base}{e}.gate_proj.weight"] = t[e, :half].clone()
                sd[f"{base}{e}.up_proj.weight"] = t[e, half:].clone()
        elif n.endswith("experts.down_proj"):
            base = n[: -len("down_proj")]
            for e in range(t.shape[0]):
                sd[f"{base}{e}.down_proj.weight"] = t[e].clone()
        else:
            sd[n] = t.clone()
    save_file({k: v.contiguous() for k, v in sd.items()}, str(tmp_path / "model.safetensors"))
    named = list(m.named_parameters())
    plan = _sharded_load_plan(named, str(tmp_path), {})
    stacked = [n for n, t in named if t.dim() == 3]
    assert stacked and all(isinstance(plan[n], list) and len(plan[n]) == 8 for n in stacked)
    want = {n: t.detach().clone() for n, t in named}
    files: dict = {}
    for n, t in named:
        if n in stacked:
            t.data.zero_()
            _read_shard_from_checkpoint(t, files, plan[n], None, torch.device("cpu"))
            torch.testing.assert_close(t.detach(), want[n], rtol=0, atol=0)
