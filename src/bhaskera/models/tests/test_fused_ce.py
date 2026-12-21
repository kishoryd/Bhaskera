"""Fused linear + cross-entropy head: same loss and gradients as the model's own loss. CPU only."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from bhaskera.models import fused_ce
from bhaskera.models.fused_ce import armed_heads, fused_ce_blocker, labels_for, linear_ce, maybe_enable_fused_ce


def _cfg(on=True):
    return SimpleNamespace(model=SimpleNamespace(fused_linear_ce=on))


@pytest.mark.parametrize("bias,train_w", [(False, False), (True, True), (False, True)])
def test_linear_ce_matches_cross_entropy(bias, train_w, monkeypatch):
    monkeypatch.setattr(fused_ce, "_CHUNK_ELEMENTS", 7 * 50)        # several chunks, last one short
    torch.manual_seed(0)
    h = torch.randn(40, 16, requires_grad=True)
    w = torch.randn(50, 16, requires_grad=train_w)
    b = torch.randn(50, requires_grad=True) if bias else None
    y = torch.randint(0, 50, (40,))
    y[::5] = -100
    got = linear_ce(h, w, b, y)
    want = F.cross_entropy(F.linear(h, w, b), y, ignore_index=-100)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    gg = torch.autograd.grad(got * 3, [t for t in (h, w, b) if t is not None and t.requires_grad])
    gw = torch.autograd.grad(want * 3, [t for t in (h, w, b) if t is not None and t.requires_grad])
    for a, c in zip(gg, gw):
        torch.testing.assert_close(a, c, rtol=1e-4, atol=1e-6)


def test_all_targets_ignored_gives_zero():
    h = torch.randn(4, 8, requires_grad=True)
    w = torch.randn(10, 8)
    loss = linear_ce(h, w, None, torch.full((4,), -100))
    assert loss.item() == 0.0
    loss.backward()
    assert h.grad.abs().sum() == 0


def _tiny(tie=False):
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                        tie_word_embeddings=tie)).float()


@pytest.mark.parametrize("tie", [False, True])
def test_head_loss_and_grads_equal_model_loss(tie):
    ref = _tiny(tie)
    model = copy.deepcopy(ref)
    assert maybe_enable_fused_ce(model, _cfg())
    ids = torch.randint(0, 96, (2, 12))
    labels = ids.clone()
    labels[0, :5] = -100
    want = ref(input_ids=ids, labels=labels).loss
    want.backward()
    heads = armed_heads(model)
    assert len(heads) == 1
    with labels_for(heads, labels):
        out = model(input_ids=ids)
    assert out.logits.dim() == 0
    torch.testing.assert_close(out.logits, want, rtol=1e-5, atol=1e-6)
    out.logits.backward()
    for (n, a), (_, c) in zip(ref.named_parameters(), model.named_parameters()):
        torch.testing.assert_close(c.grad, a.grad, rtol=1e-4, atol=1e-6, msg=n)
    # unarmed: plain logits, as validation and generation need
    assert model(input_ids=ids).logits.shape == (2, 12, 96)


def test_blockers():
    assert fused_ce_blocker(_tiny(), _cfg(False)) == "model.fused_linear_ce is false"
    m = _tiny()
    m.config.final_logit_softcapping = 30.0
    assert "final_logit_softcapping" in fused_ce_blocker(m, _cfg())
    assert not maybe_enable_fused_ce(m, _cfg())


def test_lora_on_the_head_is_not_armed():
    peft = pytest.importorskip("peft")
    m = _tiny()
    maybe_enable_fused_ce(m, _cfg())
    pm = peft.get_peft_model(m, peft.LoraConfig(r=2, target_modules=["lm_head", "q_proj"]))
    assert armed_heads(pm) == []
    pm2 = peft.get_peft_model(copy.deepcopy(_tiny()), peft.LoraConfig(r=2, target_modules=["q_proj"]))
    maybe_enable_fused_ce(pm2, _cfg())
    assert len(armed_heads(pm2)) == 1
