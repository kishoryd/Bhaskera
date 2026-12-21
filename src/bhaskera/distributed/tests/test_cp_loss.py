"""The chunked loss of context parallelism equals the plain loss, with the same gradients (distributed/context_parallel._model_loss)."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from bhaskera.distributed import context_parallel as cpx


def _tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=2, max_position_embeddings=128))
    m.lm_head.weight.requires_grad_(False)          # frozen, as with LoRA
    return m


def test_chunked_loss_and_gradients_equal_the_plain_ones(monkeypatch):
    monkeypatch.setattr(cpx, "LOSS_CHUNK", 7)       # several chunks, the last one short
    ids = torch.randint(0, 97, (2, 20))
    target = cpx.shifted_labels(ids.clone())
    valid = (target != -100).sum()
    a, b = _tiny(), _tiny()
    plain = torch.nn.functional.cross_entropy(a(input_ids=ids).logits.float().reshape(-1, 97), target.reshape(-1), ignore_index=-100, reduction="sum") / valid
    plain.backward()
    chunked = cpx._model_loss(b, target, valid, input_ids=ids)
    chunked.backward()
    assert torch.allclose(plain, chunked, atol=1e-5)
    ga, gb = a.model.embed_tokens.weight.grad, b.model.embed_tokens.weight.grad
    assert torch.allclose(ga, gb, atol=1e-5)
    assert isinstance(b.lm_head, torch.nn.Linear), "the output layer is put back after the call"


def test_a_trained_output_layer_keeps_the_plain_path(monkeypatch):
    m = _tiny()
    m.lm_head.weight.requires_grad_(True)
    seen = []
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda *a, **k: seen.append(1))
    ids = torch.randint(0, 97, (1, 9))
    t = cpx.shifted_labels(ids.clone())
    cpx._model_loss(m, t, (t != -100).sum(), input_ids=ids)
    assert seen == []
