"""Expert parallelism for models bigger than a node's memory: every rank builds the model empty, keeps its share of
the experts and reads only that (plus the shared layers) from the safetensors files. The result must equal the
matching slice of the model loaded the ordinary way, for the checkpoint layouts real models ship in."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

from bhaskera.distributed import expert_parallel as xp  # noqa: E402
from bhaskera.models.loader import _build_empty_model  # noqa: E402

E = 4


def _qwen():
    cfg = transformers.Qwen3MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
                                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                      num_experts=E, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
                                      max_position_embeddings=32, tie_word_embeddings=False)
    return cfg, transformers.Qwen3MoeForCausalLM


def _mixtral():
    cfg = transformers.MixtralConfig(vocab_size=64, hidden_size=16, intermediate_size=8, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_local_experts=E,
                                     num_experts_per_tok=2, max_position_embeddings=32, tie_word_embeddings=False)
    return cfg, transformers.MixtralForCausalLM


def _legacy(state: dict, mixtral: bool) -> dict:
    """The state dict in the layout the published checkpoints use: one tensor per expert and projection
    (Qwen: experts.<e>.gate_proj/up_proj/down_proj; Mixtral: block_sparse_moe.experts.<e>.w1/w3/w2)."""
    out = {}
    for k, v in state.items():
        if k.endswith(".experts.gate_up_proj") or k.endswith(".experts.down_proj"):
            base, proj = k.rsplit(".", 1)
            if mixtral:
                base = base.replace(".mlp.", ".block_sparse_moe.")
            for e in range(v.shape[0]):
                if proj == "gate_up_proj":
                    g, u = v[e].chunk(2, 0)
                    names = ("w1", "w3") if mixtral else ("gate_proj", "up_proj")
                    out[f"{base}.{e}.{names[0]}.weight"], out[f"{base}.{e}.{names[1]}.weight"] = g.clone(), u.clone()
                else:
                    out[f"{base}.{e}.{'w2' if mixtral else 'down_proj'}.weight"] = v[e].clone()
        else:
            out[k.replace(".mlp.", ".block_sparse_moe.") if mixtral else k] = v.clone()
    return out


def _write(folder: Path, tensors: dict, files: int = 2) -> None:
    """Save as a sharded safetensors checkpoint with an index, like the published models."""
    keys = sorted(tensors)
    weight_map = {}
    for i in range(files):
        part = {k: tensors[k].contiguous() for k in keys[i::files]}
        fname = f"model-{i + 1:05d}-of-{files:05d}.safetensors"
        safetensors_torch.save_file(part, str(folder / fname))
        weight_map.update({k: fname for k in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def _reference(build):
    cfg, cls = build()
    torch.manual_seed(0)
    model = cls(cfg).float()
    return cfg, cls, model, {k: v.detach().clone() for k, v in model.state_dict().items()}


def _streamed(cfg, cls, folder, ep_size, ep_rank):
    model = _build_empty_model(cfg, {"torch_dtype": torch.float32}, cls)
    assert xp.missing_from_checkpoint(model, str(folder)) == []
    for p in model.parameters():
        p.requires_grad_(False)
    xp.apply_expert_parallel(model, xp.EPGroup(None, ep_size, ep_rank))
    xp.fill_from_checkpoint(model, str(folder), torch.device("cpu"))
    return model


@pytest.mark.parametrize("build,mixtral", [(_qwen, False), (_mixtral, True)], ids=["qwen3-moe", "mixtral"])
@pytest.mark.parametrize("layout", ["per-expert", "stacked"])
def test_each_rank_reads_exactly_its_own_experts(tmp_path, build, mixtral, layout):
    cfg, cls, ref, state = _reference(build)
    _write(tmp_path, _legacy(state, mixtral) if layout == "per-expert" else state)
    for ep_rank in range(2):
        model = _streamed(cfg, cls, tmp_path, 2, ep_rank)
        assert not any(t.is_meta for t in list(model.parameters()) + list(model.buffers()))
        got = model.state_dict()
        lo, hi = ep_rank * E // 2, (ep_rank + 1) * E // 2
        for k, v in state.items():
            want = v[lo:hi] if (k.endswith(".experts.gate_up_proj") or k.endswith(".experts.down_proj")) else v
            assert torch.equal(got[k], want), k


def test_rope_and_other_init_buffers_survive(tmp_path):
    cfg, cls, ref, state = _reference(_qwen)
    _write(tmp_path, _legacy(state, False))
    model = _streamed(cfg, cls, tmp_path, 2, 1)
    want = dict(ref.named_buffers())
    for name, b in model.named_buffers():
        if name in want:
            assert torch.equal(b, want[name]), name


def test_unknown_layout_is_reported_not_guessed(tmp_path):
    cfg, cls, ref, state = _reference(_qwen)
    broken = _legacy(state, False)
    broken.pop(next(k for k in broken if ".experts.1.up_proj" in k))
    _write(tmp_path, broken)
    model = _build_empty_model(cfg, {"torch_dtype": torch.float32}, cls)
    assert xp.missing_from_checkpoint(model, str(tmp_path))       # the loader then falls back to the whole-model load
