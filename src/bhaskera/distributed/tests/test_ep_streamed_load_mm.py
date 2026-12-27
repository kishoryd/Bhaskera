"""Expert parallelism's streamed load for image-text MoE models (Qwen3-VL-MoE): the experts sit under
model.language_model and the published checkpoints store them stacked with the last two axes swapped
([E, in, out]; transformers transposes them while loading). Each rank must end up with exactly the matching slice of
what transformers itself loads, and the vision tower must be read as it is."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")
if not hasattr(transformers, "Qwen3VLMoeForConditionalGeneration"):
    pytest.skip("this transformers has no Qwen3-VL-MoE", allow_module_level=True)

from bhaskera.distributed import expert_parallel as xp  # noqa: E402
from bhaskera.distributed.fsdp import _read_rows, _read_shard_from_checkpoint, _sharded_load_plan  # noqa: E402
from bhaskera.models.loader import _build_empty_model, _ep_checkpoint_dir  # noqa: E402

E = 4
EXPERTS = (".experts.gate_up_proj", ".experts.down_proj")


def _config():
    # hidden 16, expert size 4: gate_up_proj is [E, 8, 16], so a swapped copy is told apart by its shape
    return transformers.Qwen3VLMoeConfig(
        text_config=dict(vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=4,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         num_experts=E, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
                         max_position_embeddings=64, rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]}),
        vision_config=dict(depth=2, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16, patch_size=4,
                           spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=16,
                           deepstack_visual_indexes=[0]),
        tie_word_embeddings=False)


def _published(folder: Path) -> dict:
    """A random model saved the way the published Qwen3-VL-MoE checkpoints are (experts [E, in, out], two files),
    and the state dict transformers loads back from it."""
    cfg = _config()
    torch.manual_seed(0)
    model = transformers.Qwen3VLMoeForConditionalGeneration(cfg).float()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    on_disk = {k: (v.transpose(1, 2) if k.endswith(EXPERTS) else v).contiguous() for k, v in state.items()}
    keys, weight_map = sorted(on_disk), {}
    for i in range(2):
        fname = f"model-{i + 1:05d}-of-00002.safetensors"
        part = {k: on_disk[k] for k in keys[i::2]}
        safetensors_torch.save_file(part, str(folder / fname))
        weight_map.update({k: fname for k in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    cfg.save_pretrained(folder)
    loaded = transformers.Qwen3VLMoeForConditionalGeneration.from_pretrained(folder, dtype=torch.float32)
    return {k: v.detach().clone() for k, v in loaded.state_dict().items()}


def _empty():
    return _build_empty_model(_config(), {"torch_dtype": torch.float32}, transformers.Qwen3VLMoeForConditionalGeneration)


def test_published_layout_is_stored_swapped(tmp_path):
    want = _published(tmp_path)
    k = next(k for k in want if k.endswith(".experts.gate_up_proj"))
    assert k.startswith("model.language_model.") and tuple(want[k].shape) == (E, 8, 16)


def test_each_rank_reads_exactly_its_own_experts(tmp_path):
    want = _published(tmp_path)
    for ep_rank in range(2):
        model = _empty()
        assert xp.missing_from_checkpoint(model, str(tmp_path)) == []
        for p in model.parameters():
            p.requires_grad_(False)
        xp.apply_expert_parallel(model, xp.EPGroup(None, 2, ep_rank))
        xp.fill_from_checkpoint(model, str(tmp_path), torch.device("cpu"))
        assert not any(t.is_meta for t in list(model.parameters()) + list(model.buffers()))
        got = model.state_dict()
        lo, hi = ep_rank * E // 2, (ep_rank + 1) * E // 2
        for k, v in want.items():
            assert torch.equal(got[k], v[lo:hi] if k.endswith(EXPERTS) else v), k


def test_sharded_load_reads_swapped_experts_too(tmp_path):
    """FSDP's sharded load shares the plan: swapped experts are planned as such and read back in the model's layout."""
    want = _published(tmp_path)
    model = _empty()
    named = list(model.named_parameters())
    plan = _sharded_load_plan(named, str(tmp_path))
    flagged = {n for n, entry in plan.items() if not isinstance(entry, list) and len(entry) > 2}
    assert flagged == {n for n, _ in named if n.endswith(EXPERTS)}
    open_files: dict = {}
    for n in sorted(flagged):
        dst = torch.empty(want[n].shape)
        _read_shard_from_checkpoint(dst, open_files, plan[n][0], plan[n][1], torch.device("cpu"), transposed=True)
        assert torch.equal(dst, want[n]), n


def test_multimodal_models_use_the_streamed_load(tmp_path):
    _published(tmp_path)
    cfg = SimpleNamespace(model=SimpleNamespace(name=str(tmp_path)),
                          training=SimpleNamespace(distributed=SimpleNamespace(expert_parallel=2)))
    assert _ep_checkpoint_dir(cfg, trust_remote_code=False) == str(tmp_path)
    assert _ep_checkpoint_dir(cfg, trust_remote_code=True) is None


@pytest.mark.parametrize("dtype", ["bfloat16", "float32", "int64"])
def test_plain_reads_of_expert_rows_match_safetensors(tmp_path, dtype):
    # Blocks of stacked experts are read with plain file reads, not through the memory map; same bytes either way.
    t = (torch.randn(6, 5, 3) * 100).to(getattr(torch, dtype))
    safetensors_torch.save_file({"a": torch.ones(7), "experts": t, "z": torch.zeros(2, 2)}, str(tmp_path / "m.safetensors"))
    for lo, hi in ((0, 6), (2, 4), (5, 6), (3, 3)):
        got = _read_rows(str(tmp_path / "m.safetensors"), "experts", lo, hi)
        assert got.dtype == t.dtype and torch.equal(got, t[lo:hi])
