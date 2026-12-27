"""The fast checkpoint reader must give exactly the weights transformers' own memory-mapped load gives. CPU only."""
from __future__ import annotations

import json
import os
import struct

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

import transformers.modeling_utils as mu
from bhaskera.models import fast_load


def _llama(folder, dtype=torch.float32, shard="40KB"):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    LlamaForCausalLM(cfg).to(dtype).save_pretrained(folder, max_shard_size=shard)
    return str(folder)


def _same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].dtype == sb[k].dtype, k
        assert torch.equal(sa[k], sb[k]), k


def test_sharded_checkpoint_has_several_files(tmp_path):
    files = fast_load.checkpoint_files(_llama(tmp_path / "m"))
    assert len(files) >= 4


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_same_weights_as_the_normal_load(tmp_path, dtype):
    path = _llama(tmp_path / "m")
    kw = {"torch_dtype": dtype} if dtype else {}
    want = LlamaForCausalLM.from_pretrained(path, **kw)
    with fast_load.fast_from_pretrained(path, force=True) as reader:
        assert reader is not None
        got = LlamaForCausalLM.from_pretrained(path, **kw)
    _same(want, got)
    assert reader.read_bytes == sum(os.path.getsize(f) for f in fast_load.checkpoint_files(path))
    assert reader.fallback_reads == 0


def test_moe_experts_stacked_the_same(tmp_path):
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_experts=4,
                         num_experts_per_tok=2, decoder_sparse_step=1)
    Qwen3MoeForCausalLM(cfg).save_pretrained(tmp_path / "moe", max_shard_size="30KB")
    path = str(tmp_path / "moe")
    want = Qwen3MoeForCausalLM.from_pretrained(path)
    with fast_load.fast_from_pretrained(path, force=True):
        got = Qwen3MoeForCausalLM.from_pretrained(path)
    _same(want, got)


def test_small_budget_lets_files_go_and_reads_them_again(tmp_path, monkeypatch):
    path = _llama(tmp_path / "m", shard="20KB")
    files = fast_load.checkpoint_files(path)
    want = LlamaForCausalLM.from_pretrained(path)
    monkeypatch.setenv("BHASKERA_LOAD_BUDGET_GB", "0")          # floor: two of the largest file
    monkeypatch.setenv("BHASKERA_LOAD_STREAMS", "2")
    with fast_load.fast_from_pretrained(path, force=True) as reader:
        assert reader.budget == 2 * max(os.path.getsize(f) for f in files)
        got = LlamaForCausalLM.from_pretrained(path)
    _same(want, got)


def test_tensor_asked_again_after_its_file_was_let_go(tmp_path):
    path = _llama(tmp_path / "m")
    files = fast_load.checkpoint_files(path)
    r = fast_load.CheckpointReader(files, streams=3)
    try:
        f = files[0]
        keys = [k for k in r.headers[os.path.realpath(f)][1] if k != "__metadata__"]
        first = {k: r.tensor(f, k).clone() for k in keys}
        assert r._state[os.path.realpath(f)] == "released"
        again = r.tensor(f, keys[0])
        assert torch.equal(again, first[keys[0]])
        assert r.fallback_reads == 1
    finally:
        r.close()


def test_a_file_that_cannot_be_read_whole_is_read_tensor_by_tensor(tmp_path, monkeypatch):
    path = _llama(tmp_path / "m")
    want = LlamaForCausalLM.from_pretrained(path)

    def broken(f):
        raise OSError("simulated read error")

    monkeypatch.setattr(fast_load.CheckpointReader, "_read_file", staticmethod(broken))
    with fast_load.fast_from_pretrained(path, force=True) as reader:
        got = LlamaForCausalLM.from_pretrained(path)
    _same(want, got)
    assert reader.fallback_reads > 0


def test_safe_open_is_put_back_even_after_an_error(tmp_path):
    path = _llama(tmp_path / "m")
    original = mu.safe_open
    with pytest.raises(RuntimeError):
        with fast_load.fast_from_pretrained(path, force=True):
            assert mu.safe_open is not original
            raise RuntimeError("boom")
    assert mu.safe_open is original


def test_other_files_still_open_normally(tmp_path):
    a, b = _llama(tmp_path / "a"), _llama(tmp_path / "b")
    want = LlamaForCausalLM.from_pretrained(b)
    with fast_load.fast_from_pretrained(a, force=True) as reader:
        got = LlamaForCausalLM.from_pretrained(b)
    _same(want, got)
    assert reader.read_bytes == 0 or reader.read_bytes <= sum(os.path.getsize(f) for f in fast_load.checkpoint_files(a))


def test_off_switch_and_cpu_loads_do_nothing(tmp_path, monkeypatch):
    path = _llama(tmp_path / "m")
    with fast_load.fast_from_pretrained(path, device_map=None) as r:
        assert r is None                                   # weights stay on the CPU: memory map is better there
    with fast_load.fast_from_pretrained(path, device_map={"": "cpu"}) as r:
        assert r is None
    monkeypatch.setenv("BHASKERA_FAST_LOAD", "0")
    with fast_load.fast_from_pretrained(path, force=True) as r:
        assert r is None
    with fast_load.fast_from_pretrained(str(tmp_path / "missing"), force=True) as r:
        assert r is None


@pytest.mark.parametrize("device_map, expected", [
    ({"": torch.device("cuda", 0)}, True), ({"": "cuda:1"}, True), ({"": 0}, True), (0, True), ("cuda:0", True),
    (torch.device("cuda", 1), True), ({"a": 0, "b": "cpu"}, False), ({"": "cpu"}, False), (None, False), ({}, False),
    ("cpu", False)])
def test_onto_gpu(device_map, expected):
    assert fast_load._onto_gpu(device_map, []) is expected


def test_auto_map_needs_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fast_load._onto_gpu("auto", []) is False


def _write_raw(path, tensors):
    """A safetensors file written by hand, tensors packed back to back in the given order (no alignment padding)."""
    header, blobs, off = {}, [], 0
    for name, (dtype, t) in tensors.items():
        raw = t.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": dtype, "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def test_unaligned_tensors_and_rows(tmp_path):
    p = str(tmp_path / "model.safetensors")
    a = torch.arange(3, dtype=torch.bfloat16)
    b = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 7
    c = torch.tensor([True, False, True])
    e = torch.empty(0, 5, dtype=torch.float16)
    _write_raw(p, {"a": ("BF16", a), "b": ("F32", b), "c": ("BOOL", c), "e": ("F16", e)})
    r = fast_load.CheckpointReader([p], streams=1)
    try:
        assert torch.equal(r.tensor(p, "a"), a)
        assert torch.equal(r.tensor(p, "b"), b)
        assert torch.equal(r.tensor(p, "c"), c)
        assert r.tensor(p, "e").shape == (0, 5)
    finally:
        r.close()
    assert torch.equal(fast_load.read_rows(p, "b", 1, 3), b[1:3])
    assert torch.equal(fast_load.read_rows(p, "b", 2, 2), b[2:2])


def test_files_are_read_in_the_order_the_loader_needs_them(tmp_path):
    path = _llama(tmp_path / "m", shard="20KB")
    files = fast_load.checkpoint_files(path)
    r = fast_load.CheckpointReader(files, streams=1, budget=1)
    try:
        index = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        first = fast_load._load_order(list(index))[0]
        assert r._order[0] == os.path.realpath(os.path.join(path, index[first]))
    finally:
        r.close()


def test_new_buffer_is_writable_memory():
    b = fast_load.new_buffer(1 << 20)
    mv = memoryview(b)
    mv[5] = 7
    assert len(b) == 1 << 20 and b[5] == 7 and b[0] == 0
    del mv
    assert len(fast_load.new_buffer(0)) == 0
