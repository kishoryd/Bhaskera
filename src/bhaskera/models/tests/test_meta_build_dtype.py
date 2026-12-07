"""With `dtype: auto`, every rank must end up with the same parameter dtypes: rank 0 loads the checkpoint, the other ranks
build an empty model (strategy fsdp). CPU only."""
from __future__ import annotations

import torch
import pytest
from transformers import LlamaConfig, LlamaForCausalLM

from bhaskera.models import loader


def _saved_model(folder, dtype):
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    LlamaForCausalLM(cfg).to(dtype).save_pretrained(folder)
    return str(folder)


@pytest.mark.parametrize("name, expected", [("bfloat16", torch.bfloat16), ("float16", torch.float16),
                                            ("float32", torch.float32), (None, torch.float32)])
def test_checkpoint_dtype_reads_what_the_config_records(name, expected):
    cfg = LlamaConfig()
    cfg.dtype = name
    assert loader._checkpoint_dtype(cfg) is expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_empty_model_gets_the_checkpoints_dtype_when_dtype_is_auto(tmp_path, dtype):
    path = _saved_model(tmp_path / "m", dtype)
    config = loader.AutoConfig.from_pretrained(path)
    kwargs = {"torch_dtype": "auto"}
    empty_kwargs = dict(kwargs, torch_dtype=loader._checkpoint_dtype(config))
    empty = loader._build_empty_model(config, empty_kwargs)
    real = LlamaForCausalLM.from_pretrained(path, torch_dtype="auto")
    assert {n: p.dtype for n, p in empty.named_parameters()} == {n: p.dtype for n, p in real.named_parameters()}
