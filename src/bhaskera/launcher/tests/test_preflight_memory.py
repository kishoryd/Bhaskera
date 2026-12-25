"""The memory estimate before a job: full fine-tuning counts gradients and optimizer state, and a multimodal model's
language sizes are read from its text_config."""
from __future__ import annotations

from types import SimpleNamespace as NS

from bhaskera.launcher import preflight

QWEN3_14B = {"hidden_size": 5120, "num_hidden_layers": 40, "vocab_size": 151936, "intermediate_size": 17408,
             "torch_dtype": "bfloat16", "tie_word_embeddings": False}
STORED = 29_540_000_000
BUDGET = 0.92 * 80 * preflight._GIB


def cfg(lora=True, strategy="fsdp"):
    fsdp = NS(param_dtype="bfloat16", root_reshard_after_forward=False)
    return NS(training=NS(distributed=NS(strategy=strategy, fsdp=fsdp, pipeline=None), batch_size=1),
              model=NS(quantization="none", use_liger_kernel=True), lora=NS(enabled=lora), data=NS(seq_len=4096))


def test_full_fine_tuning_needs_more_gpus_than_lora():
    lora = preflight._MemoryModel(cfg(lora=True), QWEN3_14B, STORED)
    full = preflight._MemoryModel(cfg(lora=False), QWEN3_14B, STORED)
    assert lora.per_gpu(2) <= BUDGET and lora.state == 0
    assert full.per_gpu(2) > BUDGET and full.per_gpu(8) <= BUDGET
    assert full.per_gpu(2) - lora.per_gpu(2) > 80 * preflight._GIB      # about 7 bytes a parameter more per GPU on two GPUs


def test_full_fine_tuning_with_ddp_points_to_fsdp_or_lora():
    rep = preflight._Report()
    preflight._report_min_gpus(preflight._MemoryModel(cfg(lora=False, strategy="ddp"), QWEN3_14B, STORED), BUDGET, rep)
    assert rep.rows[0][0] == "FAIL" and "LoRA, or strategy: fsdp" in rep.rows[0][2]


def test_a_multimodal_model_uses_the_sizes_in_its_text_config():
    flat = preflight._MemoryModel(cfg(), QWEN3_14B, STORED)
    nested = preflight._MemoryModel(cfg(), {"model_type": "qwen3_vl", "text_config": QWEN3_14B}, STORED)
    assert nested.per_gpu(2) == flat.per_gpu(2) and nested.layers == 40
