"""Preflight refuses expert / context parallelism combinations before the job is queued (the job would refuse them only at model load)."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from bhaskera.launcher import preflight


def cfg(ep=1, cp=1, strategy="ddp", quant="none", lora=True, include_experts=False, attn="sdpa", packing=False, seq=4096):
    return NS(training=NS(distributed=NS(expert_parallel=ep, context_parallel=cp, strategy=strategy)),
              model=NS(quantization=quant, attn_impl=attn), lora=NS(enabled=lora, include_experts=include_experts),
              data=NS(runtime_packing=packing, seq_len=seq))


MOE = {"num_experts": 32}
DENSE = {"hidden_size": 1024}


def fails(c, model, gpus=0):
    rep = preflight._Report()
    preflight._check_parallel(c, model, gpus, rep)
    return [d for s, _, d in rep.rows if s == "FAIL"]


def test_good_expert_parallel_passes():
    assert fails(cfg(ep=2), MOE, gpus=4) == []


@pytest.mark.parametrize("c,model,gpus,words", [
    (cfg(ep=2, quant="qlora"), MOE, 4, "QLoRA"),
    (cfg(ep=2, strategy="fsdp"), MOE, 4, "strategy: ddp"),
    (cfg(ep=2, include_experts=True), MOE, 4, "frozen"),
    (cfg(ep=2), DENSE, 4, "no experts"),
    (cfg(ep=3), MOE, 6, "evenly"),
    (cfg(ep=4), MOE, 6, "must divide"),
])
def test_bad_expert_parallel_is_refused(c, model, gpus, words):
    assert any(words in f for f in fails(c, model, gpus))


def test_context_parallel(monkeypatch):
    monkeypatch.setenv("BHASKERA_EXPERIMENTAL", "1")
    assert fails(cfg(cp=2), DENSE, gpus=4) == []
    assert any("multimodal" in f for f in fails(cfg(cp=2), {**DENSE, "vision_config": {}}, 4))
    assert any("divisible" in f for f in fails(cfg(cp=3, seq=4096), DENSE, 6))
    assert any("packing" in f for f in fails(cfg(cp=2, packing=True), DENSE, 4))
    assert fails(cfg(ep=2, cp=2), MOE, 4) == []                                     # together: allowed
    assert fails(cfg(cp=2, strategy="fsdp"), DENSE, 4) == []
    assert any("not pipeline" in f for f in fails(cfg(cp=2, strategy="pipeline"), DENSE, 4))
    assert fails(cfg(cp=2), MOE, gpus=4) == []                                     # MoE text models: allowed
    with_z = cfg(cp=2)
    with_z.moe = NS(router_z_loss_weight=0.001)
    assert fails(with_z, MOE, 4) == []                                             # the router z-loss works too
    monkeypatch.delenv("BHASKERA_EXPERIMENTAL")
    assert any("experimental" in f for f in fails(cfg(cp=2), DENSE, 4))


def test_pipeline_stages_must_divide_the_gpus():
    c = cfg(strategy="pipeline")
    c.training.distributed.pipeline = NS(stages=4)
    assert any("must divide the 2 GPUs" in f for f in fails(c, DENSE, 2))      # the shipped 30B recipe on one node: refused before the queue
    assert fails(c, DENSE, 8) == []
