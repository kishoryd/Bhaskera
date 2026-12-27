"""Expert parallelism gives the same answers and the same gradients as one process holding every expert (CPU, gloo, 2 processes)."""
from __future__ import annotations

import datetime
import os
import socket
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import torch.distributed as dist  # noqa: E402

from bhaskera.distributed import expert_parallel as xp  # noqa: E402


def _config(experts=8):
    return transformers.Qwen3MoeConfig(vocab_size=96, hidden_size=32, intermediate_size=64, moe_intermediate_size=24, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=experts, num_experts_per_tok=2,
                                       decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True, max_position_embeddings=64,
                                       output_router_logits=False, tie_word_embeddings=False)


def _trainable(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for n, p in model.named_parameters():
        if ("q_proj" in n or "mlp.gate.weight" in n or "embed_tokens" in n):          # attention, the router and the embeddings learn
            p.requires_grad_(True)


def _run(rank, world, port, ep_size, result_dir, experts):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)          # a forked child inherits the parent's thread pool locked: more than one thread can hang the whole suite
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=120))
    from bhaskera.distributed.moe_routing import make_routing_recompute_stable
    cfg = _config(experts)
    torch.manual_seed(0)
    base = transformers.Qwen3MoeForCausalLM(cfg).float()
    state = {k: v.clone() for k, v in base.state_dict().items()}
    ids = torch.randint(0, 96, (2, 12), generator=torch.Generator().manual_seed(100 + rank))
    labels = ids.clone()

    # reference: the same model, every expert here, stacked the way expert_parallel starts from
    ref = base
    make_routing_recompute_stable(ref)
    _trainable(ref)
    from bhaskera.distributed.moe_experts import stack_frozen_experts
    from bhaskera.distributed.moe_routing import native_experts, routed_moe_blocks
    for _n, b, a in routed_moe_blocks(ref)[0]:
        assert native_experts(b._modules[a]) or stack_frozen_experts(b, a, "loop")   # transformers 5: stacked already
    out_ref = ref(input_ids=ids, labels=labels, use_cache=False)
    out_ref.loss.backward()
    grads_ref = {n: p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}

    # expert parallel: each rank keeps its slice of the experts
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(cfg).float()
    model.load_state_dict(state)
    _trainable(model)
    ep = xp.make_ep_group(ep_size)
    n_blocks = xp.apply_expert_parallel(model, ep, "loop")
    assert n_blocks == (2 if ep_size > 1 else 0)
    if ep_size > 1:
        first = next(m for m in model.modules() if hasattr(m, "_bk_ep"))
        local = first._bk_gate.shape[0] if hasattr(first, "_bk_gate") else first.experts.gate_up_proj.shape[0]
        assert local == first._bk_num_experts == experts // ep_size and first._bk_total_experts == experts
    else:
        make_routing_recompute_stable(model)          # no expert parallelism: the plain model, as the loader leaves it
    out = model(input_ids=ids, labels=labels, use_cache=False)
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    torch.testing.assert_close(out.loss, out_ref.loss, rtol=1e-4, atol=1e-5)
    assert set(grads) == set(grads_ref) and any("mlp.gate" in n for n in grads) and any("q_proj" in n for n in grads)
    for n in grads_ref:
        torch.testing.assert_close(grads[n], grads_ref[n], rtol=2e-3, atol=2e-5, msg=lambda m, n=n: f"{n}: {m}")
    dist.barrier()
    open(os.path.join(result_dir, f"ok{rank}"), "w").write("ok")
    dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("world,ep_size", [(2, 2), (4, 2), (2, 1)])
def test_same_loss_and_gradients_as_one_process(world, ep_size):
    # Each rank is a fresh Python process. Forking this one is not safe: after earlier tests ran autograd here, PyTorch cannot fork
    # ("Unable to handle autograd's threading in combination with fork-based multiprocessing"), and in the full suite that hung the workers.
    import subprocess
    import sys
    src = str(Path(__file__).resolve().parents[3])
    port = _free_port()
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", ""), "OMP_NUM_THREADS": "1"}
        code = ("from bhaskera.launcher.tests.test_expert_parallel import _run; "
                f"_run(int(__import__('sys').argv[1]), {world}, {port}, {ep_size}, {d!r}, 8)")
        procs = [subprocess.Popen([sys.executable, "-c", code, str(r)], cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                 for r in range(world)]
        try:
            outs = [p.communicate(timeout=300)[0] for p in procs]           # never let a stuck worker stall the whole suite
        except subprocess.TimeoutExpired:
            pytest.fail("expert-parallel workers did not finish in 300 s")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
        bad = [(r, o[-1500:]) for r, (p, o) in enumerate(zip(procs, outs)) if p.returncode]
        assert not bad, bad
        assert sorted(f for f in os.listdir(d) if f.startswith("ok")) == [f"ok{r}" for r in range(world)]


def test_groups_and_errors():
    with pytest.raises(ValueError, match="must divide"):
        xp.make_ep_group(3, world_size=4, rank=0)
    assert xp.make_ep_group(1, world_size=4, rank=2).size == 1
    cfg = _config(6)
    model = transformers.Qwen3MoeForCausalLM(cfg)
    ep = xp.EPGroup(None, 4, 0)
    with pytest.raises(ValueError, match="evenly"):
        xp.apply_expert_parallel(model, ep, "loop")
    dense = transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                                                    num_attention_heads=2))
    with pytest.raises(ValueError, match="no routed MoE block"):
        xp.apply_expert_parallel(dense, xp.EPGroup(None, 2, 0))


def test_loader_refuses_unsupported_combinations():
    from types import SimpleNamespace as NS
    from bhaskera.models.loader import _share_experts
    d = lambda **k: NS(strategy="ddp", expert_parallel=2, context_parallel=1, pipeline=NS(moe_experts="auto"), **k)
    mk = lambda dist_cfg, quant="none", lora=True, inc=False: NS(training=NS(distributed=dist_cfg), model=NS(quantization=quant),
                                                                  lora=NS(enabled=lora, include_experts=inc))
    with pytest.raises(ValueError, match="strategy: ddp"):
        _share_experts(None, mk(NS(strategy="fsdp", expert_parallel=2, context_parallel=1, pipeline=NS())))
    with pytest.raises(ValueError, match="QLoRA"):
        _share_experts(None, mk(d(), quant="qlora"))
    with pytest.raises(ValueError, match="include_experts"):
        _share_experts(None, mk(d(), inc=True))
    with pytest.raises(ValueError, match="include_experts"):
        _share_experts(None, mk(d(), lora=False))


def test_context_parallel_settings_are_checked_and_labels_shifted(monkeypatch):
    from types import SimpleNamespace as NS
    from bhaskera.distributed import context_parallel as cpx

    def cfg(**over):
        d = dict(strategy="ddp", context_parallel=2, expert_parallel=1)
        d.update(over.pop("dist", {}))
        return NS(training=NS(distributed=NS(**d)), model=NS(attn_impl=over.get("attn", "sdpa")), data=NS(runtime_packing=over.get("pack", False), seq_len=over.get("seq", 4096)))
    monkeypatch.delenv("BHASKERA_EXPERIMENTAL", raising=False)
    with pytest.raises(ValueError, match="experimental"):
        cpx.validate(cfg())
    monkeypatch.setenv("BHASKERA_EXPERIMENTAL", "1")
    cpx.validate(cfg())
    cpx.validate(cfg(dist={"context_parallel": 1}, attn="eager"))                    # off: nothing is checked
    cpx.validate(cfg(dist={"strategy": "fsdp"}))                                    # FSDP2 / HSDP: allowed
    cpx.validate(cfg(dist={"expert_parallel": 2}))                                  # with expert parallelism: allowed
    for kw, word in (({"dist": {"strategy": "pipeline"}}, "not pipeline"), ({"attn": "flash_attention_2"}, "sdpa"), ({"pack": True}, "runtime_packing"),
                     ({"seq": 4097}, "divisible by 2")):
        with pytest.raises(ValueError, match=word):
            cpx.validate(cfg(**kw))
    with pytest.raises(ValueError, match="multimodal"):
        cpx.validate(cfg(), NS(is_moe=False, is_multimodal=True))
    cpx.validate(cfg(), NS(is_moe=True, is_multimodal=False))                       # MoE text models are allowed
    labels = torch.tensor([[5, 6, 7, -100]])
    assert cpx.shifted_labels(labels).tolist() == [[6, 7, -100, -100]]
