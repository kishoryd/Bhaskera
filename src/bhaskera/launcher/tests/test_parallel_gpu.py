"""Context and expert parallelism on real GPUs (NCCL): same loss and gradients as one process. Skipped without two GPUs.

Run by pytest through ``python -m torch.distributed.run`` on this very file (worker code at the bottom).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")

SRC = str(Path(__file__).resolve().parents[3])


def _launch(mode: str):
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--master_port", str(29500 + os.getpid() % 400),
                           str(Path(__file__).resolve()), mode], env=env, cwd="/tmp", capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]
    assert proc.stdout.count(f"{mode} OK") == 2, proc.stdout[-2000:]


def test_context_parallel_matches_the_whole_sequence():
    _launch("cp")


def test_expert_parallel_on_nccl_matches_one_process():
    _launch("ep")


def test_context_parallel_on_moe_matches_the_whole_sequence():
    _launch("cpmoe")


def test_context_parallel_with_fsdp2_matches_the_whole_sequence():
    _launch("cpfsdp")


def test_context_parallel_with_expert_parallel_matches_the_whole_sequence():
    _launch("cpep")


def _cp_case(dtype_name: str, rank: int, seq: int = 64) -> str:
    import torch.distributed as dist
    from bhaskera.distributed import context_parallel as cpx
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    cfg = transformers.LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False, attn_implementation="sdpa")
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).cuda().to(dtype)
    cp = cpx.make_cp_group(2)
    group_index = rank // 2                                           # with 4 GPUs there are two groups, each on its own data
    g = torch.Generator().manual_seed(1 + group_index)
    ids = torch.randint(0, 128, (2, seq), generator=g).cuda()
    labels = ids.clone()
    labels[1, -5:] = -100                                            # right padding
    out = model(input_ids=ids, labels=labels, use_cache=False)        # the whole sequence on one GPU
    out.loss.backward()
    ref_loss = out.loss.item()
    ref = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    part = cpx.forward_loss(model, ids, labels, cp)                  # cut over the two GPUs
    got_loss = cpx.reduce_part(part, cp).item()
    for p in model.parameters():                                      # the pieces' gradients add up to the batch gradient
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=cp.group)
    loss_tol = (2e-3 if dtype_name == "fp32" else 2e-2) * max(1.0, ref_loss)
    grad_tol = 5e-3 if dtype_name == "fp32" else 5e-2
    worst = 0.0
    for n, p in model.named_parameters():
        err = (p.grad.float() - ref[n].float()).abs().max().item() / (ref[n].float().abs().max().item() + 1e-8)
        worst = max(worst, err)
    msg = f"{os.environ.get('BHASKERA_CP_IMPL', 'default')} {dtype_name} seq {seq} group {group_index} loss {got_loss:.5f} vs {ref_loss:.5f}, gradients within {worst:.1e}"
    print(f"cp CASE rank {rank} {msg}", flush=True)
    assert abs(got_loss - ref_loss) < loss_tol, (got_loss, ref_loss)
    assert worst < grad_tol, f"largest relative gradient difference {worst}"
    return msg


def _cp_worker():
    import torch.distributed as dist
    rank = dist.get_rank()
    if os.environ.get("CP_ONE"):                                      # diagnosis: one variant, "impl,dtype,seq" (a failed ring leaves the other member hanging, so one per process)
        impl, name, seq = os.environ["CP_ONE"].split(",")
        os.environ["BHASKERA_CP_IMPL"] = impl
        try:
            print("cp OK " + _cp_case(name, rank, int(seq)), flush=True)
        except BaseException as e:                                     # noqa: BLE001
            print(f"cp FAIL rank {rank} {impl} {name} seq {seq}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            os._exit(1)
        return
    msgs = [_cp_case(name, rank) for name in ("fp32", "bf16")]
    print("cp OK " + "; ".join(msgs), flush=True)


def _ep_worker():
    import torch.distributed as dist
    from bhaskera.distributed import expert_parallel as xp
    from bhaskera.distributed.moe_experts import stack_frozen_experts
    from bhaskera.distributed.moe_routing import make_routing_recompute_stable, routed_moe_blocks
    rank = dist.get_rank()
    cfg = transformers.Qwen3MoeConfig(vocab_size=96, hidden_size=32, intermediate_size=64, moe_intermediate_size=24, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=8, num_experts_per_tok=2,
                                      decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True, max_position_embeddings=64,
                                      output_router_logits=False, tie_word_embeddings=False)
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in transformers.Qwen3MoeForCausalLM(cfg).float().state_dict().items()}
    ids = torch.randint(0, 96, (2, 16), generator=torch.Generator().manual_seed(100 + rank)).cuda()

    def build():
        m = transformers.Qwen3MoeForCausalLM(cfg).float()
        m.load_state_dict(state)
        for n, p in m.named_parameters():
            p.requires_grad_(("q_proj" in n) or ("mlp.gate.weight" in n))
        return m
    ref = build()
    make_routing_recompute_stable(ref)
    for _n, b, a in routed_moe_blocks(ref)[0]:
        stack_frozen_experts(b, a, "auto")
    ref = ref.cuda()
    r = ref(input_ids=ids, labels=ids, use_cache=False)
    r.loss.backward()
    model = build()
    xp.apply_expert_parallel(model, xp.make_ep_group(2), "auto")
    model = model.cuda()
    o = model(input_ids=ids, labels=ids, use_cache=False)
    o.loss.backward()
    assert abs(o.loss.item() - r.loss.item()) < 1e-4, (o.loss.item(), r.loss.item())
    for (n, p), (_n2, q) in zip(model.named_parameters(), ref.named_parameters()):
        if q.grad is not None:
            assert torch.allclose(p.grad, q.grad, rtol=2e-3, atol=2e-5), n
    print(f"ep OK rank {rank} loss {o.loss.item():.5f}", flush=True)


def _tiny_moe_config():
    return transformers.Qwen3MoeConfig(vocab_size=96, hidden_size=32, intermediate_size=64, moe_intermediate_size=24, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=8, num_experts_per_tok=2,
                                       decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True, max_position_embeddings=128,
                                       output_router_logits=False, tie_word_embeddings=False, attn_implementation="sdpa")


def _cpmoe_case(rank: int, impl: str, seq: int) -> str:
    """The cut sequence gives the same next-token loss + balance loss, and the same gradients, as the whole sequence on one GPU."""
    import torch.distributed as dist
    import torch.nn.functional as F
    from types import SimpleNamespace as NS
    from bhaskera.distributed import context_parallel as cpx
    from bhaskera.trainer.moe import RouterCapture, global_balance_loss, router_z_loss
    os.environ["BHASKERA_CP_IMPL"] = impl
    cfg, weight = _tiny_moe_config(), 0.1
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(cfg).cuda().float()
    cp = cpx.make_cp_group(2)
    ids = torch.randint(0, 96, (2, seq), generator=torch.Generator().manual_seed(1 + rank // 2)).cuda()
    labels = ids.clone()
    labels[1, -5:] = -100
    target = cpx.shifted_labels(labels)
    out = model(input_ids=ids, output_router_logits=True, use_cache=False)
    ce = F.cross_entropy(out.logits.float().reshape(-1, 96), target.reshape(-1), ignore_index=-100, reduction="sum") / (target != -100).sum()
    aux = global_balance_loss(list(out.router_logits), 8, 2)
    z = sum(router_z_loss(t) for t in out.router_logits) / len(out.router_logits)
    (ce + weight * aux + weight * z).backward()
    ref = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    profile = NS(is_moe=True, router_module_names=["mlp.gate"], num_experts=8)
    moe = cpx.MoEBalance(RouterCapture(model, profile), 8, 2, weight, z_weight=weight)
    part = cpx.forward_loss(model, ids, labels, cp, moe=moe)
    got_ce = cpx.reduce_part(part, cp).item()
    got_aux = cpx.reduce_part(moe.part.detach(), cp).item()
    got_z = cpx.reduce_part(moe.z_part.detach(), cp).item()
    for p in model.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=cp.group)
    worst = max((p.grad - ref[n]).abs().max().item() / (ref[n].abs().max().item() + 1e-8) for n, p in model.named_parameters())
    msg = f"{impl} seq {seq} ce {got_ce:.5f} vs {ce.item():.5f} aux {got_aux:.5f} vs {aux.item():.5f} gradients within {worst:.1e}"
    print(f"cpmoe CASE rank {rank} {msg}", flush=True)
    assert abs(got_ce - ce.item()) < 2e-3 * max(1.0, ce.item()), (got_ce, ce.item())
    assert abs(got_aux - aux.item()) < 1e-4 * max(1.0, aux.item()), (got_aux, aux.item())
    assert abs(got_z - z.item()) < 1e-4 * max(1.0, z.item()), (got_z, z.item())
    assert worst < 5e-3, f"largest relative gradient difference {worst}"
    return msg


def _cpmoe_worker():
    import torch.distributed as dist
    rank = dist.get_rank()
    msgs = [_cpmoe_case(rank, "allgather", 64), _cpmoe_case(rank, "ring", 128)]
    print("cpmoe OK " + "; ".join(msgs), flush=True)


def _tiny_dense_model():
    cfg = transformers.LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=False, attn_implementation="sdpa")
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).float()


def _tiny_moe_model():
    torch.manual_seed(0)
    return transformers.Qwen3MoeForCausalLM(_tiny_moe_config()).float()


def _whole_sequence(model, ids, labels, weight: float, experts: int):
    """Reference on one GPU: next-token loss (+ weight x balance loss for MoE) and the gradients."""
    import torch.nn.functional as F
    from bhaskera.distributed import context_parallel as cpx
    from bhaskera.trainer.moe import global_balance_loss
    target = cpx.shifted_labels(labels)
    out = model(input_ids=ids, output_router_logits=bool(experts), use_cache=False)
    vocab = out.logits.shape[-1]
    ce = F.cross_entropy(out.logits.float().reshape(-1, vocab), target.reshape(-1), ignore_index=-100, reduction="sum") / (target != -100).sum()
    total = ce + (weight * global_balance_loss(list(out.router_logits), experts, 2) if experts else 0.0)
    total.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return ce.item(), grads


def _balance(model, experts: int, weight: float):
    from types import SimpleNamespace as NS
    from bhaskera.distributed import context_parallel as cpx
    from bhaskera.trainer.moe import RouterCapture
    if not experts:
        return None
    return cpx.MoEBalance(RouterCapture(model, NS(is_moe=True, router_module_names=["mlp.gate"], num_experts=experts)), experts, 2, weight)


def _worst(grads: dict, ref: dict) -> float:
    return max((grads[n].float() - ref[n].float()).abs().max().item() / (ref[n].float().abs().max().item() + 1e-8) for n in ref)


def _cpfsdp_case(rank: int, kind: str, seq: int = 128) -> str:
    """FSDP2 over the 2 GPUs and the sequence cut over the same 2 GPUs: both members run the same batch, the sharded gradients
    (reduce-scatter takes the mean over the 2 GPUs) are half the whole-sequence gradients."""
    from torch.distributed._composable.fsdp import fully_shard
    from bhaskera.distributed import context_parallel as cpx
    experts, weight = (8, 0.1) if kind == "moe" else (0, 0.0)
    build = _tiny_moe_model if kind == "moe" else _tiny_dense_model
    vocab = 96 if kind == "moe" else 128
    ids = torch.randint(0, vocab, (2, seq), generator=torch.Generator().manual_seed(3)).cuda()
    labels = ids.clone()
    ref_ce, ref = _whole_sequence(build().cuda(), ids, labels, weight, experts)
    model = build().cuda()
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    cp = cpx.make_cp_group(2)
    part = cpx.forward_loss(model, ids, labels, cp, moe=_balance(model, experts, weight))
    got_ce = cpx.reduce_part(part, cp).item()
    grads = {n: p.grad.full_tensor() * 2 for n, p in model.named_parameters() if p.grad is not None}
    worst = _worst(grads, ref)
    msg = f"{kind} ce {got_ce:.5f} vs {ref_ce:.5f} gradients within {worst:.1e}"
    print(f"cpfsdp CASE rank {rank} {msg}", flush=True)
    assert abs(got_ce - ref_ce) < 2e-3 * max(1.0, ref_ce), (got_ce, ref_ce)
    assert worst < 5e-3, f"largest relative gradient difference {worst}"
    return msg


def _cpfsdp_worker():
    import torch.distributed as dist
    rank = dist.get_rank()
    msgs = [_cpfsdp_case(rank, "dense"), _cpfsdp_case(rank, "moe")]
    print("cpfsdp OK " + "; ".join(msgs), flush=True)


def _cpep_worker(seq: int = 128) -> None:
    """Experts shared out over the 2 GPUs (frozen, as expert parallelism needs) and the sequence cut over the same 2 GPUs."""
    import torch.distributed as dist
    from bhaskera.distributed import context_parallel as cpx
    from bhaskera.distributed import expert_parallel as xp
    from bhaskera.distributed.moe_experts import stack_frozen_experts
    from bhaskera.distributed.moe_routing import make_routing_recompute_stable, native_experts, routed_moe_blocks
    rank, weight = dist.get_rank(), 0.1
    state = {k: v.clone() for k, v in _tiny_moe_model().state_dict().items()}

    def build():
        m = _tiny_moe_model()
        m.load_state_dict(state)
        for n, p in m.named_parameters():
            p.requires_grad_(("q_proj" in n) or ("mlp.gate.weight" in n) or ("embed_tokens" in n))
        return m
    ids = torch.randint(0, 96, (2, seq), generator=torch.Generator().manual_seed(5)).cuda()
    ref_model = build()
    make_routing_recompute_stable(ref_model)
    for _n, b, a in routed_moe_blocks(ref_model)[0]:
        assert native_experts(b._modules[a]) or stack_frozen_experts(b, a, "auto")
    ref_ce, ref = _whole_sequence(ref_model.cuda(), ids, ids.clone(), weight, 8)
    model = build()
    xp.apply_expert_parallel(model, xp.make_ep_group(2), "auto")
    model = model.cuda()
    cp = cpx.make_cp_group(2)
    part = cpx.forward_loss(model, ids, ids.clone(), cp, moe=_balance(model, 8, weight))
    got_ce = cpx.reduce_part(part, cp).item()
    grads = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=cp.group)
            grads[n] = p.grad
    worst = _worst(grads, ref)
    print(f"cpep CASE rank {rank} ce {got_ce:.5f} vs {ref_ce:.5f} gradients within {worst:.1e}", flush=True)
    assert abs(got_ce - ref_ce) < 2e-3 * max(1.0, ref_ce), (got_ce, ref_ce)
    assert worst < 5e-3, f"largest relative gradient difference {worst}"
    print(f"cpep OK rank {rank}", flush=True)


if __name__ == "__main__":
    import torch.distributed as dist
    mode = sys.argv[1]
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    try:
        {"cp": _cp_worker, "ep": _ep_worker, "cpmoe": _cpmoe_worker, "cpfsdp": _cpfsdp_worker, "cpep": _cpep_worker}[mode]()
    finally:
        dist.destroy_process_group()
