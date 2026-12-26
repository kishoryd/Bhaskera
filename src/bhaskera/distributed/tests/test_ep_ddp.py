"""Expert parallelism under DDP: every GPU keeps its own experts. DDP copies rank 0's parameters to all ranks when it
wraps the model; without distributed/ddp.keep_expert_slices every rank ended up with rank 0's experts and trained a
broken model (loss 4.9 instead of 0.7 on Qwen3-30B-A3B). Two CPU processes, gloo."""
import datetime
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _config():
    return transformers.Qwen3MoeConfig(vocab_size=96, hidden_size=32, intermediate_size=64, moe_intermediate_size=24,
                                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                       num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
                                       norm_topk_prob=True, max_position_embeddings=64, output_router_logits=False,
                                       tie_word_embeddings=False)


def _expert_model(rank: int, ep_size: int):
    """The same tiny MoE model on every rank (seed 0), only q_proj trained, experts shared out over ep_size ranks."""
    from bhaskera.distributed import expert_parallel as xp
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(_config()).float()
    for name, p in model.named_parameters():
        p.requires_grad_("q_proj" in name)
    xp.apply_expert_parallel(model, xp.make_ep_group(ep_size), "loop")
    return model


def _expert_values(model) -> dict:
    from bhaskera.distributed.ddp import expert_slices
    tensors = dict(model.named_parameters())
    tensors.update(dict(model.named_buffers()))
    return {name: tensors[name].detach().clone() for name in expert_slices(model)}


def _run(rank: int, world: int, port: int, keep: bool, result_dir: str) -> None:
    """One rank: wrap the expert-parallel model in DDP and save whether its experts survived and its loss."""
    from torch.nn.parallel import DistributedDataParallel as DDP
    import torch.distributed as dist
    from bhaskera.distributed.ddp import keep_expert_slices
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=120))
    try:
        model = _expert_model(rank, world)
        before = _expert_values(model)
        ids = torch.randint(0, 96, (2, 12), generator=torch.Generator().manual_seed(100 + rank))
        plain_loss = model(input_ids=ids, labels=ids, use_cache=False).loss.item()
        if keep:
            keep_expert_slices(model)
        wrapped = DDP(model, find_unused_parameters=True)
        after = _expert_values(model)
        kept = all(torch.equal(before[name], after[name]) for name in before)
        ddp_loss = wrapped(input_ids=ids, labels=ids, use_cache=False).loss.item()
        torch.save({"kept": kept, "count": len(before), "plain": plain_loss, "ddp": ddp_loss},
                   os.path.join(result_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(keep: bool, tmp_path) -> list:
    # fresh processes, not fork: PyTorch cannot fork safely after earlier tests ran autograd here
    world, port = 2, _free_port()
    src = str(Path(__file__).resolve().parents[3])
    code = ("from bhaskera.distributed.tests.test_ep_ddp import _run; import sys; "
            f"_run(int(sys.argv[1]), {world}, {port}, {keep}, {str(tmp_path)!r})")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", ""), "OMP_NUM_THREADS": "1"}
    procs = [subprocess.Popen([sys.executable, "-c", code, str(r)], env=env) for r in range(world)]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    return [torch.load(tmp_path / f"rank{r}.pt") for r in range(world)]


def test_every_rank_keeps_its_own_experts_under_ddp(tmp_path):
    results = _launch(True, tmp_path)
    for rank, r in enumerate(results):
        assert r["count"] == 4, r                      # gate_up_proj and down_proj of 2 MoE layers
        assert r["kept"], f"rank {rank}: DDP overwrote this rank's experts"
        assert abs(r["ddp"] - r["plain"]) < 1e-5, (rank, r)


def test_without_it_ddp_gives_rank1_the_experts_of_rank0(tmp_path):
    """The bug this guards against, so the test above cannot pass by accident."""
    results = _launch(False, tmp_path)
    assert results[0]["kept"]
    assert not results[1]["kept"]
    assert abs(results[1]["ddp"] - results[1]["plain"]) > 1e-4
