"""
Full fine-tuning of an MoE under FSDP2 when the model's own expert loop skips experts on one rank only.

Rank 1's routers are pushed onto experts 0 and 1, so experts 2-7 run on rank 0 and never on rank 1. With one FSDP unit
per expert the all-gathers go out of step and the job hangs; the experts now stay in their layer's unit and
touch_skipped_experts gives the skipped ones a zero gradient. The FSDP gradients must equal the mean of the two
ranks' gradients computed on one GPU without FSDP.

    torchrun --nproc_per_node=2 -m bhaskera.distributed.tests.test_fsdp_skipped_experts
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard

from bhaskera.distributed.fsdp import touch_skipped_experts


def _build(device):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=64, moe_intermediate_size=16, num_experts=8,
                         num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[], router_aux_loss_coef=0.0,
                         attn_implementation="eager")
    with torch.device(device):
        return Qwen3MoeForCausalLM(cfg).float()


def _push_to_two_experts(model):
    def hook(mod, args, out):
        bias = torch.zeros(out.shape[-1], device=out.device, dtype=out.dtype)
        bias[:2] = 100.0
        return out + bias
    return [l.mlp.gate.register_forward_hook(hook) for l in model.model.layers]


def _batch(r, device):
    g = torch.Generator().manual_seed(100 + r)
    return torch.randint(0, 128, (2, 16), generator=g).to(device)


def main() -> int:
    from datetime import timedelta
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)

    # reference: both ranks' batches on one GPU, rank 1's with the pushed routers
    ref = _build(device)
    grads = {}
    for r in range(2):
        hooks = _push_to_two_experts(ref) if r == 1 else []
        ids = _batch(r, device)
        ref.zero_grad()
        ref(input_ids=ids, labels=ids).loss.backward()
        for n, p in ref.named_parameters():
            g = p.grad if p.grad is not None else torch.zeros_like(p)
            grads[n] = grads.get(n, 0) + g / 2
        for h in hooks:
            h.remove()

    print(f"[rank {rank}] reference done", flush=True)
    model = _build(device)
    assert touch_skipped_experts(model) == 2
    if rank == 1:
        _push_to_two_experts(model)
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    ids = _batch(rank, device)
    loss = model(input_ids=ids, labels=ids).loss
    print(f"[rank {rank}] forward done", flush=True)
    loss.backward()                                       # hangs here (or garbles) without the fix
    torch.cuda.synchronize()
    print(f"[rank {rank}] backward done", flush=True)

    wrong = []
    for n, p in model.named_parameters():
        g = p.grad.full_tensor() if p.grad is not None else None
        if g is None or not torch.allclose(g, grads[n], rtol=1e-4, atol=1e-6):
            wrong.append(n)
    if rank == 0:
        print("skipped experts under FSDP2:", "OK" if not wrong else f"FAIL {wrong[:5]}", flush=True)
    dist.destroy_process_group()
    return 0 if not wrong else 1


if __name__ == "__main__":
    sys.exit(main())
