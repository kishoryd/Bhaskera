"""
FSDP with rank 0 built on meta too (models/loader.py, rank0_builds_on_meta), as for a checkpoint bigger than host RAM:
every rank reads its shard from the safetensors files, and rank 0 supplies only buffers and the new LoRA weights.
The result must equal the real model on every rank: weights, RoPE inv_freq, identical LoRA A on all ranks, LoRA B zero,
and the same loss.

    torchrun --nproc_per_node=2 -m bhaskera.distributed.tests.test_fsdp_rank0_meta
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard

from bhaskera.distributed.fsdp import _broadcast_pretrained_weights, rank0_tensors
from bhaskera.models.loader import _materialize_lora_on_cpu


def _config():
    from transformers import Qwen3Config
    return Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=16, attn_implementation="eager",
                       tie_word_embeddings=False)


def _lora(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))


def main() -> int:
    from accelerate import init_empty_weights
    from transformers import Qwen3ForCausalLM

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)

    torch.manual_seed(0)
    ref = Qwen3ForCausalLM(_config())
    path = [tempfile.mkdtemp(prefix="bk_r0meta_") if rank == 0 else None]
    if rank == 0:
        ref.save_pretrained(path[0])
    dist.broadcast_object_list(path, src=0)
    ref = ref.to(device)
    ref_tensors = {n: t.detach().clone() for n, t in list(ref.named_parameters()) + list(ref.named_buffers())}

    with init_empty_weights():                      # every rank, rank 0 included: no weights, real buffers
        model = Qwen3ForCausalLM(_config())
    with init_empty_weights():
        model = _lora(model)
    if rank == 0:
        torch.manual_seed(1234 + rank)
        _materialize_lora_on_cpu(model)
    sd = rank0_tensors(model, rank)
    for layer in model.base_model.model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    _broadcast_pretrained_weights(model, sd, device, ckpt_dir=path[0])

    wrong, lora_b_nonzero = [], []
    lora_a = {}
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        full = (t.full_tensor() if hasattr(t, "full_tensor") else t).to(device)
        if "lora_" in n:
            if "lora_B" in n and full.abs().sum().item() != 0:
                lora_b_nonzero.append(n)
            if "lora_A" in n:
                lora_a[n] = full
            continue
        key = n.replace("base_model.model.", "").replace(".base_layer", "")
        if not torch.equal(full, ref_tensors[key]):
            wrong.append(n)
    same_a = True
    for n, a in lora_a.items():
        a0 = a.clone()
        dist.broadcast(a0, src=0)
        same_a &= bool(torch.equal(a, a0)) and a.abs().sum().item() > 0
    ok = not wrong and not lora_b_nonzero and same_a
    print(f"[rank {rank}] 1. base tensors equal: {not wrong} {wrong[:4]}; LoRA B zero: {not lora_b_nonzero}; "
          f"LoRA A same on all ranks and set: {same_a}", flush=True)

    ids = torch.randint(0, 256, (2, 32), device=device, generator=torch.Generator(device).manual_seed(1))
    with torch.no_grad():
        loss = model(input_ids=ids, labels=ids).loss.item()
        ref_loss = ref(input_ids=ids, labels=ids).loss.item()
    same = abs(loss - ref_loss) < 1e-5
    print(f"[rank {rank}] 2. loss {loss:.6f} vs reference {ref_loss:.6f}  {'OK' if same else 'FAIL'}", flush=True)
    ok &= same

    flag = torch.tensor([1 if ok else 0], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("=== FSDP RANK0 META:", "PASS" if flag.item() else "FAIL", "===", flush=True)
    dist.destroy_process_group()
    return 0 if flag.item() else 1


if __name__ == "__main__":
    sys.exit(main())
