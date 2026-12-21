"""QLoRA warns when MoE experts are stacked tensors that bitsandbytes leaves in bf16 (transformers 5)."""
import torch
from torch import nn

from bhaskera.models.quantization import unquantized_expert_bytes


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(4, 8, 6, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.zeros(4, 6, 4, dtype=torch.bfloat16))


class _Block(nn.Module):
    def __init__(self, stacked=True):
        super().__init__()
        self.q_proj = nn.Linear(6, 6).to(torch.bfloat16)
        self.mlp = nn.Module()
        if stacked:
            self.mlp.experts = _Experts()
        else:
            self.mlp.experts = nn.ModuleList([nn.Linear(6, 6) for _ in range(4)])


def test_stacked_experts_counted():
    assert unquantized_expert_bytes(_Block()) == (4 * 8 * 6 + 4 * 6 * 4) * 2


def test_linear_experts_and_dense_layers_not_counted():
    assert unquantized_expert_bytes(_Block(stacked=False)) == 0
