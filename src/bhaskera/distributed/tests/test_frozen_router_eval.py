"""A frozen MoE router that refuses training mode (Sarvam-105B's gate asserts `not self.training`) stays in eval."""
import torch
from torch import nn

from bhaskera.distributed.moe_routing import keep_frozen_routers_in_eval


class Gate(nn.Module):
    def __init__(self, h, e):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(e, h))

    def forward(self, x):
        assert not self.training
        return torch.topk(x @ self.weight.t(), 2, dim=-1)


class Block(nn.Module):
    def __init__(self, h=8, e=4):
        super().__init__()
        self.gate = Gate(h, e)
        self.experts = nn.ModuleList(nn.Linear(h, h) for _ in range(e))
        self.shared_experts = nn.Linear(h, h)

    def forward(self, x):
        w, idx = self.gate(x)
        return self.shared_experts(x) + w.sum(-1, keepdim=True) * self.experts[0](x)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Block()
        self.head = nn.Linear(8, 8)


def test_frozen_router_stays_in_eval_and_the_rest_trains():
    m = Model()
    m.mlp.gate.requires_grad_(False)
    assert keep_frozen_routers_in_eval(m) == 1
    m.train()
    assert not m.mlp.gate.training and m.mlp.training and m.head.training
    m.mlp(torch.randn(3, 8)).sum().backward()                       # no AssertionError
    assert keep_frozen_routers_in_eval(m) == 0                       # second call changes nothing


def test_trainable_router_is_left_alone():
    m = Model()
    assert keep_frozen_routers_in_eval(m) == 0
    m.train()
    assert m.mlp.gate.training
