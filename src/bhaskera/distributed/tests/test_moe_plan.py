"""Custom-code MoE blocks (moe_plan.py): a block written like BharatGen Param2 (its own gate module with grouped
top-k and a score bias, shared experts, a tuple output) gets its experts stacked and still gives the same output
and gradients. CPU, small random blocks."""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from bhaskera.distributed.moe_experts import stack_experts_for_training
from bhaskera.distributed import moe_plan

H, I, E, K = 32, 16, 8, 2


class MLP(nn.Module):
    def __init__(self, inter):
        super().__init__()
        self.gate_proj = nn.Linear(H, inter, bias=False)
        self.up_proj = nn.Linear(H, inter, bias=False)
        self.down_proj = nn.Linear(inter, H, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Gate(nn.Module):
    """Param2MoEGate: sigmoid scores, bias-corrected grouped top-k, renormalised and scaled weights."""
    def __init__(self):
        super().__init__()
        self.top_k, self.n_group, self.topk_group, self.routed_scaling_factor = K, 4, 2, 2.5
        self.weight = nn.Parameter(torch.empty(E, H))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.register_buffer("expert_bias", torch.randn(E) * 0.01)

    def forward(self, x):
        x = x.view(-1, x.shape[-1])
        logits = F.linear(x.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        s = scores + self.expert_bias
        T = s.shape[0]
        gs = s.view(T, self.n_group, -1).topk(2, dim=-1)[0].sum(-1)
        gi = torch.topk(gs, k=self.topk_group, dim=-1, sorted=False)[1]
        gm = torch.zeros_like(gs).scatter_(1, gi, 1)
        mask = gm.unsqueeze(-1).expand(T, self.n_group, E // self.n_group).reshape(T, -1)
        _, idx = torch.topk(s.masked_fill(~mask.bool(), float("-inf")), k=self.top_k, dim=-1)
        w = torch.gather(scores, 1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
        return idx, w, logits


class Block(nn.Module):
    """Param2MoESparseMoeBlock (training path)."""
    def __init__(self):
        super().__init__()
        self.num_experts_per_tok = K
        self.experts = nn.ModuleList(MLP(I) for _ in range(E))
        self.gate = Gate()
        self.shared_experts = MLP(I * 2)

    def forward(self, h):
        b, s, d = h.shape
        idx, w, logits = self.gate(h)
        x = h.view(-1, d).repeat_interleave(K, dim=0)
        flat = idx.view(-1)
        y = torch.empty_like(x)
        for i, e in enumerate(self.experts):
            y[flat == i] = e(x[flat == i])
        y = (y.view(*w.shape, -1) * w.unsqueeze(-1)).sum(1).to(h.dtype).view(b, s, d)
        y = y + self.shared_experts(h)
        return y, (logits.view(b, s, -1), idx.view(b, s, -1))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(H, H)              # trained, like a LoRA adapter
        self.layers = nn.ModuleList(Block() for _ in range(2))

    def forward(self, x):
        h = self.inp(x)
        aux = []
        for blk in self.layers:
            y, r = blk(h)
            h = h + y
            aux.append(r)
        return h, aux


def _net():
    torch.manual_seed(0)
    m = Net().float()
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith("inp") or "shared_experts" in n
    return m


def _cfg():
    return SimpleNamespace(moe=SimpleNamespace(expert_backend="auto"), model=SimpleNamespace(quantization="none"),
                           lora=SimpleNamespace(enabled=True, include_experts=False))


def _profile():
    return SimpleNamespace(is_moe=True, expert_modules=[])


def test_plan_found_for_param2_style_block():
    plan, why = moe_plan.build_plan(_net().layers[0], "experts", torch.device("cpu"))
    assert plan is not None, why
    assert plan.router_kind == "tuple" and plan.top_k == K and plan.shared_mode == "add"
    assert plan.template is not None                      # (hidden, (logits, ids)) is kept


def test_stacked_param2_block_matches_output_and_gradients():
    ref = _net()
    fast = copy.deepcopy(ref)
    n = stack_experts_for_training(fast, _cfg(), _profile())
    assert n == 2
    assert all(hasattr(b, "_bk_gate") and "experts" not in b._modules for b in fast.layers)
    x = torch.randn(2, 12, H, generator=torch.Generator().manual_seed(3))
    outs = []
    for m in (ref, fast):
        m.zero_grad()
        h, aux = m(x)
        h.pow(2).mean().backward()
        outs.append((h.detach(), aux, [p.grad.clone() for p in m.parameters() if p.requires_grad]))
    (a, aa, ga), (b, ab, gb) = outs
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
    for (l1, i1), (l2, i2) in zip(aa, ab):
        assert l1.shape == l2.shape and torch.equal(i1, i2) and torch.allclose(l1, l2)
    assert len(ga) == len(gb)
    for g1, g2 in zip(ga, gb):
        assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-4)


def test_meta_built_block_gets_the_same_plan():
    real = moe_plan.build_plan(_net().layers[0], "experts", torch.device("cpu"))[0]
    with torch.device("meta"):
        meta_blk = Block()
    meta = moe_plan.build_plan(meta_blk, "experts", torch.device("cpu"))[0]
    assert meta is not None
    for k in ("router_kind", "tuple_idx_pos", "tuple_w_pos", "scale", "top_k", "shared_mode", "template_leaves"):
        assert getattr(real, k) == getattr(meta, k)


def test_native_backend_and_trainable_experts_are_left_alone():
    m = _net()
    c = _cfg()
    c.moe.expert_backend = "native"
    assert stack_experts_for_training(m, c, _profile()) == 0
    m = _net()
    c = _cfg()
    c.lora.include_experts = True
    assert stack_experts_for_training(m, c, _profile()) == 0
    assert all("experts" in b._modules for b in m.layers)


# Sarvam-30B (SarvamMoE): experts are a ModuleList subclass called as experts(x, ids, weights), each expert applies
# its routing weight to an fp32 down-projection, the gate's weights are not scaled, and the block multiplies the
# routed sum by routed_scaling_factor before adding the shared expert.
class SarvamMLP(MLP):
    def forward(self, x, routing_weights=None):
        h = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        if routing_weights is None:
            return self.down_proj(h)
        return (F.linear(h.float(), self.down_proj.weight.float()) * routing_weights.unsqueeze(-1)).to(x.dtype)


class SarvamExperts(nn.ModuleList):
    def forward(self, x, idx, w):
        flat = idx.view(-1)
        xr = x.repeat_interleave(K, dim=0)
        y = torch.empty_like(xr)
        for i, e in enumerate(self):
            m = flat == i
            if m.any():
                y[m] = e(xr[m], w.reshape(-1)[m])
        return y.view(*w.shape, -1).to(w.dtype).sum(1).to(x.dtype)


class SarvamGate(Gate):
    def forward(self, x):
        idx, w, logits = super().forward(x)
        return idx, w / self.routed_scaling_factor, logits      # renormalised, not scaled


class SarvamBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(routed_scaling_factor=2.5, num_shared_experts=1)
        self.experts = SarvamExperts(SarvamMLP(I) for _ in range(E))
        self.gate = SarvamGate()
        self.shared_experts = SarvamMLP(I)

    def forward(self, h):
        b, s, d = h.shape
        idx, w, logits = self.gate(h)
        y = self.experts(h.view(-1, d), idx, w).view(b, s, d) * self.config.routed_scaling_factor
        y = y + self.shared_experts(h)
        return y, (logits.view(b, s, -1), idx.view(b, s, -1))


def test_sarvam_style_block_matches_output_and_gradients():
    torch.manual_seed(0)
    ref = Net()
    ref.layers = nn.ModuleList(SarvamBlock() for _ in range(2))
    for n, p in ref.named_parameters():
        p.requires_grad = n.startswith("inp")
    fast = copy.deepcopy(ref)
    plan = moe_plan.build_plan(fast.layers[0], "experts", torch.device("cpu"))[0]
    assert plan is not None and plan.router_kind == "tuple" and plan.scale == 2.5
    assert stack_experts_for_training(fast, _cfg(), _profile()) == 2
    x = torch.randn(2, 12, H, generator=torch.Generator().manual_seed(3))
    res = []
    for m in (ref, fast):
        m.zero_grad()
        h, _ = m(x)
        h.pow(2).mean().backward()
        res.append((h.detach(), ref.inp.weight.grad if m is ref else fast.inp.weight.grad))
    assert torch.allclose(res[0][0], res[1][0], atol=1e-5, rtol=1e-4)
    assert torch.allclose(res[0][1], res[1][1], atol=1e-5, rtol=1e-4)
