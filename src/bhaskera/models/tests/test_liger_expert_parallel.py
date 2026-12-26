"""Liger's fused MoE kernel is kept off with expert parallelism (it crashes on each GPU's slice of the experts)."""
import sys
import types
from types import SimpleNamespace as NS

import torch

from bhaskera.models.loader import _maybe_apply_liger_kernel


def _fake_liger(monkeypatch):
    calls = []
    pkg = types.ModuleType("liger_kernel")
    sub = types.ModuleType("liger_kernel.transformers")
    sub._apply_liger_kernel_to_instance = lambda model, **kw: calls.append(kw)
    pkg.transformers = sub
    monkeypatch.setitem(sys.modules, "liger_kernel", pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", sub)
    return calls


def _cfg(ep):
    return NS(model=NS(use_liger_kernel=True), training=NS(distributed=NS(expert_parallel=ep)))


def _model():
    m = torch.nn.Linear(2, 2)
    m.config = NS(model_type="qwen3_moe")
    return m


def test_fused_moe_off_with_expert_parallel(monkeypatch):
    calls = _fake_liger(monkeypatch)
    assert _maybe_apply_liger_kernel(_model(), _cfg(2)) is True
    assert calls == [{"swiglu": False}]


def test_all_kernels_without_expert_parallel(monkeypatch):
    calls = _fake_liger(monkeypatch)
    assert _maybe_apply_liger_kernel(_model(), _cfg(1)) is True
    assert _maybe_apply_liger_kernel(_model(), _cfg(None)) is True
    assert calls == [{}, {}]
