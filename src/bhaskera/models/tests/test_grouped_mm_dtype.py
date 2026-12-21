"""grouped_mm_bf16_only: before torch 2.9, non-bf16 expert weights must not reach torch._grouped_mm."""
import types

import pytest

torch = pytest.importorskip("torch")
from bhaskera.models.compat import grouped_mm_bf16_only


def _fake_module():
    return types.SimpleNamespace(_can_use_grouped_mm=lambda i, w, o: True)


def test_old_torch_sends_float32_to_fallback():
    m = _fake_module()
    assert grouped_mm_bf16_only(m, "2.8.0+cu128")
    x = torch.zeros(2, 2)
    assert m._can_use_grouped_mm(x, torch.zeros(1, 2, 2, dtype=torch.float32), None) is False
    assert m._can_use_grouped_mm(x, torch.zeros(1, 2, 2, dtype=torch.bfloat16), None) is True
    assert not grouped_mm_bf16_only(m, "2.8.0")      # patched once only


def test_new_torch_untouched():
    m = _fake_module()
    orig = m._can_use_grouped_mm
    assert not grouped_mm_bf16_only(m, "2.9.1")
    assert m._can_use_grouped_mm is orig
