"""Patch-embedding Conv3d run as a matmul on torch >= 2.9 with an old cuDNN (bf16 Conv3d falls off cuDNN there)."""
import torch
import torch.nn as nn

from bhaskera.models import multimodal as mm


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv3d(3, 32, (2, 4, 4), (2, 4, 4), bias=True)
        self.other = nn.Conv3d(3, 8, 3, 1, padding=1)          # not a patch embedding: left alone


def test_patched_patch_embedding_gives_the_same_output():
    torch.manual_seed(0)
    m = _Vision().double()
    x = torch.randn(10, 3, 2, 4, 4, dtype=torch.double)
    ref = m.patch(x)
    assert mm.patch_conv3d_as_linear(m, force=True) == 1
    assert m.patch._bk_conv_linear and not getattr(m.other, "_bk_conv_linear", False)
    out = m.patch(x)
    assert out.shape == ref.shape and torch.allclose(out, ref)
    big = torch.randn(1, 3, 4, 8, 8, dtype=torch.double)       # several patches per input: the normal Conv3d path
    assert m.patch(big).shape == (1, 32, 2, 2, 2)
    assert list(dict(m.named_parameters())) == ["patch.weight", "patch.bias", "other.weight", "other.bias"]


def test_gradients_match():
    torch.manual_seed(1)
    a, b = _Vision().double(), _Vision().double()
    b.load_state_dict(a.state_dict())
    mm.patch_conv3d_as_linear(b, force=True)
    x = torch.randn(6, 3, 2, 4, 4, dtype=torch.double)
    a.patch(x).pow(2).sum().backward()
    b.patch(x).pow(2).sum().backward()
    assert torch.allclose(a.patch.weight.grad, b.patch.weight.grad)
    assert torch.allclose(a.patch.bias.grad, b.patch.bias.grad)


def test_patching_is_once_and_off_when_not_needed(monkeypatch):
    m = _Vision()
    assert mm.patch_conv3d_as_linear(m, force=False) == 0
    assert mm.patch_conv3d_as_linear(m, force=True) == 1
    assert mm.patch_conv3d_as_linear(m, force=True) == 0


def test_runtime_detection(monkeypatch):
    monkeypatch.setenv("BHASKERA_CONV3D_AS_LINEAR", "1")
    assert mm._slow_conv3d_runtime()
    monkeypatch.setenv("BHASKERA_CONV3D_AS_LINEAR", "0")
    assert not mm._slow_conv3d_runtime()
    monkeypatch.delenv("BHASKERA_CONV3D_AS_LINEAR")
    monkeypatch.setattr(torch, "__version__", "2.8.0+cu128")
    assert not mm._slow_conv3d_runtime()
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu128")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91002)
    assert mm._slow_conv3d_runtime()
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 92900)
    assert not mm._slow_conv3d_runtime()
