"""The GPU a job runs on: peak lookup by name, architecture facts, and the MFU peak the training loop uses."""
from __future__ import annotations

import pytest

from bhaskera.utils import gpu_info as gi


@pytest.mark.parametrize("name,peak", [
    ("NVIDIA A100-SXM4-80GB", 312), ("NVIDIA A100 80GB PCIe", 312), ("NVIDIA H100 80GB HBM3", 989),
    ("NVIDIA H100 PCIe", 756), ("NVIDIA H100 NVL", 835), ("NVIDIA GH200 480GB", 989), ("NVIDIA H200", 989),
    ("NVIDIA L40S", 362), ("NVIDIA L4", 121), ("NVIDIA B200", 2250),
])
def test_peak_from_the_device_name(name, peak):
    assert gi.peak_tflops_for(name) == peak


def test_unknown_gpu_has_no_peak():
    assert gi.peak_tflops_for("Some Future GPU") is None


def _info(name="NVIDIA H100 80GB HBM3", cap=(9, 0)):
    return gi.GpuInfo(name=name, capability=cap, memory_gb=79.2, count=4, cpu_arch="x86_64")


def test_architecture_facts():
    h = _info()
    assert (h.family, h.sm, h.bf16, h.grouped_gemm, h.peak_tflops) == ("hopper", "sm90", True, True, 989.0)
    a = _info("NVIDIA A100-SXM4-80GB", (8, 0))
    assert (a.family, a.grouped_gemm) == ("ampere", False)
    assert _info("NVIDIA L40S", (8, 9)).family == "ada"
    assert "4 x NVIDIA H100 80GB HBM3 (sm90, hopper, 79 GB, 989 TFLOPS bf16) on x86_64" == h.summary()


def test_gpus_without_bf16_are_reported():
    v = _info("Tesla V100-SXM2-32GB", (7, 0))
    assert not v.bf16 and "no bf16" in gi.check_supported(v)[0]
    assert gi.check_supported(_info()) == []


def test_mfu_peak_prefers_the_recipe_then_the_gpu(monkeypatch):
    monkeypatch.setattr(gi, "detect", lambda: _info())
    assert gi.peak_flops(400) == 400e12
    assert gi.peak_flops(None) == 989e12
    monkeypatch.setattr(gi, "detect", lambda: _info("Some Future GPU", (12, 0)))
    assert gi.peak_flops(None) == 312e12
    monkeypatch.setattr(gi, "detect", lambda: None)
    assert gi.peak_flops(None, default_tflops=100) == 100e12
