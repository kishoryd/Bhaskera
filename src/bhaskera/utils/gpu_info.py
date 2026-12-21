"""What GPU a job runs on, and the facts that depend on it.

The training code never assumes a GPU model. It asks this module, which reads the device at run time
(name, compute capability, memory) and looks up the published dense bf16 peak for the MFU figure.
A cluster profile can still name the GPU types it has (see launcher/cluster_profile.py); this module
describes the GPU that a running process actually got.
"""
from __future__ import annotations

import logging
import platform
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Dense bf16 peak TFLOPS (no sparsity), from NVIDIA's data sheets. Matched against the device name in order,
# so the more specific names come first (H100 PCIe before H100).
_PEAKS: tuple[tuple[str, float], ...] = (
    ("GB200", 2500.0), ("B200", 2250.0), ("B100", 1750.0),
    ("GH200", 989.0), ("H200", 989.0), ("H100 NVL", 835.0), ("H100 PCIe", 756.0), ("H100", 989.0), ("H800", 989.0),
    ("H20", 148.0),
    ("L40S", 362.0), ("L40", 181.0), ("L4", 121.0), ("RTX 6000 Ada", 364.0),
    ("A100", 312.0), ("A800", 312.0), ("A40", 150.0), ("A30", 165.0), ("A10G", 70.0), ("A10", 125.0),
)

# Architecture families by compute capability major (and minor where it matters).
_ARCH = {7: "volta/turing", 8: "ampere", 9: "hopper", 10: "blackwell", 12: "blackwell"}


@dataclass(frozen=True)
class GpuInfo:
    name: str
    capability: tuple[int, int]
    memory_gb: float
    count: int
    cpu_arch: str

    @property
    def family(self) -> str:
        major, minor = self.capability
        if major == 8 and minor == 9:
            return "ada"
        return _ARCH.get(major, f"sm{major}{minor}")

    @property
    def sm(self) -> str:
        return f"sm{self.capability[0]}{self.capability[1]}"

    @property
    def bf16(self) -> bool:
        return self.capability >= (8, 0)

    @property
    def grouped_gemm(self) -> bool:
        """torch._grouped_mm runs as one kernel on Hopper and newer; on Ampere torch < 2.9 loops per expert."""
        return self.capability >= (9, 0)

    @property
    def peak_tflops(self) -> Optional[float]:
        return peak_tflops_for(self.name)

    def summary(self) -> str:
        peak = self.peak_tflops
        return (f"{self.count} x {self.name} ({self.sm}, {self.family}, {self.memory_gb:.0f} GB"
                f"{f', {peak:.0f} TFLOPS bf16' if peak else ''}) on {self.cpu_arch}")


def peak_tflops_for(name: str) -> Optional[float]:
    """The dense bf16 peak of a GPU from its name (as torch or nvidia-smi print it), or None when unknown."""
    up = (name or "").upper()
    for key, peak in _PEAKS:
        if key.upper() in up:
            return peak
    return None


# Families by name, for places that know a GPU only by its name (a cluster profile, before any job runs).
_FAMILY_BY_NAME = (("GB200", "blackwell"), ("B200", "blackwell"), ("B100", "blackwell"), ("GH200", "hopper"), ("H200", "hopper"),
                   ("H100", "hopper"), ("H800", "hopper"), ("H20", "hopper"), ("L40", "ada"), ("L4", "ada"), ("RTX 6000 Ada", "ada"),
                   ("A100", "ampere"), ("A800", "ampere"), ("A40", "ampere"), ("A30", "ampere"), ("A10", "ampere"),
                   ("V100", "volta/turing"), ("T4", "volta/turing"))


def family_for(name: str) -> str:
    """The architecture family of a GPU from its name ("" when unknown)."""
    up = (name or "").upper()
    return next((fam for key, fam in _FAMILY_BY_NAME if key.upper() in up), "")


def detect() -> Optional[GpuInfo]:
    """The GPU of this process (device 0 of the visible ones), or None without CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        return GpuInfo(name=props.name, capability=(props.major, props.minor),
                       memory_gb=props.total_memory / 1024 ** 3, count=torch.cuda.device_count(),
                       cpu_arch=platform.machine())
    except Exception as e:  # a broken driver should not stop the caller; it reports what it can
        logger.debug("GPU detection failed: %s", e)
        return None


def nvlink_between_gpus() -> Optional[bool]:
    """Whether the visible GPUs of this node reach each other over NVLink (nvidia-smi topo -m shows NV#), None when it
    cannot be told (one GPU visible, or no nvidia-smi)."""
    import re
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [l.split() for l in out.splitlines() if re.match(r"\s*GPU\d+\s", l)]
    if len(rows) < 2:
        return None
    n = len(rows)
    links = [cell for r in rows for cell in r[1:1 + n] if cell != "X"]
    return all(c.startswith("NV") for c in links) if links else None


def peak_flops(configured_tflops: Optional[float] = None, default_tflops: float = 312.0) -> float:
    """FLOPs per second used for MFU: the recipe's value when set, else the detected GPU's peak, else the default."""
    if configured_tflops:
        return float(configured_tflops) * 1e12
    info = detect()
    peak = info.peak_tflops if info else None
    if info and not peak:
        logger.warning("MFU: no bf16 peak known for %s; using %.0f TFLOPS. Set monitoring.metrics.peak_tflops_per_gpu.",
                       info.name, default_tflops)
    return float(peak or default_tflops) * 1e12


def check_supported(info: Optional[GpuInfo] = None) -> list[str]:
    """Problems that stop or slow a run on this GPU, as messages for the job log (empty when there are none)."""
    info = info or detect()
    if info is None:
        return []
    problems = []
    if not info.bf16:
        problems.append(f"{info.name} ({info.sm}) has no bf16 and flash-attn does not support it: "
                        "use model.dtype: float16 and model.attn_impl: sdpa, or a GPU of the Ampere family or newer")
    return problems
