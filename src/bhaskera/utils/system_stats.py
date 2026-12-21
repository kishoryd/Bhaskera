"""
bhaskera.utils.system_stats
===========================
Production-grade telemetry for LLM fine-tuning.

This is the superset that supersedes ``gpu_stats.py``.  ``gpu_stats.py``
is preserved for backward compatibility; new code should call
``system_stats()``.

Coverage:
    GPU (per-device, via pynvml):
        utilisation, memory used / free / total, temperature, power,
        fan, clock (SM / mem), PCIe Tx/Rx KB/s, NVLink Tx/Rx KB/s,
        ECC volatile/aggregate single- and double-bit error counts,
        throttle reasons, performance state.

    CPU / host (via psutil):
        per-process CPU%, system CPU% (mean and per-core),
        load average, memory used / available, swap used,
        disk I/O bytes/s, network I/O bytes/s, open file descriptors.

Design rules:
    * **Cheap.**  Initialised once.  Each call is O(num_gpus + 4).
      No fork/exec.  Safe to call every step at scale.
    * **Graceful degradation.**  If pynvml or psutil are missing,
      the corresponding sub-tree is silently dropped.  Returns {}
      rather than crashing the trainer.
    * **Stable keys.**  Metric names are flat, slash-separated, and
      compatible with what ``RayMetricsLogger`` will translate to
      Prometheus.  Per-GPU keys carry ``gpu/<idx>/...`` so tag
      extraction is unambiguous.
    * **Rate-derived counters are buffered.**  Disk and network I/O
      are exposed as B/s, computed from a delta against the previous
      call — the first call returns 0 to avoid a spurious initial
      spike.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


# Lazy backends

_NVML_READY: Optional[bool] = None
_NVML = None

_PSUTIL_READY: Optional[bool] = None
_PSUTIL = None
_PROC = None  # psutil.Process(self) cached

# Throttle-reason bitmasks → human labels (NVML constants are stable)
_THROTTLE_BITS: list[tuple[int, str]] = [
    (0x0000000000000001, "gpu_idle"),
    (0x0000000000000002, "applications_clocks_setting"),
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000010, "sync_boost"),
    (0x0000000000000020, "sw_thermal_slowdown"),
    (0x0000000000000040, "hw_thermal_slowdown"),
    (0x0000000000000080, "hw_power_brake_slowdown"),
    (0x0000000000000100, "display_clock_setting"),
]

# Cumulative-counter rate state (process-local, monotonic-ish)
# key -> (prev_value, prev_t)
_PREV: dict[str, tuple[float, float]] = {}


def _init_nvml() -> bool:
    global _NVML_READY, _NVML
    if _NVML_READY is not None:
        return _NVML_READY
    try:
        import pynvml
        pynvml.nvmlInit()
        _NVML = pynvml
        _NVML_READY = True
    except Exception as e:
        logger.debug(f"pynvml unavailable ({e}); GPU telemetry disabled")
        _NVML_READY = False
    return _NVML_READY


def _init_psutil() -> bool:
    global _PSUTIL_READY, _PSUTIL, _PROC
    if _PSUTIL_READY is not None:
        return _PSUTIL_READY
    try:
        import psutil
        _PSUTIL = psutil
        _PROC = psutil.Process(os.getpid())
        # Prime cpu_percent so the next call returns a real value
        _PROC.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        _PSUTIL_READY = True
    except Exception as e:
        logger.debug(f"psutil unavailable ({e}); CPU/host telemetry disabled")
        _PSUTIL_READY = False
    return _PSUTIL_READY


def _rate(key: str, value: float, now: float) -> float:
    """Convert a monotonic counter to a per-second rate.  First call → 0."""
    prev = _PREV.get(key)
    _PREV[key] = (value, now)
    if prev is None:
        return 0.0
    pv, pt = prev
    dt = now - pt
    if dt <= 0:
        return 0.0
    delta = value - pv
    if delta < 0:
        # Counter wrap or reset — best to drop this sample.
        return 0.0
    return delta / dt


# GPU sub-collector

MIB = 1024 * 1024
MAX_NVLINKS = 18  # a generous upper bound; the loop stops at the first link that errors


# Each reader below asks the driver one question about one GPU and writes the answers into `out`.
# `prefix` is "gpu/<index>/". A reader may raise: the caller drops that question and goes on.

def _read_utilization(nvml, handle, prefix: str, out: dict) -> None:
    rates = nvml.nvmlDeviceGetUtilizationRates(handle)
    out[prefix + "util_pct"] = float(rates.gpu)
    out[prefix + "mem_util_pct"] = float(rates.memory)


def _read_memory(nvml, handle, prefix: str, out: dict) -> None:
    info = nvml.nvmlDeviceGetMemoryInfo(handle)
    out[prefix + "mem_used_mib"] = float(info.used) / MIB
    out[prefix + "mem_free_mib"] = float(info.free) / MIB
    out[prefix + "mem_total_mib"] = float(info.total) / MIB
    if info.total > 0:
        out[prefix + "mem_used_pct"] = 100.0 * float(info.used) / float(info.total)


def _read_temperature(nvml, handle, prefix: str, out: dict) -> None:
    out[prefix + "temp_c"] = float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))


def _read_power(nvml, handle, prefix: str, out: dict) -> None:
    out[prefix + "power_w"] = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0


def _read_power_limit(nvml, handle, prefix: str, out: dict) -> None:
    out[prefix + "power_limit_w"] = float(nvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0)


def _read_fan(nvml, handle, prefix: str, out: dict) -> None:
    out[prefix + "fan_pct"] = float(nvml.nvmlDeviceGetFanSpeed(handle))


def _read_clocks(nvml, handle, prefix: str, out: dict) -> None:
    out[prefix + "clock_sm_mhz"] = float(nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM))
    out[prefix + "clock_mem_mhz"] = float(nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_MEM))


def _read_performance_state(nvml, handle, prefix: str, out: dict) -> None:
    """P0 is the highest performance state, P15 the lowest."""
    out[prefix + "perf_state"] = float(nvml.nvmlDeviceGetPerformanceState(handle))


def _read_pcie(nvml, handle, prefix: str, out: dict) -> None:
    """PCIe throughput in KB/s. These are already rates, not counters."""
    sent = nvml.nvmlDeviceGetPcieThroughput(handle, nvml.NVML_PCIE_UTIL_TX_BYTES)
    received = nvml.nvmlDeviceGetPcieThroughput(handle, nvml.NVML_PCIE_UTIL_RX_BYTES)
    out[prefix + "pcie_tx_kbs"] = float(sent)
    out[prefix + "pcie_rx_kbs"] = float(received)


def _nvlink_byte_totals(nvml, handle) -> tuple:
    """(bytes sent, bytes received, any link enabled) added up over all NVLink links of one GPU."""
    sent_total = 0
    received_total = 0
    any_link = False
    for link in range(0, MAX_NVLINKS):
        try:
            state = nvml.nvmlDeviceGetNvLinkState(handle, link)
        except Exception:
            break
        if state != nvml.NVML_FEATURE_ENABLED:
            continue
        any_link = True
        try:
            counter = nvml.nvmlDeviceGetNvLinkUtilizationCounter(handle, link, 0)
            sent_total += int(counter["tx"])
            received_total += int(counter["rx"])
        except Exception:
            pass  # some driver/pynvml combinations don't expose this counter
    return sent_total, received_total, any_link


def _read_nvlink(nvml, handle, prefix: str, out: dict, gpu_index: int, now: float) -> None:
    """NVLink traffic summed over links. The driver gives byte counters; we report MiB per second."""
    sent_total, received_total, any_link = _nvlink_byte_totals(nvml, handle)
    if any_link:
        out[prefix + "nvlink_tx_mibs"] = _rate(f"nvlink_tx_{gpu_index}", float(sent_total), now) / MIB
        out[prefix + "nvlink_rx_mibs"] = _rate(f"nvlink_rx_{gpu_index}", float(received_total), now) / MIB


def _read_ecc_errors(nvml, handle, prefix: str, out: dict) -> None:
    """Volatile counts are errors since the last reset (an aggregate count would be the device's lifetime)."""
    single_bit = nvml.nvmlDeviceGetTotalEccErrors(handle, nvml.NVML_MEMORY_ERROR_TYPE_CORRECTED, nvml.NVML_VOLATILE_ECC)
    double_bit = nvml.nvmlDeviceGetTotalEccErrors(handle, nvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, nvml.NVML_VOLATILE_ECC)
    out[prefix + "ecc_sbe_volatile"] = float(single_bit)
    out[prefix + "ecc_dbe_volatile"] = float(double_bit)


def _read_throttle_reasons(nvml, handle, prefix: str, out: dict) -> None:
    """One 0/1 value per known reason the GPU is slowing itself down."""
    mask = nvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
    for bit, label in _THROTTLE_BITS:
        out[prefix + f"throttle_{label}"] = 1.0 if (mask & bit) else 0.0


_SIMPLE_GPU_READERS = (_read_utilization, _read_memory, _read_temperature, _read_power, _read_power_limit,
                       _read_fan, _read_clocks, _read_performance_state, _read_pcie)


def _one_gpu_metrics(nvml, handle, gpu_index: int, now: float, out: dict) -> None:
    prefix = f"gpu/{gpu_index}/"
    for read in _SIMPLE_GPU_READERS:
        try:
            read(nvml, handle, prefix, out)
        except Exception:
            pass
    try:
        _read_nvlink(nvml, handle, prefix, out, gpu_index, now)
    except Exception:
        pass
    for read in (_read_ecc_errors, _read_throttle_reasons):
        try:
            read(nvml, handle, prefix, out)
        except Exception:
            pass


def _gpu_metrics(now: float) -> dict[str, float]:
    """Readings for every GPU on this node. A question the driver cannot answer is left out, never an error."""
    if not _init_nvml():
        return {}
    out: dict[str, float] = {}
    nvml = _NVML
    try:
        count = nvml.nvmlDeviceGetCount()
    except Exception as e:
        logger.debug(f"nvmlDeviceGetCount failed: {e}")
        return out
    out["gpu/count"] = float(count)
    for gpu_index in range(count):
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        except Exception:
            continue
        _one_gpu_metrics(nvml, handle, gpu_index, now, out)
    return out


# CPU / host sub-collector

# Each reader below takes one measurement and writes it into `out`. It may raise: the caller drops that measurement.

def _read_process_cpu(psutil, out: dict, now: float) -> None:
    out["proc/cpu_pct"] = float(_PROC.cpu_percent(interval=None))


def _read_process_memory(psutil, out: dict, now: float) -> None:
    info = _PROC.memory_info()
    out["proc/rss_mib"] = float(info.rss) / MIB
    out["proc/vms_mib"] = float(info.vms) / MIB


def _read_process_threads(psutil, out: dict, now: float) -> None:
    out["proc/num_threads"] = float(_PROC.num_threads())


def _read_process_file_handles(psutil, out: dict, now: float) -> None:
    out["proc/num_fds"] = float(_PROC.num_fds())


def _read_system_cpu(psutil, out: dict, now: float) -> None:
    out["sys/cpu_pct"] = float(psutil.cpu_percent(interval=None))


def _read_load_average(psutil, out: dict, now: float) -> None:
    one_minute, five_minutes, fifteen_minutes = os.getloadavg()
    out["sys/loadavg_1m"] = float(one_minute)
    out["sys/loadavg_5m"] = float(five_minutes)
    out["sys/loadavg_15m"] = float(fifteen_minutes)


def _read_system_memory(psutil, out: dict, now: float) -> None:
    memory = psutil.virtual_memory()
    out["sys/mem_used_mib"] = float(memory.used) / MIB
    out["sys/mem_available_mib"] = float(memory.available) / MIB
    out["sys/mem_total_mib"] = float(memory.total) / MIB
    out["sys/mem_used_pct"] = float(memory.percent)


def _read_swap(psutil, out: dict, now: float) -> None:
    swap = psutil.swap_memory()
    out["sys/swap_used_mib"] = float(swap.used) / MIB
    out["sys/swap_used_pct"] = float(swap.percent)


def _read_disk_rates(psutil, out: dict, now: float) -> None:
    """Disk speed, worked out from the cumulative byte counters."""
    counters = psutil.disk_io_counters()
    if counters:
        out["sys/disk_read_mibs"] = _rate("disk_read", float(counters.read_bytes), now) / MIB
        out["sys/disk_write_mibs"] = _rate("disk_write", float(counters.write_bytes), now) / MIB


def _read_network_rates(psutil, out: dict, now: float) -> None:
    counters = psutil.net_io_counters()
    if counters:
        out["sys/net_recv_mibs"] = _rate("net_recv", float(counters.bytes_recv), now) / MIB
        out["sys/net_sent_mibs"] = _rate("net_sent", float(counters.bytes_sent), now) / MIB


_CPU_READERS = (_read_process_cpu, _read_process_memory, _read_process_threads, _read_process_file_handles,
                _read_system_cpu, _read_load_average, _read_system_memory, _read_swap, _read_disk_rates, _read_network_rates)


def _cpu_metrics(now: float) -> dict[str, float]:
    """Readings for this process and the whole host. A reading that cannot be taken is left out, never an error."""
    if not _init_psutil():
        return {}
    out: dict[str, float] = {}
    for read in _CPU_READERS:
        try:
            read(_PSUTIL, out, now)
        except Exception:
            pass
    return out


# Public API

def system_stats(
    *,
    gpu: bool = True,
    cpu: bool = True,
) -> dict[str, float]:
    """
    Collect a flat dict of host + GPU metrics.

    Keys use ``/`` separators (e.g. ``gpu/0/util_pct``).  Pass the
    result straight to an ExaAI logger; the Ray/Prometheus backend
    handles the name mangling internally.
    """
    now = time.time()
    out: dict[str, float] = {}
    if gpu:
        try:
            out.update(_gpu_metrics(now))
        except Exception as e:
            logger.debug(f"gpu_metrics failed: {e}")
    if cpu:
        try:
            out.update(_cpu_metrics(now))
        except Exception as e:
            logger.debug(f"cpu_metrics failed: {e}")
    return out


def cuda_memory_stats(device: Any = None) -> dict[str, float]:
    """
    Per-process CUDA memory — *PyTorch's* view, complementary to the
    NVML one above.  PyTorch knows about cached allocator state that
    NVML can't see.

    Keys:
        cuda/allocated_mib       - currently allocated (live tensors)
        cuda/reserved_mib        - reserved by the caching allocator
        cuda/max_allocated_mib   - peak since reset
        cuda/max_reserved_mib    - peak reserved since reset
    """
    out: dict[str, float] = {}
    try:
        import torch
        if not torch.cuda.is_available():
            return out
        if device is None:
            device = torch.cuda.current_device()
        out["cuda/allocated_mib"] = (
            torch.cuda.memory_allocated(device) / (1024 * 1024)
        )
        out["cuda/reserved_mib"] = (
            torch.cuda.memory_reserved(device) / (1024 * 1024)
        )
        out["cuda/max_allocated_mib"] = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        )
        out["cuda/max_reserved_mib"] = (
            torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        )
    except Exception as e:
        logger.debug(f"cuda_memory_stats failed: {e}")
    return out
