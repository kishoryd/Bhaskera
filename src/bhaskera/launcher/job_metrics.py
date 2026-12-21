"""Hardware charts of a running training job, for the Metrics tab of the job panel.

The job's first node runs Prometheus and Grafana (train.sbatch). The page already reaches that Grafana through the job's ssh
link, so the numbers are read through Grafana's data-source proxy: no extra tunnel, and no Grafana page to load (its app alone is
about 1 MB). Only the charts listed here can be asked for; the page never sends a query of its own.
"""
from __future__ import annotations

import json
import time
import urllib.parse
from typing import Callable, Optional

# key: (title, unit, PromQL, shown by default)
CHARTS: dict[str, tuple[str, str, str, bool]] = {
    "gpu_util": ("GPU utilisation", "%", "ray_node_gpus_utilization", True),
    "gpu_mem": ("GPU memory used", "GB", "ray_node_gram_used / 1024", True),
    "gpu_power": ("GPU power", "W", "ray_node_gpu_power_milliwatts / 1000", True),
    "net_rx": ("Network received", "MB/s", "ray_node_network_receive_speed / 1e6", True),
    "net_tx": ("Network sent", "MB/s", "ray_node_network_send_speed / 1e6", False),
    "cpu": ("CPU utilisation", "%", "ray_node_cpu_utilization", False),
    "host_mem": ("Host memory used", "GB", "ray_node_mem_used / 1e9", False),
    "gpu_temp": ("GPU temperature", "°C", "ray_node_gpu_temperature_celsius", False),
    "disk_read": ("Disk read", "MB/s", "ray_node_disk_io_read_speed / 1e6", False),
    "disk_write": ("Disk write", "MB/s", "ray_node_disk_io_write_speed / 1e6", False),
    "obj_store": ("Ray object store used", "GB", "sum(ray_object_store_memory) / 1e9", False),
}

_UID: dict[str, str] = {}      # job id -> Grafana's Prometheus data-source uid


def catalogue() -> list[dict]:
    return [{"key": k, "title": t, "unit": u, "default": d} for k, (t, u, _, d) in CHARTS.items()]


def _series_name(metric: dict) -> str:
    ip = metric.get("ip") or metric.get("NodeAddress") or metric.get("instance", "").split(":")[0]
    node = ip.rsplit(".", 2)[-2] + "." + ip.rsplit(".", 1)[-1] if ip.count(".") == 3 else ip
    gpu = metric.get("GpuIndex")
    if not node:
        return "All nodes"
    return f"{node} · GPU {gpu}" if gpu not in (None, "") else node


def query(job_id: str, key: str, minutes: float, get: Callable[[str], tuple[int, bytes]],
          now: Optional[float] = None) -> dict:
    """One chart of one job. `get(path)` does a GET on the job's Grafana and returns (status, body)."""
    if key not in CHARTS:
        return {"error": "unknown chart"}
    title, unit, promql, _ = CHARTS[key]
    minutes = min(max(float(minutes or 30), 5.0), 24 * 60.0)
    uid = _UID.get(job_id)
    if uid is None:
        status, body = get("/api/datasources")
        if status != 200:
            return {"error": "the job's charts are not up yet (Prometheus starts a minute or two after the job)"}
        try:
            uid = next(d["uid"] for d in json.loads(body) if d.get("type") == "prometheus")
        except (ValueError, StopIteration, KeyError, TypeError):
            return {"error": "the job has no Prometheus"}
        _UID[job_id] = uid
    end = now if now is not None else time.time()
    step = max(15, int(minutes * 60 / 120))
    qs = urllib.parse.urlencode({"query": promql, "start": int(end - minutes * 60), "end": int(end), "step": step})
    status, body = get(f"/api/datasources/proxy/uid/{uid}/api/v1/query_range?{qs}")
    if status != 200:
        _UID.pop(job_id, None)
        return {"error": f"Prometheus answered {status}"}
    try:
        result = json.loads(body)["data"]["result"]
    except (ValueError, KeyError, TypeError):
        return {"error": "Prometheus sent something unexpected"}
    series = []
    for r in result:
        pts = [[int(float(t)), round(float(v), 3)] for t, v in r.get("values", []) if v not in ("NaN", "+Inf", "-Inf")]
        series.append({"name": _series_name(r.get("metric", {})), "points": pts})
    series.sort(key=lambda s: s["name"])
    return {"key": key, "title": title, "unit": unit, "step": step, "series": series}
