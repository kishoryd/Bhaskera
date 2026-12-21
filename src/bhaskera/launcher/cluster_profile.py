"""Facts about the cluster ExaAI runs on, so that nothing else in the framework has to assume one.

A profile is a small YAML file. It is found, in this order, at ``$BHASKERA_CLUSTER_PROFILE``, at
``~/.bhaskera/cluster.yaml``, or not at all:

    name: My Cluster                # shown on the dashboard
    gpus_per_node: 8
    cpus_per_node: 64               # optional: CPUs given to each job's node
    mem_per_node: 400G              # optional: host memory asked for on each node
    gpu_mem_gb: 80                  # memory of one GPU, for the "will it fit" check before a job is submitted
    nvlink: false                   # GPUs of a node joined by NVLink/NVSwitch (true) or only PCIe (false): changes the advice
    network: infiniband             # between nodes: infiniband or ethernet
    peak_tflops: 312                # bf16 peak of one GPU (A100 312, H100 989): time estimates of `recommend`
    download_hosts: [login01, login02]   # machines with internet, for downloads when the machine running the page has none
    net_interface: ib0              # the network interface NCCL and Ray use ("" = none, not checked)
    runs_folder: /scratch/{home_tail}/bhaskera-runs   # optional: where a new user's run folder is made ({user}, {home_tail} = home without /home);
                                    # used only when its parent folder exists, and never for someone who already has ~/bhaskera-runs
    docs_url: https://example.org/bhaskera
    cuda_home: /opt/cuda-12.8       # optional: CUDA toolkit with nvcc, for SGLang's kernels (match the CUDA version of its PyTorch)
    credits_command: ""             # optional: prints your allocation, {account} replaced; default: Slurm's GrpTRESMins (see credits.py)
    partitions:                     # smallest jobs first: a job of up to max_nodes nodes goes to that partition
      - {max_nodes: 4,   name: debug, max_hours: 1}
      - {max_nodes: 64,  name: gpu,   max_hours: 48}

A cluster with more than one kind of GPU lists them under ``gpu_types``. Each entry may set any of the per-node
values above, its own partitions, and how Slurm picks those nodes; what it leaves out comes from the top level.
The type is chosen with ``$BHASKERA_GPU`` (``submit.sh --gpu <type>``, or the GPU menu on the page), else ``default_gpu``:

    default_gpu: h100
    gpu_types:
      h100:
        gpu_name: H100 80GB
        gpus_per_node: 4
        peak_tflops: 989
        constraint: h100            # Slurm --constraint (a node feature); or gres_type: h100 for --gres=gpu:h100:N
        partitions: [{max_nodes: 4, name: hopper, max_hours: 72}]
      gh200:
        gpu_name: GH200 96GB
        gpus_per_node: 1
        gpu_mem_gb: 96
        cpu_arch: aarch64           # nodes with another CPU need their own Python environment:
        venv: /opt/exaai/venv-aarch64   # activated on those nodes instead of the default one
        partitions: [{max_nodes: 2, name: grace, max_hours: 72}]

Without a profile the framework still runs: ``submit.sh`` then uses ``$BHASKERA_PARTITION`` (or the cluster's default
partition), and the checks that need the numbers above (partition limits, GPU counts) are skipped. ``slurm/clusters/``
holds the profile of PARAM Rudra and an example for other sites.

    python -m bhaskera.launcher.cluster_profile plan <nodes>    # what submit.sh asks: partition, hours, GPUs, CPUs, ...
    python -m bhaskera.launcher.cluster_profile gpus            # the GPU types of the profile, the chosen one marked
    python -m bhaskera.launcher.cluster_profile recipe-gpu <recipe.yaml>   # the GPU type a recipe was made for (resources.gpu)
"""
from __future__ import annotations

from bhaskera import paths

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PartitionRule:
    max_nodes: int
    name: str
    max_hours: Optional[float] = None


# Values a GPU type may set; anything it leaves out comes from the top level of the profile.
_GPU_TYPE_KEYS = ("gpu_name", "gpus_per_node", "gpu_mem_gb", "peak_tflops", "cpus_per_node", "mem_per_node",
                  "net_interface", "constraint", "gres_type", "cpu_arch", "venv", "cuda_home", "nvlink", "network")


@dataclass
class ClusterProfile:
    name: str = ""
    gpus_per_node: Optional[int] = None
    cpus_per_node: Optional[int] = None
    mem_per_node: str = ""
    gpu_mem_gb: Optional[float] = None
    gpu_name: str = ""                       # shown on the page, e.g. "A100 80GB" (when sinfo names no GPU type)
    peak_tflops: Optional[float] = None      # bf16 peak of one GPU, for time estimates (A100: 312)
    net_interface: str = ""
    download_hosts: list = field(default_factory=list)
    docs_url: str = ""
    cuda_home: str = ""                      # a CUDA toolkit with nvcc, for engines that compile kernels on first use (SGLang); matches PyTorch's CUDA
    credits_command: str = ""                # a site command that prints the allocation used and total (see credits.py)
    partitions: list[PartitionRule] = field(default_factory=list)
    source: str = ""
    constraint: str = ""                     # Slurm --constraint for the GPU nodes (a node feature), "" = none
    gres_type: str = ""                      # typed GRES (--gres=gpu:<type>:N), "" = untyped
    cpu_arch: str = ""                       # x86_64 or aarch64 when the GPU nodes differ from the login node
    venv: str = ""                           # Python environment for the GPU nodes when it is not the default one
    gpu_types: dict = field(default_factory=dict)   # name -> raw settings (see the module docstring)
    default_gpu: str = ""
    gpu: str = ""                            # the GPU type these values describe ("" = the profile has no types)
    nvlink: Optional[bool] = None            # GPUs of a node talk over NVLink/NVSwitch (True) or only PCIe (False); None = not said
    network: str = ""                        # between nodes: infiniband, ethernet ("" = not said)

    def with_gpu(self, name: str) -> "ClusterProfile":
        """The profile as seen by a job on GPU type ``name``: the type's values over the top-level ones.
        Raises ValueError for a name the profile does not list."""
        if name not in self.gpu_types:
            known = ", ".join(sorted(self.gpu_types)) or "none"
            raise ValueError(f"GPU type {name!r} is not in the cluster profile (known: {known})")
        raw = dict(self.gpu_types[name] or {})
        merged = dict(self.__dict__)
        for k in _GPU_TYPE_KEYS:
            if raw.get(k) not in (None, ""):
                merged[k] = raw[k]
        for k, conv in (("gpus_per_node", int), ("cpus_per_node", int), ("gpu_mem_gb", float), ("peak_tflops", float)):
            if merged.get(k) not in (None, ""):
                merged[k] = conv(merged[k])
        for k in ("gpu_name", "mem_per_node", "net_interface", "constraint", "gres_type", "cpu_arch", "venv", "cuda_home", "network"):
            merged[k] = str(merged.get(k) or "")
        merged["nvlink"] = _as_bool(merged.get("nvlink"))
        if raw.get("partitions"):
            merged["partitions"] = _rules(raw["partitions"])
        merged["gpu"] = name
        return ClusterProfile(**merged)

    def gres(self, gpus: int) -> str:
        """The --gres value for ``gpus`` GPUs per node."""
        return f"gpu:{self.gres_type}:{gpus}" if self.gres_type else f"gpu:{gpus}"

    def partition_for(self, nodes: int) -> Optional[PartitionRule]:
        """The partition for a job of ``nodes`` nodes; None when the profile has no partition table. Raises
        ValueError when the job is larger than every partition. $BHASKERA_JOB_PARTITION (set by the page for one job) names the
        partition instead of choosing it by size."""
        chosen = os.environ.get("BHASKERA_JOB_PARTITION", "").strip()
        if chosen:
            rule = next((r for r in self.partitions if r.name == chosen), None)
            if rule is None:
                return PartitionRule(nodes, chosen, None)
            if nodes > rule.max_nodes:
                raise ValueError(f"{chosen} takes at most {rule.max_nodes} nodes per job")
            return rule
        if not self.partitions:
            return None
        for rule in sorted(self.partitions, key=lambda r: r.max_nodes):
            if nodes <= rule.max_nodes:
                return rule
        raise ValueError(f"at most {max(r.max_nodes for r in self.partitions)} nodes per job on this cluster")


def _as_bool(v) -> Optional[bool]:
    if v in (None, ""):
        return None
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _rules(raw_rules) -> list[PartitionRule]:
    return [PartitionRule(int(p["max_nodes"]), str(p["name"]), float(p["max_hours"]) if p.get("max_hours") is not None else None)
            for p in (raw_rules or [])]


def _from_dict(raw: dict, source: str) -> ClusterProfile:
    def as_int(v):
        return int(v) if v not in (None, "") else None
    rules = _rules(raw.get("partitions"))
    types = raw.get("gpu_types") or {}
    if not isinstance(types, dict):
        raise ValueError("gpu_types must map a name to its settings")
    return ClusterProfile(name=str(raw.get("name") or ""), gpus_per_node=as_int(raw.get("gpus_per_node")),
                          cpus_per_node=as_int(raw.get("cpus_per_node")), mem_per_node=str(raw.get("mem_per_node") or ""), gpu_mem_gb=(float(raw["gpu_mem_gb"]) if raw.get("gpu_mem_gb") not in (None, "") else None), gpu_name=str(raw.get("gpu_name") or ""),
                          peak_tflops=(float(raw["peak_tflops"]) if raw.get("peak_tflops") not in (None, "") else None),
                          net_interface=str(raw.get("net_interface") or ""), download_hosts=[str(h) for h in (raw.get("download_hosts") or [])], docs_url=str(raw.get("docs_url") or ""),
                          cuda_home=str(raw.get("cuda_home") or ""), credits_command=str(raw.get("credits_command") or ""), partitions=rules, source=source,
                          constraint=str(raw.get("constraint") or ""), gres_type=str(raw.get("gres_type") or ""),
                          cpu_arch=str(raw.get("cpu_arch") or ""), venv=str(raw.get("venv") or ""),
                          nvlink=_as_bool(raw.get("nvlink")), network=str(raw.get("network") or ""),
                          gpu_types={str(k): (v or {}) for k, v in types.items()}, default_gpu=str(raw.get("default_gpu") or ""))


def load(path: Optional[str | Path] = None) -> ClusterProfile:
    """The profile at ``path``, or the one found as described above, or an empty profile."""
    import yaml
    candidates = [path] if path else [os.environ.get("BHASKERA_CLUSTER_PROFILE"), paths.state_dir() / "cluster.yaml"]
    for c in candidates:
        if c and Path(c).is_file():
            try:
                raw = yaml.safe_load(Path(c).read_text()) or {}
                return _from_dict(raw, str(c))
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as e:
                print(f"warning: cluster profile {c} is not usable: {e}", file=sys.stderr)
    return ClusterProfile()


_cached: Optional[ClusterProfile] = None


def chosen_gpu(p: ClusterProfile) -> str:
    """The GPU type a job asks for: $BHASKERA_GPU, else the profile's default_gpu, else its first type ("" without types)."""
    if not p.gpu_types:
        return ""
    return os.environ.get("BHASKERA_GPU", "").strip() or p.default_gpu or next(iter(p.gpu_types))


def current() -> ClusterProfile:
    """The profile in use (read once per process), with the chosen GPU type's values applied."""
    global _cached
    if _cached is None:
        p = load()
        gpu = chosen_gpu(p)
        _cached = p.with_gpu(gpu) if gpu else p
    return _cached


def reset() -> None:
    """Forget the cached profile (tests)."""
    global _cached
    _cached = None


def plan(nodes: int) -> str:
    """One line for submit.sh: 'partition max_hours gpus_per_node cpus_per_node net_interface mem gres constraint venv',
    '-' for unknown (gres is the full --gres value)."""
    try:
        p = current()
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
    try:
        rule = p.partition_for(nodes)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
    part = (rule.name if rule else os.environ.get("BHASKERA_PARTITION", "")) or "-"
    hours = (f"{rule.max_hours:g}" if rule and rule.max_hours is not None else os.environ.get("BHASKERA_MAX_HOURS", "")) or "-"
    gpus = str(p.gpus_per_node or os.environ.get("BHASKERA_GPUS_PER_NODE", "") or "-")
    cpus = str(p.cpus_per_node or os.environ.get("BHASKERA_CPUS_PER_NODE", "") or "-")
    net = p.net_interface or os.environ.get("BHASKERA_NET_INTERFACE", "") or "-"
    mem = p.mem_per_node or os.environ.get("BHASKERA_MEM_PER_NODE", "") or "-"
    gres = p.gres(int(gpus)) if gpus != "-" else "-"
    return f"{part} {hours} {gpus} {cpus} {net} {mem} {gres} {p.constraint or '-'} {p.venv or '-'}"


def recipe_gpu(recipe: str | Path) -> str:
    """The GPU type a recipe was made for (resources.gpu), "" when it names none or cannot be read."""
    import yaml
    try:
        raw = yaml.safe_load(Path(recipe).read_text()) or {}
        return str(((raw.get("resources") or {}).get("gpu")) or "").strip()
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        return ""


def gpus_table() -> str:
    """The GPU types of the profile, one per line, the chosen one marked with '*'."""
    p = load()
    if not p.gpu_types:
        return f"* {p.gpu_name or 'GPU'} (the profile names one GPU type)"
    chosen = chosen_gpu(p)
    lines = []
    for name in p.gpu_types:
        t = p.with_gpu(name)
        parts = ", ".join(r.name for r in t.partitions) or "-"
        lines.append(f"{'*' if name == chosen else ' '} {name:8s} {t.gpu_name or '-':14s} {t.gpus_per_node or '?'} per node  "
                     f"{t.gpu_mem_gb or '?'} GB  {t.peak_tflops or '?'} TFLOPS  "
                     f"{'NVLink' if t.nvlink else 'PCIe' if t.nvlink is False else 'links ?'}  {t.cpu_arch or 'x86_64'}  partitions: {parts}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "plan" and args[1].isdigit():
        print(plan(int(args[1])))
        return 0
    if len(args) == 2 and args[0] == "recipe-gpu":
        print(recipe_gpu(args[1]))
        return 0
    if args == ["gpus"]:
        try:
            print(gpus_table())
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        return 0
    if args == ["show"]:
        p = current()
        print(f"profile: {p.source or 'none (generic)'}\nname: {p.name or '-'}  gpus/node: {p.gpus_per_node or '-'}  "
              f"interface: {p.net_interface or '-'}\npartitions: " + (", ".join(f"<= {r.max_nodes} nodes: {r.name} ({r.max_hours or '?'} h)" for r in p.partitions) or "none"))
        return 0
    print("usage: python -m bhaskera.launcher.cluster_profile plan <nodes> | show | gpus", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
