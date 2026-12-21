"""Check every node of a job before training starts, so a faulty node is named in seconds instead of
failing the job minutes later.

``train.sbatch`` runs one check per node (``python -m bhaskera.launcher.nodecheck``) and pipes the lines to
``python -m bhaskera.launcher.nodecheck summarize``, which prints a table, remembers faulty nodes
(see ``bad_nodes``) and exits with 1 when any node is faulty.

A node is checked for: all expected GPUs visible and working, no other process holding GPU memory, no
uncorrected GPU memory errors, enough free host memory and ``/tmp`` space, and an address on the cluster's network
interface (``BHASKERA_NET_INTERFACE``, from the cluster profile; not checked when it is not set).

When the recipe uses GPU kernels that Triton compiles on the node (the Liger kernels), each node also compiles a two-line C
file. A failure there is not a fault of one node but of the node image or the install (no C headers), so it is reported
for the job and no node is remembered as faulty.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from typing import Optional

from . import bad_nodes

PREFIX = "NODECHECK "
_GIB = 1024 ** 3


def _meminfo_gib(key: str) -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 0.0


def _ib_address(interface: str) -> str:
    try:
        out = subprocess.run(["ip", "-4", "addr", "show", interface], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)", out)
    return m.group(1) if m else ""


def _gpu_problems(expected: int) -> list[str]:
    """What is wrong with this node's GPUs (empty list when all is well)."""
    if expected <= 0:
        return []
    problems: list[str] = []
    try:
        import torch
        seen = torch.cuda.device_count()
    except Exception as e:                              # no driver, broken CUDA install, ...
        return [f"CUDA cannot start: {str(e)[:120]}"]
    if seen < expected:
        problems.append(f"only {seen} of {expected} GPUs visible")
    for i in range(seen):
        try:
            import torch
            with torch.cuda.device(i):
                block = torch.empty(256 * 1024 ** 2, dtype=torch.uint8, device=f"cuda:{i}")
                block.fill_(1)
                torch.cuda.synchronize()
                del block
                free, total = torch.cuda.mem_get_info()
            if free < 0.9 * total:
                problems.append(f"GPU {i} has {(total - free) / _GIB:.0f} GiB in use by another process")
        except Exception as e:
            problems.append(f"GPU {i} fails: {str(e).splitlines()[0][:100]}")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=ecc.errors.uncorrected.volatile.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        for i, v in enumerate(out.split()):
            if v.isdigit() and int(v) > 0:
                problems.append(f"GPU {i} reports {v} uncorrected memory errors")
    except (OSError, subprocess.SubprocessError):
        pass
    return problems


def _shm_held_by_others(root: str = "/dev/shm") -> tuple[float, list[str]]:
    """GiB of files in /dev/shm that belong to other users (left behind by their jobs), and those users' names."""
    me, total, owners = os.getuid(), 0, set()
    try:
        with os.scandir(root) as it:
            for e in it:
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                if st.st_uid != me and e.is_file(follow_symlinks=False):
                    total += st.st_blocks * 512
                    owners.add(st.st_uid)
    except OSError:
        return 0.0, []
    names = []
    for uid in sorted(owners):
        try:
            import pwd
            names.append(pwd.getpwuid(uid).pw_name)
        except (KeyError, ImportError):
            names.append(str(uid))
    return total / _GIB, names


def needs_c_compiler(config_path: str) -> bool:
    """Whether the recipe uses GPU kernels that Triton compiles on the node (the Liger kernels)."""
    try:
        from bhaskera.config import load_config
        return bool(load_config(config_path).model.use_liger_kernel)
    except Exception:
        return False


def c_compiler_problem(cc: Optional[str] = None) -> str:
    """Compile the smallest C file Triton's own build needs (it includes stdlib.h); "" when that works."""
    import tempfile
    cc = cc or os.environ.get("CC") or "gcc"
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "t.c")
        with open(src, "w") as f:
            f.write("#include <stdlib.h>\nint main(void) { return EXIT_SUCCESS; }\n")
        try:
            r = subprocess.run([cc, src, "-o", os.path.join(d, "t")], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            return f"{cc} cannot run: {e}"
        if r.returncode:
            err = next((l for l in r.stderr.splitlines() if "error" in l), r.stderr.strip()[:200])
            return err.split("error:", 1)[-1].strip() if "error:" in err else err
    return ""


def software_problem(arch_list: Optional[list] = None, capability: Optional[tuple] = None, gpu_name: str = "",
                     expected_name: Optional[str] = None) -> str:
    """Why this node's software cannot run the job ("" when it can): torch has no kernels for the GPU,
    or the GPU is not the type the job was submitted for. Not a fault of the node: the job or the install needs a change."""
    if capability is None or arch_list is None:
        try:
            import torch
            if capability is None:
                if not torch.cuda.is_available():
                    return ""                                 # _gpu_problems already says CUDA cannot start
                capability = torch.cuda.get_device_capability(0)
                gpu_name = torch.cuda.get_device_name(0)
            if arch_list is None:
                arch_list = torch.cuda.get_arch_list()
        except Exception:
            return ""
    sm = capability[0] * 10 + capability[1]
    sms = [int(a.split("_")[1]) for a in arch_list if a.split("_")[-1].isdigit()]
    native = f"sm_{sm}" in arch_list
    ptx = any(a.startswith("compute_") and int(a.split("_")[1]) <= sm for a in arch_list if a.split("_")[-1].isdigit())
    same_major = any(x // 10 == sm // 10 and x <= sm for x in sms if f"sm_{x}" in arch_list)
    if sms and not (native or ptx or same_major):
        return (f"this ExaAI's torch is built for {', '.join(a for a in arch_list if a.startswith('sm_'))} and has no kernels for "
                f"{gpu_name} (sm_{sm}): install a torch build for this GPU (set venv: for this GPU type in the cluster profile)")
    if expected_name is None:
        expected_name = ""
        if os.environ.get("BHASKERA_GPU"):                    # the GPU type the job was submitted for (submit.sh --gpu or the recipe)
            try:
                from bhaskera.launcher import cluster_profile
                expected_name = cluster_profile.current().gpu_name
            except Exception:
                expected_name = ""
    if expected_name and gpu_name:
        from bhaskera.utils.gpu_info import family_for
        want, have = family_for(expected_name), family_for(gpu_name)
        if want and have and want != have:
            return f"the job was submitted for {expected_name} but this node has {gpu_name}: check the GPU type's constraint or gres in the cluster profile"
    return ""


def check_node(gpus: int = 2, min_host_gib: float = 100.0, min_tmp_gib: float = 20.0, interface: Optional[str] = None,
               needs_c: bool = False) -> dict:
    """Run all checks on this node; the result is one small dict."""
    problems = _gpu_problems(gpus)
    avail = _meminfo_gib("MemAvailable")
    if min_host_gib and avail < min_host_gib:
        held, owners = _shm_held_by_others()
        why = (f" ({held:.0f} GiB of it is held in /dev/shm by files that jobs of {', '.join(owners[:4])}{' and others' if len(owners) > 4 else ''}"
               " left behind; the cluster staff can remove them)") if held >= 1 else ""
        problems.append(f"only {avail:.0f} GiB of host memory free{why}")
    tmp_free = shutil.disk_usage("/tmp").free / _GIB
    if tmp_free < min_tmp_gib:
        problems.append(f"only {tmp_free:.0f} GiB free in /tmp")
    if interface is None:
        interface = os.environ.get("BHASKERA_NET_INTERFACE", "")
    ib = _ib_address(interface) if interface else ""
    if interface and not ib:
        problems.append(f"network interface {interface} has no address")
    out = {"host": socket.gethostname(), "ok": not problems, "problems": problems, "ib_ip": ib}
    if gpus > 0:
        out["sw_problem"] = software_problem()
        try:
            import torch
            out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        except Exception:
            out["gpu"] = ""
    if needs_c:
        out["c_problem"] = c_compiler_problem()
    return out


def parse_lines(text: str) -> list[dict]:
    """The per-node results found in the output of the per-node checks."""
    results = []
    for line in text.splitlines():
        if PREFIX in line:
            try:
                results.append(json.loads(line.split(PREFIX, 1)[1]))
            except ValueError:
                continue
    return results


def summarize(results: list[dict], expected_nodes: int = 0, remember: bool = True) -> tuple[str, list[str]]:
    """A table for the job log, and the names of the faulty nodes (also remembered for later jobs)."""
    lines = ["=== node check ==="]
    bad: list[str] = []
    for r in sorted(results, key=lambda r: r["host"]):
        lines.append(f"  {r['host']:<12} {'ok' if r['ok'] else 'PROBLEM: ' + '; '.join(r['problems'])}")
        if not r["ok"]:
            bad.append(r["host"])
            if remember:
                bad_nodes.add(r["host"], "; ".join(r["problems"]))
    silent = expected_nodes - len(results) if expected_nodes else 0
    if silent > 0:
        lines.append(f"  {silent} node(s) gave no answer")
        bad_nodes_flag = True
    else:
        bad_nodes_flag = False
    if bad:
        lines.append(f"=== {len(bad)} faulty node(s): {', '.join(bad)}")
        lines.append("    They are remembered: jobs you submit with submit.sh now keep away from them.")
        lines.append(f"    Resubmit the same job; to also exclude by hand: BHASKERA_EXCLUDE={','.join(bad)}")
    elif not bad_nodes_flag:
        lines.append(f"=== all {len(results)} nodes are healthy")
    c_bad = sorted({r["c_problem"] for r in results if r.get("c_problem")})
    if c_bad:
        lines.append(f"=== the nodes cannot compile the GPU kernels this recipe uses (Liger): {c_bad[0]}")
        lines.append("    This is not a fault of the nodes: their image has no C headers, and the install has no copy of them for this")
        lines.append("    node's C library. Ask whoever installed ExaAI to run slurm/install-c-headers.sh, or set model.use_liger_kernel: false.")
    sw = sorted({r["sw_problem"] for r in results if r.get("sw_problem")})
    if sw:
        lines.append(f"=== the job cannot run on these nodes as installed: {sw[0]}")
    kinds = sorted({r["gpu"] for r in results if r.get("gpu")})
    if len(kinds) > 1:
        lines.append(f"=== the nodes have different GPUs ({', '.join(kinds)}): one job must run on one GPU type; "
                     "give each type a constraint or gres type in the cluster profile")
    return "\n".join(lines), bad


def compile_problems(results: list[dict]) -> bool:
    """True when the job itself needs a change (resubmitting alone would not help): no C compiler for Liger,
    no torch kernels for the GPU, the wrong GPU type, or mixed GPU types."""
    return (any(r.get("c_problem") or r.get("sw_problem") for r in results)
            or len({r["gpu"] for r in results if r.get("gpu")}) > 1)


def main() -> None:
    p = argparse.ArgumentParser(prog="bhaskera-nodecheck")
    p.add_argument("action", nargs="?", default="check", choices=["check", "summarize"])
    p.add_argument("--gpus", type=int, default=2, help="GPUs each node should have (default 2)")
    p.add_argument("--nodes", type=int, default=0, help="summarize: number of nodes that should have answered")
    p.add_argument("--save-map", help="summarize: write {infiniband address: host} to this file")
    p.add_argument("--config", help="check: the recipe; when it uses Liger kernels, also check that the node can compile them")
    args = p.parse_args()
    if args.action == "check":
        print(PREFIX + json.dumps(check_node(gpus=args.gpus, needs_c=bool(args.config) and needs_c_compiler(args.config))), flush=True)
        return
    results = parse_lines(sys.stdin.read())
    text, bad = summarize(results, args.nodes)
    print(text, flush=True)
    if args.save_map:
        try:
            json.dump({r["ib_ip"]: r["host"] for r in results if r.get("ib_ip")}, open(args.save_map, "w"))
        except OSError:
            pass
    if bad or (args.nodes and len(results) < args.nodes):
        sys.exit(1)
    sys.exit(4 if compile_problems(results) else 0)       # 4: the job needs a change, resubmitting alone would not help


if __name__ == "__main__":
    main()
