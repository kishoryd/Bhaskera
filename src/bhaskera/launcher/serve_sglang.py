"""Serve a model through SGLang: continuous batching with a prefix cache, many people at once, and multi-node serving by itself.

    ./submit.sh serve --run <run id> --engine sglang [--nodes 2]
    python -m bhaskera.launcher.serve --model <folder> --engine sglang --port 8000            # directly, on a GPU node

``serve.py`` starts this when ``--engine sglang`` is given. SGLang runs as its own OpenAI-style server on a private port; the ExaAI chat server stays in
front (as with vLLM, see serve_vllm.py), so the chat window, tuned / base / both and the access checks are unchanged. Text only.

* With an adapter, SGLang loads it as ``tuned`` next to the base model ``base`` (a request for the tuned answer names ``base:tuned``).
* Several nodes (``--nodes N``): the job starts one SGLang process per node (``--nnodes N --node-rank R --dist-init-addr <first node>:<port>``) and the model
  is split over all their GPUs; the chat server runs on the first node.

SGLang is not part of the ExaAI environment (it brings its own PyTorch): ``slurm/install-sglang.sh`` installs it in its own folder, found at
``$BHASKERA_SGLANG_PYTHON``, ``$BHASKERA_SGLANG_HOME/bin/python`` or ``$BHASKERA_HOME/sglang/bin/python``. ``BHASKERA_SGLANG_ARGS`` adds arguments to its command.
The serving path was written from SGLang's documentation and tested with a stand-in server; it has not yet been run against a real SGLang here.
"""
from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
from pathlib import Path
from typing import Callable, Optional

from . import serve_vllm
from .serve_vllm import BASE_NAME, TUNED_NAME, VllmError, VllmHost, adapter_rank, compiler_env, free_port, wait_ready


def sglang_python(env: Optional[dict] = None) -> Optional[str]:
    env = os.environ if env is None else env
    candidates = [env.get("BHASKERA_SGLANG_PYTHON"),
                  f"{env['BHASKERA_SGLANG_HOME']}/bin/python" if env.get("BHASKERA_SGLANG_HOME") else None,
                  f"{env['BHASKERA_HOME']}/sglang/bin/python" if env.get("BHASKERA_HOME") else None]
    for c in candidates:
        if c and os.access(c, os.X_OK):
            return c
    return None


def available(env: Optional[dict] = None) -> bool:
    return sglang_python(env) is not None


def install_hint() -> str:
    return ("SGLang is not installed for ExaAI. On a login node with internet run slurm/install-sglang.sh (it creates $BHASKERA_HOME/sglang, or set "
            "BHASKERA_SGLANG_HOME), or point BHASKERA_SGLANG_PYTHON at a Python that has sglang. Without it, use --engine ray.")


def cxx_env(python: str, env: Optional[dict] = None) -> dict:
    """The environment for the SGLang process. Its kernels (FlashInfer, sgl-kernel) are compiled on first use with nvcc, which calls g++: a compute node
    without the C++ headers needs the copy ``install-sglang.sh`` keeps in ``<SGLang folder>/c-include`` (C++ first: its ``<cmath>`` does ``#include_next <math.h>``,
    so the C headers must come after it, not on CPATH). nvcc itself comes from the CUDA toolkit named by CUDA_HOME (``module load`` one that matches the PyTorch
    CUDA version, or the build stops with "CUDA compiler and CUDA toolkit headers are incompatible")."""
    out = compiler_env(python, env)
    cuda = out.get("BHASKERA_CUDA_HOME", "")
    if not cuda:
        try:
            from . import cluster_profile
            cuda = cluster_profile.current().cuda_home
        except Exception:
            cuda = ""
    have_nvcc = bool(out.get("CUDA_HOME")) and (Path(out["CUDA_HOME"]) / "bin" / "nvcc").exists()
    if cuda and not have_nvcc and (Path(cuda) / "bin" / "nvcc").exists():      # the cluster's toolkit: a pip nvcc often does not match the runtime headers
        out["CUDA_HOME"] = cuda
        out["PATH"] = str(Path(cuda) / "bin") + (":" + out["PATH"] if out.get("PATH") else "")
    headers = Path(python).parent.parent / "c-include"
    if headers.is_dir() and not Path("/usr/include/c++").exists() and (headers / "c++").is_dir():
        dirs = [str(d) for v in sorted((headers / "c++").iterdir()) for d in (v, *sorted(v.glob("*-linux*")))] + [str(headers)]
        out["CPLUS_INCLUDE_PATH"] = ":".join(dirs + ([out["CPLUS_INCLUDE_PATH"]] if out.get("CPLUS_INCLUDE_PATH") else []))
        out["C_INCLUDE_PATH"] = str(headers) + (":" + out["C_INCLUDE_PATH"] if out.get("C_INCLUDE_PATH") else "")
        out["CPATH"] = ":".join(x for x in out.get("CPATH", "").split(":") if x and x != str(headers))
        if not out["CPATH"]:
            del out["CPATH"]
    return out


def build_command(python: str, model: str, adapter: Optional[str], port: int, *, tensor_parallel: int = 1, nodes: int = 1, node_rank: int = 0,
                  dist_addr: str = "", max_model_len: int = 0, dtype: str = "bfloat16", trust_remote_code: bool = False, extra: Optional[list] = None,
                  four_bit: bool = False, replicas: int = 0) -> list[str]:
    """The SGLang server command for one node. ``tensor_parallel`` is the total number of GPUs over all nodes."""
    if tensor_parallel < 1 or nodes < 1:
        raise VllmError("--tensor-parallel and --nodes must be at least 1")
    cmd = [python, "-m", "sglang.launch_server", "--model-path", model, "--served-model-name", BASE_NAME, "--host", "127.0.0.1", "--port", str(port),
           "--dtype", dtype, "--tp-size", str(tensor_parallel)]
    if max_model_len:
        cmd += ["--context-length", str(max_model_len)]
    if four_bit:                                   # 4-bit weights loaded with bitsandbytes, as the other engines do
        cmd += ["--quantization", "bitsandbytes"]
    if replicas and replicas > 1:                  # data parallel copies of the model on this node
        cmd += ["--dp-size", str(replicas)]
    if nodes > 1:
        if not dist_addr:
            raise VllmError("several nodes need the address of the first node (--dist-init-addr)")
        cmd += ["--nnodes", str(nodes), "--node-rank", str(node_rank), "--dist-init-addr", dist_addr]
    if adapter:
        cmd += ["--enable-lora", "--lora-paths", f"{TUNED_NAME}={adapter}", "--max-lora-rank", str(max(8, adapter_rank(adapter)))]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    return cmd + list(extra or [])


def run(model: str, adapter: Optional[str], port: int, *, tensor_parallel: int = 1, nodes: int = 1, max_model_len: int = 0, dtype: str = "bfloat16",
        trust_remote_code: bool = False, cap: int = 4096, env: Optional[dict] = None, spawn: Callable = subprocess.Popen,
        four_bit: bool = False, replicas: int = 0) -> int:
    from . import serve as serve_mod
    python = sglang_python(env)
    if not python:
        print(f"error: {install_hint()}")
        return 1
    source = os.environ if env is None else env
    rank = int(source.get("SLURM_PROCID", "0") or 0) if nodes > 1 else 0
    backend_port = free_port() if nodes == 1 else int(source.get("BHASKERA_SGLANG_PORT", "30000"))
    dist_addr = ""
    if nodes > 1:
        # The head is the first node of this srun step, not of the whole job: inside a bigger allocation srun may place the step on other
        # nodes (some may still be busy), and the workers must connect to the node that really runs rank 0.
        nodelist = source.get("SLURM_STEP_NODELIST") or source.get("SLURM_JOB_NODELIST", "")
        first = (subprocess.run(["scontrol", "show", "hostnames", nodelist], capture_output=True, text=True).stdout.split() or [socket.gethostname()])[0]
        dist_addr = f"{first}:{int(source.get('BHASKERA_SGLANG_DIST_PORT', '5000')) + int(source.get('SLURM_JOB_ID', '0') or 0) % 1000}"
    cmd = build_command(python, model, adapter, backend_port, tensor_parallel=tensor_parallel, nodes=nodes, node_rank=rank, dist_addr=dist_addr,
                        max_model_len=max_model_len, dtype=dtype, trust_remote_code=trust_remote_code, extra=shlex.split(source.get("BHASKERA_SGLANG_ARGS", "")),
                        four_bit=four_bit, replicas=replicas)
    print(f"starting SGLang (node {rank + 1} of {nodes}): " + " ".join(cmd), flush=True)
    proc = spawn(cmd, env=cxx_env(python, env), start_new_session=True)

    def stop() -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()

    def on_term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    if rank > 0:                                   # the other nodes only run their part of the model; the chat server is on the first node
        try:
            return proc.wait() or 0
        except KeyboardInterrupt:
            stop()
            return 0
    try:
        wait_ready(f"http://127.0.0.1:{backend_port}", proc, timeout=3600)
    except (VllmError, KeyboardInterrupt) as e:
        stop()
        print(f"error: {e}" if isinstance(e, VllmError) else "stopped while SGLang was loading")
        return 1
    host = VllmHost(f"http://127.0.0.1:{backend_port}", bool(adapter), tuned_model=f"{BASE_NAME}:{TUNED_NAME}")
    info = {"model": os.path.basename(model.rstrip("/")), "adapter": serve_mod.adapter_label(adapter), "host": socket.gethostname(),
            "modalities": ["text"], "engine": "sglang", "nodes": nodes}
    srv = serve_mod.serve(host, info, port, cap)
    print(f"=== serving on {socket.gethostname()}:{port} (SGLang, {nodes} node{'s' if nodes > 1 else ''}) ===", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop()
    return 0
