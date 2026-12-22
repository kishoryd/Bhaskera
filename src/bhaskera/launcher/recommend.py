"""Recommend how to fine-tune a model on this cluster: method, parallelism, nodes, and a recipe to start from.

    python -m bhaskera.launcher.recommend /scratch/<project>/<user>/models/Qwen3-14B
    python -m bhaskera.launcher.recommend --params 70 --tokens 1.2e9 --hours 12
    python -m bhaskera.launcher.recommend Qwen/Qwen3-30B-A3B --moe --params 30 --active 3.3
    python -m bhaskera.launcher.recommend <model folder> --full            # full fine-tuning instead of LoRA

The advice comes from what was measured on PARAM Rudra (A100 80 GB, 128 nodes, 125 benchmark runs, see the Benchmarks page) and
from the size of the model, read from the model folder (``config.json`` and the weight files) or given with ``--params``:

* a dense model that fits one GPU in bf16: LoRA with DDP (the weights are the only big thing, so nothing is split);
* a dense model that fits one GPU in 4-bit: QLoRA with DDP (the fastest setup measured for 14 B to 123 B);
* a mixture-of-experts model that fits one GPU in bf16: LoRA with DDP; the frozen experts are stacked and run in one batch
  (Qwen3-30B-A3B: 16.5 % MFU, twice Pipeline);
* a mixture-of-experts model that fits one GPU in 4-bit: QLoRA with DDP (Sarvam-105B);
* a model that fits neither: Pipeline (it measured 3-4x faster than FSDP or HSDP);
* full fine-tuning: FSDP over every GPU (the weights, gradients and optimizer state are cut into pieces).

The sizes use rules of thumb (bf16 weights 2 bytes per parameter, 4-bit 0.53, full fine-tuning about 16 bytes with the optimizer),
so a recommendation is a good place to start, not a promise: ``./submit.sh <recipe> <nodes> <hours>`` with ``DRY_RUN=1`` still
checks the real thing. Time estimates need the GPU's peak speed (``peak_tflops`` in the cluster profile, or ``--peak-tflops``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Optional

from bhaskera.launcher import cluster_profile

BF16_BYTES = 2.0
NF4_BYTES = 0.53
FULL_FT_BYTES = 16.0                 # weights + gradients + fp32 Adam state, per parameter
LORA_OVERHEAD_GB = 8.0               # activations at seq_len 4096 with checkpointing, adapters, buffers
FIT = 0.95                           # share of the GPU's memory that may be planned
MFU = {"qlora_ddp": 0.35, "ddp": 0.31, "pipeline_dense": 0.28, "pipeline_moe": 0.08, "fsdp": 0.08,   # PARAM Rudra benchmark, 8 to 128 nodes
       "ddp_moe": 0.16, "qlora_ddp_moe": 0.06,
       "fsdp_nvlink": 0.27}               # H100 SXM, 4 per node with NVLink (Grace): Qwen3-14B LoRA FSDP 27%, DDP 26%
FLOPS_PER_PARAM_LORA = 4.5           # per token and (active) parameter: calibrated on the benchmark (forward + activation gradients)
FLOPS_PER_PARAM_FULL = 6.0
# The hardware the rules and MFU figures above were measured on. Advice for other hardware says what it assumes.
MEASURED_ON = "A100 80GB PCIe, 2 per node, no NVLink, InfiniBand between nodes (PARAM Rudra)"

# the shipped recipes: (largest total size in billions it was measured at, name pattern)
SHIPPED = {
    ("qlora_ddp", False): [(15.5, "qwen3-14b-qlora-ddp"), (80, "llama-3.3-70b-qlora-ddp"), (130, "mistral-large-123b-qlora-ddp")],
    ("ddp", False): [(15.5, "qwen3-14b-lora-ddp")],
    ("pipeline", False): [(15.5, "qwen3-14b-lora-pipeline"), (80, "llama-3.3-70b-lora-pipeline"), (130, "mistral-large-123b-lora-pipeline")],
    ("pipeline", True): [(35, "qwen3-30b-a3b-lora-pipeline"), (260, "qwen3-235b-a22b-lora-pipeline")],
    ("ddp", True): [(35, "qwen3-30b-a3b-lora-ddp")],
    ("qlora_ddp", True): [(35, "qwen3-30b-a3b-qlora-ddp"), (110, "sarvam-105b-moe-qlora-ddp")],
    ("fsdp", False): [(15.5, "qwen3-14b-lora-fsdp"), (80, "llama-3.3-70b-lora-fsdp"), (130, "mistral-large-123b-lora-fsdp")],
    ("fsdp", True): [(35, "qwen3-30b-a3b-lora-fsdp"), (260, "qwen3-235b-a22b-lora-fsdp")],
}


class RecommendError(Exception):
    """A model whose size cannot be found, in words for the person who asked."""


def _pow2_at_least(x: float) -> int:
    n = 1
    while n < x:
        n *= 2
    return n


def _count_params_b(folder: Path, cfg: dict) -> Optional[float]:
    """Parameters in billions, from the size of the weight files (the index file when there is one)."""
    dtype_bytes = {"float32": 4, "float16": 2, "bfloat16": 2}.get(str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16"), 2)
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        total = (json.loads(index.read_text()).get("metadata") or {}).get("total_size")
        if total:
            return total / dtype_bytes / 1e9
    files = list(folder.glob("*.safetensors"))
    if files:
        return sum(f.stat().st_size for f in files) / dtype_bytes / 1e9
    return None


def read_model(path: str | Path) -> dict:
    """Size facts from a model folder: parameters (billions), whether it is a mixture of experts, whether it takes images/audio."""
    p = Path(path)
    cfg_file = p / "config.json"
    if not cfg_file.is_file():
        raise RecommendError(f"{path}: no config.json (give a downloaded model folder, or use --params)")
    cfg = json.loads(cfg_file.read_text())
    text = cfg.get("text_config") or cfg
    params = _count_params_b(p, cfg)
    experts = int(text.get("num_experts") or text.get("num_local_experts") or text.get("n_routed_experts") or 0)
    active = None
    if experts and params:
        per_tok = int(text.get("num_experts_per_tok") or text.get("num_experts_per_token") or 0)
        if per_tok:
            active = params * (per_tok / experts) * 0.9 + params * 0.03      # rough: the experts that run, plus attention and embeddings
    arch = " ".join(cfg.get("architectures") or []).lower()
    multimodal = bool(cfg.get("vision_config") or cfg.get("audio_config") or any(k in arch for k in ("vl", "vision", "audio", "omni", "llava")))
    heads = int(text.get("num_attention_heads") or 0)
    hidden = int(text.get("hidden_size") or 0)
    head_dim = int(text.get("head_dim") or (hidden // heads if heads else 0))
    return {"name": p.name, "params_b": params, "moe": experts > 0, "experts": experts, "active_b": active, "multimodal": multimodal,
            "max_len": text.get("max_position_embeddings"), "layers": int(text.get("num_hidden_layers") or 0),
            "kv_heads": int(text.get("num_key_value_heads") or heads or 0), "head_dim": head_dim, "heads": heads}


def guess_from_name(name: str) -> dict:
    """Sizes from a name such as Qwen3-30B-A3B or Llama-3.3-70B-Instruct."""
    sizes = [float(x) for x in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", name)]
    m = re.search(r"-A(\d+(?:\.\d+)?)B", name, re.I)
    active = float(m.group(1)) if m else None
    if not sizes:
        raise RecommendError(f"cannot tell the size of '{name}': give --params <billions>")
    return {"name": name, "params_b": max(sizes), "moe": active is not None or bool(re.search(r"moe", name, re.I)), "experts": 0,
            "active_b": active, "multimodal": bool(re.search(r"-vl|vision|omni|audio", name, re.I)), "max_len": None}


def _nearest(kind: str, moe: bool, params_b: float) -> Optional[str]:
    for limit, name in SHIPPED.get((kind, moe), []):
        if params_b <= limit:
            return name
    return None


def _plan_full_finetune(out: dict, why: list, warn: list, P: float, budget: float, gpus_per_node: int, moe: bool) -> str:
    """Full fine-tuning: FSDP, with enough GPUs to hold weights, gradients and optimizer state."""
    out["method"] = "full"
    total_gpus_for_fit = math.ceil(P * FULL_FT_BYTES / (budget * 0.8))
    out["strategy"] = "fsdp"
    out["nodes_multiple"] = 1
    out["min_nodes"] = max(1, math.ceil(total_gpus_for_fit / gpus_per_node))
    why.append(f"full fine-tuning keeps weights, gradients and optimizer state: about {P * FULL_FT_BYTES:,.0f} GB, so FSDP cuts them over "
               f"at least {total_gpus_for_fit} GPUs ({out['min_nodes']} node(s))")
    warn.append("FSDP measured 3-4x slower than DDP or Pipeline on PARAM Rudra (5-12 % MFU); LoRA reaches nearly the same accuracy, "
                "so use full fine-tuning only when the task needs it")
    warn.append("full fine-tuning saves sharded checkpoints; `export` to a Hugging Face folder is for LoRA runs (merge) only")
    if moe:
        why.append("mixture-of-experts model: it will be slow with FSDP; LoRA with Pipeline is the measured fast path")
    return "fsdp"


def _plan_moe(out: dict, why: list, P: float, w_bf16: float, budget: float, gpu_mem_gb: float, gpus_per_node: int) -> str:
    """A mixture-of-experts model: DDP when it fits one GPU (bf16, else 4-bit), else Pipeline."""
    if w_bf16 + LORA_OVERHEAD_GB <= budget:
        out["strategy"] = "ddp"
        why.append(f"bf16 weights ({w_bf16:,.0f} GB) fit one {gpu_mem_gb:.0f} GB GPU: LoRA with DDP. The frozen experts are stacked and "
                   "run in one batch (Qwen3-30B-A3B: 16.5 % MFU, twice Pipeline)")
        return "ddp_moe"
    if P * NF4_BYTES + LORA_OVERHEAD_GB <= budget:
        out["strategy"], out["quantization"] = "ddp", "qlora"
        why.append(f"4-bit weights ({P * NF4_BYTES:,.0f} GB) fit one {gpu_mem_gb:.0f} GB GPU: QLoRA with DDP "
                   "(Sarvam-105B: 9.4 % MFU on 1 node, 5.9 % on 8)")
        return "qlora_ddp_moe"
    out["strategy"] = "pipeline"
    stages = max(4, _pow2_at_least(w_bf16 / (gpu_mem_gb * 0.4)))
    out["stages"] = stages
    out["nodes_multiple"] = max(1, stages // gpus_per_node)
    why.append(f"even 4-bit weights ({P * NF4_BYTES:,.0f} GB) do not fit one GPU: Pipeline with {stages} stages, each holding a slice of "
               "the layers (Qwen3-235B-A22B: 9-10 % MFU)")
    return "pipeline_moe"

def _plan_dense(out: dict, why: list, P: float, w_bf16: float, budget: float, gpu_mem_gb: float, gpus_per_node: int) -> str:
    """A dense model: QLoRA with DDP when the 4-bit weights fit one GPU, else Pipeline."""
    if P * NF4_BYTES + LORA_OVERHEAD_GB <= budget:
        out["strategy"], out["quantization"] = "ddp", "qlora"
        why.append(f"4-bit weights ({P * NF4_BYTES:,.0f} GB) fit one {gpu_mem_gb:.0f} GB GPU: QLoRA with DDP, the fastest setup measured "
                   "for dense 14 B to 123 B models (35-39 % MFU); every GPU holds the model, only the small adapter updates cross the network")
        if w_bf16 * 1.15 <= budget:
            why.append(f"bf16 LoRA with DDP also fits ({w_bf16:,.0f} GB) and avoids the small error of 4-bit weights, about 10 % slower (31 % MFU): "
                       f"recipes/{_nearest('ddp', False, P) or 'qwen3-14b-lora-ddp'}.yaml")
        return "qlora_ddp"
    out["strategy"] = "pipeline"
    stages = _pow2_at_least(w_bf16 / (gpu_mem_gb * 0.4))
    out["stages"] = stages
    out["nodes_multiple"] = max(1, stages // gpus_per_node)
    why.append(f"even 4-bit weights ({P * NF4_BYTES:,.0f} GB) do not fit one GPU: Pipeline with {stages} stages")
    return "pipeline_dense"


def _estimate_time(out: dict, warn: list, kind: str, full: bool, active: float, gpus_per_node: int, tokens, hours, nodes, peak, max_nodes) -> None:
    """Fill in nodes, tokens per second and hours, when a peak speed for the GPU is known."""
    flops_tok = (FLOPS_PER_PARAM_FULL if full else FLOPS_PER_PARAM_LORA) * active * 1e9
    mfu = MFU["fsdp"] if full else MFU[kind]
    out["mfu_assumed"] = mfu
    if peak and (tokens or hours or nodes):
        per_gpu_tok_s = mfu * peak * 1e12 / flops_tok
        out["tokens_per_s_per_gpu"] = round(per_gpu_tok_s)
        mult = out["nodes_multiple"]
        floor = out.get("min_nodes", mult)
        floor = max(mult, math.ceil(floor / mult) * mult)
        if nodes:
            chosen = max(floor, math.ceil(nodes / mult) * mult)
            if chosen != nodes:
                warn.append(f"{nodes} nodes does not suit this setup (a multiple of {mult}, at least {floor}); {chosen} used for the estimate")
        elif tokens and hours:
            need = tokens / (hours * 3600 * per_gpu_tok_s * gpus_per_node)
            chosen = max(floor, math.ceil(need / mult) * mult)
        else:
            chosen = floor
        if max_nodes and chosen > max_nodes:
            warn.append(f"{chosen} nodes would be needed but this cluster allows {max_nodes} per job; the estimate uses {max_nodes}")
            chosen = max(mult, (max_nodes // mult) * mult)
        out["nodes"] = chosen
        if tokens:
            out["hours_estimate"] = round(tokens / (chosen * gpus_per_node * per_gpu_tok_s) / 3600, 2)
            if hours and out["hours_estimate"] > hours * 1.05:
                warn.append(f"the estimate ({out['hours_estimate']:.1f} h) is longer than the {hours} h asked for: more nodes, fewer tokens, or checkpoints and resume")
        gpu = out.get("gpu_name") or ""
        other = gpu and "A100" not in gpu.upper()
        warn.append("time estimates assume the efficiency measured on PARAM Rudra's A100 benchmark"
                    + (f", scaled to the {gpu}'s peak; measure a short run on it before trusting the hours" if other else "")
                    + "; the real figure depends on sequence length and the network")
    elif not peak and (tokens or hours or nodes):
        warn.append("no time estimate: set peak_tflops in the cluster profile or give --peak-tflops (A100 312, H100 989)")
    else:
        out["nodes"] = max(out["nodes_multiple"], out.get("min_nodes", 1))


def _adjust_for_links(out: dict, why: list, warn: list, P: float, w_bf16: float, budget: float, gpus_per_node: int,
                      nvlink: Optional[bool], network: str, full: bool, moe: bool) -> None:
    """The measured rules come from PCIe nodes with 2 GPUs. Where GPUs share NVLink, sharding inside a node is cheap,
    so FSDP inside the node (HSDP across nodes) replaces Pipeline when the model fits one node. Across Ethernet,
    traffic between nodes is the bottleneck."""
    node_budget = budget * gpus_per_node
    if nvlink and gpus_per_node >= 2:
        if full:
            if out.get("min_nodes", 1) > 1:
                out["hsdp_shard_size"] = gpus_per_node
                why.append(f"NVLink inside each node: HSDP (hsdp_shard_size: {gpus_per_node}) shards within a node over NVLink and "
                           "only exchanges gradients between nodes")
            warn[:] = [w for w in warn if not w.startswith("FSDP measured 3-4x slower")]
            warn.append("FSDP was slow on PCIe-only nodes; on NVLink H100 nodes it measured as fast as DDP (14B LoRA), "
                        "full fine-tuning over NVLink is not measured yet")
        elif out["strategy"] == "pipeline" and (P * BF16_BYTES * 1.15 + LORA_OVERHEAD_GB * gpus_per_node) <= node_budget:
            out["strategy"], out["stages"], out["nodes_multiple"], out["quantization"] = "fsdp", None, 1, None
            out["kind"] = "fsdp_nvlink"
            out["hsdp_shard_size"] = gpus_per_node
            why.append(f"bf16 weights ({w_bf16:,.0f} GB) fit one node's {gpus_per_node} GPUs ({node_budget:,.0f} GB) and they share "
                       f"NVLink: FSDP inside the node, HSDP (hsdp_shard_size: {gpus_per_node}) across nodes, instead of Pipeline")
            warn.append("FSDP over NVLink measured as fast as DDP on one H100 node (14B LoRA) with less memory per GPU; "
                        "HSDP across nodes is not measured yet")
    elif nvlink is False and gpus_per_node >= 2 and out["strategy"] == "fsdp" and not full:
        why.append("no NVLink between the GPUs of a node: FSDP traffic goes over PCIe, which is why DDP or Pipeline is preferred here")
    if (network or "").lower().startswith("eth"):
        warn.append("nodes are joined by Ethernet: jobs on more than one node spend much of each step on the network; "
                    "prefer one node, DDP with QLoRA, or HSDP so only gradients cross between nodes")


def recommend(model: dict, gpu_mem_gb: float = 80, gpus_per_node: int = 2, full: bool = False, tokens: Optional[float] = None,
              hours: Optional[float] = None, nodes: Optional[int] = None, peak_tflops: Optional[float] = None,
              max_nodes: Optional[int] = None, gpu: str = "", gpu_name: str = "", nvlink: Optional[bool] = None,
              network: str = "") -> dict:
    """The advice as a dict: strategy, quantization, stages, nodes, recipe, reasons, warnings and estimates."""
    P = float(model["params_b"])
    moe = bool(model.get("moe"))
    active = float(model["active_b"]) if model.get("active_b") else (P * 0.11 if moe else P)
    why: list[str] = []
    warn: list[str] = []
    budget = gpu_mem_gb * FIT
    out: dict = {"model": model["name"], "params_b": round(P, 1), "moe": moe, "active_b": round(active, 1) if moe else None,
                 "method": "full" if full else "lora", "quantization": None, "strategy": None, "stages": None, "nodes_multiple": 1,
                 "recipe": None, "reasons": why, "warnings": warn, "kind": None,
                 "gpu": gpu, "gpu_name": gpu_name, "gpu_mem_gb": gpu_mem_gb, "gpus_per_node": gpus_per_node,
                 "nvlink": nvlink, "network": network, "hsdp_shard_size": None, "measured_on": MEASURED_ON}
    w_bf16 = P * BF16_BYTES

    if full:
        kind = _plan_full_finetune(out, why, warn, P, budget, gpus_per_node, moe)
    elif moe:
        kind = _plan_moe(out, why, P, w_bf16, budget, gpu_mem_gb, gpus_per_node)
    else:
        kind = _plan_dense(out, why, P, w_bf16, budget, gpu_mem_gb, gpus_per_node)
    out["kind"] = kind
    _adjust_for_links(out, why, warn, P, w_bf16, budget, gpus_per_node, nvlink, network, full, moe)
    kind = out["kind"]

    base_kind = kind.replace("_dense", "").replace("_moe", "").replace("_nvlink", "")
    recipe = _nearest("fsdp", moe, P) if full else _nearest(base_kind, moe, P)
    if recipe:
        out["recipe"] = recipe
        why.append(f"start from recipes/{recipe}.yaml (measured on a model of this size)")
    else:
        why.append("no shipped recipe is close in size: copy the nearest one in recipes/ and change model.name and the data paths")
    if model.get("multimodal"):
        why.append("the model takes images, video or audio: start from configs/multimodal/ (ddp.yaml for LoRA), not a text recipe")

    from bhaskera.utils.gpu_info import family_for
    family = family_for(gpu_name)
    if moe and family in ("hopper", "blackwell"):
        why.append(f"on {gpu_name} the experts run as one grouped matrix multiply (transformers 5, torch 2.8 or newer): "
                   "expect more tokens per second than the A100-based estimate")
    if family == "volta/turing":
        warn.append(f"{gpu_name} has no bf16 and flash-attn does not run on it: set model.dtype: float16 and model.attn_impl: sdpa")
    _estimate_time(out, warn, kind, full, active, gpus_per_node, tokens, hours, nodes, peak_tflops, max_nodes)
    return out


def render(r: dict) -> str:
    lines = [f"model       {r['model']}  ({r['params_b']} B parameters" + (f", about {r['active_b']} B active, mixture of experts)" if r["moe"] else ")")]
    method = "full fine-tuning" if r["method"] == "full" else ("QLoRA (4-bit)" if r["quantization"] else "LoRA")
    if r.get("gpu_name") or r.get("gpu"):
        link = {True: ", NVLink", False: ", PCIe only"}.get(r.get("nvlink"), "")
        lines.append(f"gpu         {r.get('gpu_name') or r.get('gpu')}  ({r.get('gpus_per_node')} per node, {r.get('gpu_mem_gb'):g} GB each{link})")
    lines.append(f"method      {method}")
    strat = r["strategy"].upper() + (f", {r['stages']} stages" if r["stages"] else "") + \
        (f", HSDP across nodes (hsdp_shard_size: {r['hsdp_shard_size']})" if r.get("hsdp_shard_size") else "")
    lines.append(f"parallelism {strat}")
    if r.get("nodes"):
        step = f"a multiple of {r['nodes_multiple']}" if r["nodes_multiple"] > 1 else "any number"
        lines.append(f"nodes       {r['nodes']} suggested ({step})")
    if r.get("hours_estimate") is not None:
        lines.append(f"time        about {r['hours_estimate']:.1f} h for the tokens given (rough)")
    if r["recipe"]:
        gpu_opt = f"--gpu {r['gpu']} " if r.get("gpu") else ""
        lines.append(f"recipe      recipes/{r['recipe']}.yaml   ->   ./submit.sh {gpu_opt}recipes/{r['recipe']}.yaml {r.get('nodes', 8)} <hours>")
    lines.append("")
    lines += ["why         " + r["reasons"][0]] + ["            " + x for x in r["reasons"][1:]] if r["reasons"] else []
    for w in r["warnings"]:
        lines.append("note        " + w)
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Recommend a way to fine-tune a model on this cluster.", formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", help="a downloaded model folder, or a name such as Qwen/Qwen3-14B")
    p.add_argument("--params", type=float, help="parameters in billions (when the folder or name does not say)")
    p.add_argument("--active", type=float, help="active parameters in billions for a mixture of experts")
    p.add_argument("--moe", action="store_true", help="the model is a mixture of experts")
    p.add_argument("--full", action="store_true", help="full fine-tuning instead of LoRA")
    p.add_argument("--tokens", type=float, help="training tokens (for a time estimate), e.g. 1.2e9")
    p.add_argument("--hours", type=float, help="the time you can wait: a node count is suggested")
    p.add_argument("--nodes", type=int, help="the node count you plan: a time is estimated")
    p.add_argument("--gpu-mem", type=float, help="memory of one GPU in GB (default: the cluster profile, else 80)")
    p.add_argument("--gpus-per-node", type=int, help="GPUs per node (default: from the cluster profile)")
    p.add_argument("--peak-tflops", type=float, help="bf16 peak of one GPU (default: the cluster profile)")
    p.add_argument("--gpu", help="the GPU type to plan for, on a cluster with several (python -m bhaskera.launcher.cluster_profile gpus)")
    p.add_argument("--json", action="store_true", help="print the answer as JSON")
    p.add_argument("--serve", action="store_true", help="recommend how to serve the model (Ray Serve, vLLM or SGLang, GPUs and nodes) instead of how to train it")
    p.add_argument("--context", type=int, default=4096, help="--serve: the longest conversation in tokens")
    p.add_argument("--users", type=int, default=1, help="--serve: questions at the same time")
    p.add_argument("--shared-prefix", action="store_true", help="--serve: many requests start with the same long text")
    a = p.parse_args(argv)
    if a.gpu:
        os.environ["BHASKERA_GPU"] = a.gpu
        cluster_profile.reset()
    try:
        cluster_profile.current()
    except ValueError as e:
        print(f"error: {e}")
        return 1
    if a.serve:
        from . import serve_pick
        rest = [x for x in (a.model,) if x] + (["--params", str(a.params)] if a.params else []) + (["--moe"] if a.moe else []) + \
               ["--context", str(a.context), "--users", str(a.users)] + (["--shared-prefix"] if a.shared_prefix else []) + (["--json"] if a.json else []) + \
               (["--gpus-per-node", str(a.gpus_per_node)] if a.gpus_per_node else []) + (["--gpu-mem", str(a.gpu_mem)] if a.gpu_mem else [])
        return serve_pick.main(rest)
    try:
        if not a.model and not a.params:
            p.error("give a model or --params")
        if a.model and Path(a.model).is_dir():
            model = read_model(a.model)
            if a.params:
                model["params_b"] = a.params
            elif model["params_b"] is None:
                model = {**model, **guess_from_name(Path(a.model).name)}
        elif a.model:
            model = guess_from_name(a.model)
            if a.params:
                model["params_b"] = a.params
        else:
            model = {"name": f"{a.params:g}B model", "params_b": a.params, "moe": False, "active_b": None, "multimodal": False}
        if a.moe:
            model["moe"] = True
        if a.active:
            model["active_b"] = a.active
        prof = cluster_profile.current()
        advice = recommend(model, gpu_mem_gb=a.gpu_mem or prof.gpu_mem_gb or 80, gpus_per_node=a.gpus_per_node or prof.gpus_per_node or 2,
                           full=a.full, tokens=a.tokens, hours=a.hours, nodes=a.nodes, peak_tflops=a.peak_tflops or prof.peak_tflops,
                           max_nodes=max((r.max_nodes for r in prof.partitions), default=None), gpu=prof.gpu, gpu_name=prof.gpu_name,
                           nvlink=prof.nvlink, network=prof.network)
    except RecommendError as e:
        print(f"error: {e}")
        return 1
    print(json.dumps(advice, indent=2) if a.json else render(advice))
    return 0


if __name__ == "__main__":
    sys.exit(main())
