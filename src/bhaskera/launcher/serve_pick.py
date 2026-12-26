"""Choose how to serve a model: Ray Serve or vLLM, on how many GPUs and nodes, from the model and the longest conversation it must handle.

    python -m bhaskera.launcher.serve_pick <model folder> --context 32000 [--users 20] [--gpus-per-node 2] [--gpu-mem 80]
    ./submit.sh serve --run <run id> --engine auto --context-len 32000      # the same choice, then start it

The chat server's engines:

* **ray** (the default): Ray Serve, one copy of the model per GPU, several answers at once, every feature (images, video, audio, tuned / base / both).
  Spreads its copies over all the nodes of a Ray cluster. Each copy holds the whole model, on one GPU or on the GPUs of one node.
* **vllm**: continuous batching and paged attention: the fastest for text with many users or long conversations, and the only way here to serve a model
  that does not fit on the GPUs of one node (tensor parallelism inside a node, pipeline parallelism across nodes, through Ray). Text only.

The rules (the memory figures are estimates: weights 2 bytes a parameter, the key/value cache from the model's own layers and heads):

1. A model that takes images, video or audio: ``ray`` (the others serve text only here).
2. A model whose weights do not fit the GPUs of one node: ``vllm`` over as many nodes as needed.
3. Otherwise ``vllm``: it answers faster even for one person (2.4 s against 47 s for 16 people in the docs' test), and much faster for long
   conversations and many users. Ray Serve stays the choice for comparing the tuned and the base model side by side.

If the engine the rules pick is not installed, the answer says so and falls back to the best one that is. Nothing here was benchmarked on this cluster: it is
an informed starting point, and the vLLM and Ray Serve numbers in the docs are from a 0.6B test model.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

from . import recommend, serve_vllm
from .openai_api import _model_type

BF16 = 2.0
USABLE = 0.88                       # share of a GPU's memory planned for weights and cache
LONG_KV_SHARE = 0.08                # one conversation's key/value cache above this share of a GPU's memory, or a context of LONG_TOKENS, counts as long
LONG_TOKENS = 32000                 # the documented threshold ("32,000 tokens or more")
MANY_USERS = 8
ONE_GPU = ("sarvam_moe",)            # model types whose own code vLLM cannot split over GPUs


def kv_gb_per_1k(model: dict) -> float:
    """Key/value cache of 1,000 tokens in GB (bf16), from the model's layers and heads; a rough size guess when they are unknown."""
    layers, kv, hd = model.get("layers") or 0, model.get("kv_heads") or 0, model.get("head_dim") or 0
    if layers and kv and hd:
        return 2 * layers * kv * hd * BF16 * 1000 / 1e9
    return 0.0000085 * float(model.get("params_b") or 7) * 1000           # about 0.12 GB per 1k tokens for a 14 B model


def installed(env: Optional[dict] = None) -> dict:
    """Which engines can run here."""
    return {"ray": True, "transformers": True, "vllm": serve_vllm.available(env)}


def pick(model: dict, context_len: int = 4096, users: int = 1, gpus_per_node: int = 2, gpu_mem_gb: float = 80, max_nodes: int = 16,
         have: Optional[dict] = None) -> dict:
    """{'engine', 'tensor_parallel', 'pipeline_parallel', 'nodes', 'why': [...], 'warnings': [...], 'fallback_from'}."""
    have = have or {"ray": True, "transformers": True, "vllm": True}
    P = float(model.get("params_b") or 0)
    why: list[str] = []
    warn: list[str] = []
    weights = P * BF16
    per_gpu = gpu_mem_gb * USABLE
    node_mem = per_gpu * gpus_per_node
    kv_conv = kv_gb_per_1k(model) * context_len / 1000
    out = {"engine": "ray", "tensor_parallel": 1, "pipeline_parallel": 1, "nodes": 1, "why": why, "warnings": warn, "weights_gb": round(weights, 1),
           "kv_gb_one_conversation": round(kv_conv, 2), "fallback_from": None}

    if model.get("multimodal"):
        why.append("the model takes images, video or audio: Ray Serve is the default for those (vLLM reads them too with --engine vllm)")
        out["tensor_parallel"] = _gpus_for(weights, kv_conv, per_gpu, gpus_per_node)
        return _finish(out, have, why)

    multi_node = weights * 1.1 > node_mem
    if multi_node:
        nodes = math.ceil((weights * 1.15 + kv_conv * 2) / node_mem)
        out["nodes"] = min(nodes, max_nodes)
        out["tensor_parallel"], out["pipeline_parallel"] = gpus_per_node, out["nodes"]
        if nodes > max_nodes:
            warn.append(f"the model needs about {nodes} nodes but only {max_nodes} are allowed")
        why.append(f"the weights ({weights:,.0f} GB) do not fit the {gpus_per_node} GPUs of one node ({node_mem:,.0f} GB usable): they are split over {out['nodes']} nodes "
                   f"(tensor parallel {gpus_per_node} inside a node, pipeline parallel {out['nodes']} across nodes); only vLLM can do that")
        out["engine"] = "vllm"
        return _finish(out, have, why)

    out["tensor_parallel"] = _gpus_for(weights, kv_conv, per_gpu, gpus_per_node)
    if out["tensor_parallel"] > 1:
        why.append(f"the weights ({weights:,.0f} GB) need {out['tensor_parallel']} GPUs of one node")
    long_conv = kv_conv > LONG_KV_SHARE * gpu_mem_gb or context_len >= LONG_TOKENS
    if long_conv:
        why.append(f"a conversation of {context_len:,} tokens takes about {kv_conv:,.1f} GB of key/value cache ({kv_conv / gpu_mem_gb:.0%} of a GPU): paged attention "
                   "(vLLM) uses that memory far better than Ray Serve's plain cache, and holds more conversations at once")
    if users >= MANY_USERS:
        why.append(f"{users} users at once: continuous batching (vLLM) answers them together on a GPU, where Ray Serve answers one question per copy at a time")
    if not (long_conv or users >= MANY_USERS):
        why.append("the model fits one node's GPUs: vLLM answers faster than Ray Serve even for one person; choose Ray Serve to compare the tuned "
                   "and the base model side by side")
    out["engine"] = "vllm"
    return _finish(out, have, why)


def split_problem(heads: int, tensor_parallel: int) -> Optional[str]:
    """A sentence when the model's attention heads cannot be shared out over ``tensor_parallel`` GPUs (vLLM needs heads % tp == 0), else None.
    Without this check every rank of the engine fails at load with an assertion, after minutes of waiting."""
    if heads and tensor_parallel > 1 and heads % tensor_parallel:
        fits = [d for d in range(tensor_parallel, 0, -1) if heads % d == 0][0]
        return (f"vLLM splits the model's {heads} attention heads over {tensor_parallel} GPUs, and {heads} is not divisible by {tensor_parallel}: "
                f"use --tensor-parallel {fits}")
    return None


def one_gpu_problem(model_type: str, tensor_parallel: int) -> Optional[str]:
    """A sentence when this type of model brings its own code that vLLM cannot split, and more than one GPU is asked for."""
    if model_type in ONE_GPU and tensor_parallel > 1:
        return "vLLM runs this model on one GPU only: use --tensor-parallel 1, and --gpus for a copy on each GPU"
    return None


def _gpus_for(weights: float, kv: float, per_gpu: float, gpus_per_node: int) -> int:
    need = (weights * 1.1 + kv) / per_gpu
    n = 1
    while n < need and n < gpus_per_node:
        n *= 2
    return min(n, gpus_per_node)


def advise(model_path: str, adapter: Optional[str] = None, context_len: int = 4096, share: bool = False, prof=None) -> dict:
    """What the Start inference form suggests for a model: the smallest setup each engine needs, and the one to use.

    ``ray``, ``ray_4bit`` and ``vllm`` are {'nodes', 'gpus'} (GPUs of one copy on each node) or None when that cannot hold the model;
    ``use`` is {'engine', 'nodes', 'gpus', 'four_bit'} or None when nothing here can."""
    from . import cluster_profile
    prof = prof or cluster_profile.current()
    info = _facts(model_path)
    g, mem = prof.gpus_per_node or 2, prof.gpu_mem_gb or 80
    P, per_gpu = float(info.get("params_b") or 0), mem * USABLE
    kv = kv_gb_per_1k(info) * context_len / 1000

    def on_one_node(weights: float) -> Optional[dict]:
        return {"nodes": 1, "gpus": _gpus_for(weights, kv, per_gpu, g)} if weights * 1.1 + kv <= per_gpu * g else None

    have = installed()
    chosen = pick(info, context_len, 1, g, mem, 10 ** 6, {**have, "vllm": True})
    problem = serve_vllm.model_problem(model_path) if have["vllm"] else "vLLM is not installed here"
    big = pick({**info, "multimodal": False}, context_len, MANY_USERS, g, mem, 10 ** 6)
    if not problem:
        problem = split_problem(int(info.get("heads") or 0), big["tensor_parallel"]) or one_gpu_problem(_model_type(model_path), big["tensor_parallel"])
    own_code = _own_code(model_path)
    unknown = None if own_code else _unknown_type(model_path)
    out = {"name": info.get("name") or Path(model_path).name, "weights_gb": round(P * BF16), "node_gb": round(per_gpu * g), "gpus_per_node": g,
           "ray": on_one_node(P * BF16),
           # transformers keeps the experts of the models it knows in one tensor, which bitsandbytes leaves in bf16
           "ray_4bit": on_one_node(P * recommend.NF4_BYTES) if not info.get("moe") or own_code else None,
           "vllm": None if problem else {"nodes": big["nodes"], "gpus": big["tensor_parallel"]}, "vllm_problem": problem, "own_code": own_code or _own_text_code(model_path), "use": None,
           # 8-bit weights (--fp8): half the memory of bf16, so often fewer GPUs or one node instead of several
           "vllm_fp8": None if problem else _setup(pick({**info, "multimodal": False, "params_b": P / 2}, context_len, MANY_USERS, g, mem, 10 ** 6)),
           "mtp": serve_vllm.has_mtp(model_path),
           "ray_problem": unknown}
    if unknown:                     # Ray Serve and Transformers load the model with transformers, which does not know this type
        out["ray"] = out["ray_4bit"] = None
    order = ["vllm"] if share else ["vllm", "ray", "ray_4bit"] if chosen["engine"] == "vllm" else ["ray", "vllm", "ray_4bit"]
    for way in order:
        if out[way]:
            out["use"] = {"engine": way.split("_")[0], "four_bit": way == "ray_4bit", **out[way]}
            break
    return out


def _setup(chosen: dict) -> dict:
    return {"nodes": chosen["nodes"], "gpus": chosen["tensor_parallel"]}


def _facts(model_path: str) -> dict:
    info = recommend.read_model(model_path) if Path(model_path).is_dir() else recommend.guess_from_name(model_path)
    if info.get("params_b") is None:
        info = {**info, **recommend.guess_from_name(Path(model_path).name)}
    return info


def _unknown_type(model_path: str) -> Optional[str]:
    """A sentence when the installed transformers has no model of this folder's type (and the folder brings no code of its own), else None."""
    import importlib.util
    try:
        mtype = str(json.loads((Path(model_path) / "config.json").read_text()).get("model_type") or "")
        root = Path(importlib.util.find_spec("transformers").origin).parent
        names = (root / "models" / "auto" / "configuration_auto.py").read_text()
    except (OSError, ValueError, AttributeError):
        return None                 # cannot tell: let the job decide
    if not mtype or (root / "models" / mtype.replace("-", "_")).is_dir() or f'"{mtype}"' in names:
        return None
    return f"the installed transformers does not know model type '{mtype}', and the folder brings no code for it"


def _own_code(model_path: str) -> bool:
    """True when the model runs its own Python code: it brings some, and the installed transformers has no model of that type."""
    import importlib.util
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
        root = Path(importlib.util.find_spec("transformers").origin).parent
    except (OSError, ValueError, AttributeError):
        return False
    return bool(config.get("auto_map")) and not (root / "models" / str(config.get("model_type"))).is_dir()


def _own_text_code(model_path: str) -> bool:
    """True when the tokenizer or processor is the folder's own Python code (Qwen4): vLLM then needs --trust-remote-code too."""
    for name in ("tokenizer_config.json", "processor_config.json"):
        try:
            if json.loads((Path(model_path) / name).read_text()).get("auto_map"):
                return True
        except (OSError, ValueError, AttributeError):
            continue
    return False


def _finish(out: dict, have: dict, why: list) -> dict:
    if not have.get(out["engine"], False):
        wanted = out["engine"]
        fallback = "ray" if out["nodes"] == 1 and have.get("ray") else None
        out["warnings"].append(f"{wanted} fits best but " + (have.get("problem") or "is not installed (install-vllm.sh)")
                               + (f"; using {fallback}" if fallback else "; no engine here can serve this: install one"))
        out["fallback_from"] = wanted
        out["engine"] = fallback or wanted
    return out


def pick_for(model_path: str, adapter: Optional[str], context_len: int, users: int) -> dict:
    """pick() for a model folder on this cluster (the GPUs per node and their memory come from the cluster profile)."""
    from . import cluster_profile
    prof = cluster_profile.current()
    info = _facts(model_path)
    return _link_note(pick(info, context_len, users, prof.gpus_per_node or 2, prof.gpu_mem_gb or 80, max((x.max_nodes for x in prof.partitions), default=16), _able(model_path)), prof)


def _able(model_path: str) -> dict:
    """installed(), without vLLM when the installed one cannot run this model."""
    have = installed()
    problem = serve_vllm.model_problem(model_path) if have["vllm"] else None
    return {**have, "vllm": False, "problem": problem} if problem else have


def _link_note(r: dict, prof) -> dict:
    """Tensor parallel moves activations between GPUs every layer: say so when the profile says the GPUs have no NVLink."""
    if (r.get("tensor_parallel") or 1) > 1 and getattr(prof, "nvlink", None) is False:
        r.setdefault("warnings", []).append(f"tensor parallel {r['tensor_parallel']} runs over PCIe on this GPU type (no NVLink): "
                                            "each layer exchanges data between GPUs, so expect fewer tokens/s than on NVLink nodes")
    return r


def resolve_args(argv: list[str], store: Optional[str] = None) -> list[str]:
    """The arguments of ``./submit.sh serve`` with ``--engine auto`` replaced by the engine chosen and its ``--nodes`` / ``--tensor-parallel``,
    so that the job is submitted with the right number of nodes. Arguments without ``--engine auto`` are returned as they are."""
    import argparse as _ap
    q = _ap.ArgumentParser(add_help=False, allow_abbrev=False)
    q.add_argument("--run", help="MLflow run id or registered name")
    q.add_argument("--model", help="model folder")
    q.add_argument("--adapter", help="adapter folder")
    q.add_argument("--store", help="MLflow store")
    q.add_argument("--engine", default="ray", help="engine to check (default ray)")
    q.add_argument("--context-len", type=int, default=4096, dest="context_len", help="longest conversation in tokens (default 4096)")
    q.add_argument("--users", type=int, default=1, help="users asking at once (default 1)")
    q.add_argument("--nodes", type=int, default=0, help="nodes to use (0: as few as fit)")
    known, _rest = q.parse_known_args(argv)
    if known.engine != "auto":
        return list(argv)
    model, adapter = known.model, known.adapter
    if known.run:
        from .evaluate import from_run
        from bhaskera import paths
        m, a = from_run(known.store or store or paths.mlflow_store(), known.run)
        model, adapter = model or m, adapter or a
    if not model:
        raise recommend.RecommendError("give --model or --run to choose an engine")
    choice = pick_for(model, adapter, known.context_len, known.users)
    for w in choice["warnings"]:
        print(f"note: {w}", file=sys.stderr)              # submit.sh shows these; before, they were dropped and the job failed only at run time
    if choice["fallback_from"] and choice["engine"] == choice["fallback_from"]:
        raise recommend.RecommendError(f"{choice['engine']} is needed for this model: {choice['warnings'][0]}")
    out, skip = [], False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok == "--engine":
            skip = True
            continue
        if tok.startswith("--engine="):
            continue
        out.append(tok)
    out += ["--engine", choice["engine"]]
    if choice["nodes"] > 1 and not known.nodes:
        out += ["--nodes", str(choice["nodes"])]
    if choice["tensor_parallel"] > 1:
        out += ["--tensor-parallel", str(choice["tensor_parallel"])]
    return out


def render(r: dict, model_name: str = "") -> str:
    nodes = f", {r['nodes']} nodes" if r["nodes"] > 1 else ""
    par = f" (tensor parallel {r['tensor_parallel']}" + (f", pipeline parallel {r['pipeline_parallel']}" if r["pipeline_parallel"] > 1 else "") + ")" \
        if (r["tensor_parallel"] > 1 or r["pipeline_parallel"] > 1) else ""
    lines = [f"serve with   {r['engine']}{par}{nodes}" + (f"   [{model_name}]" if model_name else "")]
    lines += ["why          " + w if i == 0 else "             " + w for i, w in enumerate(r["why"])]
    lines += ["note         " + w for w in r["warnings"]]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv        # run as a module, main() gets no argv: `resolve` was then never seen and submit.sh --engine auto failed
    p = argparse.ArgumentParser(allow_abbrev=False, description="Recommend a serving engine (Ray Serve or vLLM) for a model and a conversation length.")
    p.add_argument("model", nargs="?", help="a model folder or name")
    p.add_argument("--params", type=float, help="model size in billions of parameters")
    p.add_argument("--moe", action="store_true", help="the model is a mixture of experts")
    p.add_argument("--multimodal", action="store_true", help="the model reads images, video or audio")
    p.add_argument("--context", type=int, default=4096, help="the longest conversation in tokens (default 4096)")
    p.add_argument("--users", type=int, default=1, help="questions at the same time")
    p.add_argument("--gpus-per-node", type=int, help="GPUs per node (default: from the cluster profile)")
    p.add_argument("--gpu-mem", type=float, help="memory of one GPU in GB (default: from the cluster profile)")
    p.add_argument("--json", action="store_true", help="print the answer as JSON")
    a, rest = p.parse_known_args(argv) if argv and argv[0] == "resolve" else (p.parse_args(argv), [])
    if argv and argv[0] == "resolve":
        import shlex
        try:
            print(" ".join(shlex.quote(x) for x in resolve_args(argv[1:])))
            return 0
        except Exception as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    from . import cluster_profile
    prof = cluster_profile.current()
    try:
        if a.model and Path(a.model).is_dir():
            model = recommend.read_model(a.model)
            if a.params:
                model["params_b"] = a.params
            elif model["params_b"] is None:
                model = {**model, **recommend.guess_from_name(Path(a.model).name)}
        elif a.model:
            model = recommend.guess_from_name(a.model)
            if a.params:
                model["params_b"] = a.params
        elif a.params:
            model = {"name": f"{a.params:g}B model", "params_b": a.params}
        else:
            p.error("give a model or --params")
    except recommend.RecommendError as e:
        print(f"error: {e}")
        return 1
    model["moe"] = model.get("moe") or a.moe
    model["multimodal"] = model.get("multimodal") or a.multimodal
    r = _link_note(pick(model, a.context, a.users, a.gpus_per_node or prof.gpus_per_node or 2, a.gpu_mem or prof.gpu_mem_gb or 80,
                        max((x.max_nodes for x in prof.partitions), default=16), _able(a.model or "")), prof)
    print(json.dumps(r, indent=2) if a.json else render(r, model.get("name", "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
