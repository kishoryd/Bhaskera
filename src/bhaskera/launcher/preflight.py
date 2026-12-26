"""
bhaskera.launcher.preflight
===========================
bhaskera-preflight --config <yaml> [--num-gpus N] [--gpu-mem-gb 80]

Login-node (CPU-only, seconds) checks that catch failures which otherwise
surface minutes to hours into a multi-node job:
  * the model directory and tokenizer load (a missing `sentencepiece` only
    appeared once Mixtral's tokenizer was used, after several failed jobs)
  * flash-attn / Liger import against the installed torch (ABI mismatches)
  * tokenized caches exist and match data.seq_len / model (see
    cache_meta.py:validate_tokenized_cache)
  * config combinations known to fail on this cluster
  * a per-GPU memory estimate, and the smallest GPU count that fits

The memory model is an estimate for planning, not a guarantee: sharded
weights + the gathered FSDP units in flight + decoder-level activation
checkpoints + one layer's recompute + fixed overhead. Exit code 1 on FAIL.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import sys

_GIB = 1024 ** 3
_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
_FULL_FT_BYTES = 16.0      # full fine-tuning: weights, gradients and Adam state per parameter (the same rule as recommend.py)


class _Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, check: str, detail: str) -> None:
        self.rows.append((status, check, detail))
        print(f"[{status:4s}] {check:26s} {detail}", flush=True)

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for s, _, _ in self.rows)


class _WarningCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _check_model(cfg, rep: _Report) -> dict | None:
    path = cfg.model.name
    cfg_file = os.path.join(path, "config.json")
    if not os.path.isfile(cfg_file):
        rep.add("FAIL", "model directory", f"no config.json at {path}")
        return None
    with open(cfg_file) as f:
        model_cfg = json.load(f)
    shards = glob.glob(os.path.join(path, "*.safetensors"))
    rep.add("PASS" if shards else "FAIL", "model weights",
            f"{len(shards)} safetensors file(s) in {path}")
    return model_cfg


def _own_tokenizer_code(model: str) -> bool:
    """Whether the model's tokenizer is its own Python code (tokenizer_config.json maps AutoTokenizer to a file in the folder). A model
    with its own model code often has an ordinary tokenizer, which the small tokenizers library reads."""
    try:
        with open(os.path.join(model, "tokenizer_config.json")) as f:
            amap = json.load(f).get("auto_map") or {}
    except (OSError, ValueError):
        return True
    return bool(amap.get("AutoTokenizer")) if isinstance(amap, dict) else True


def _tokenizer_key(model: str) -> str:
    """The tokenizer files of a model folder with their sizes and dates: a passing check is remembered until one of them changes."""
    try:
        names = sorted(n for n in os.listdir(model) if n.startswith(("tokenizer", "special_tokens", "vocab", "merges", "added_tokens"))
                       or n.endswith(".py") or n == "config.json")
        return ";".join(f"{n}:{os.path.getsize(os.path.join(model, n))}:{os.path.getmtime(os.path.join(model, n))}" for n in names)
    except OSError:
        return ""


def _check_tokenizer(cfg, rep: _Report) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # A model folder with tokenizer.json is read with the small tokenizers library (what transformers itself uses for it): about
    # 0.5 s, against about 20 s to import transformers and torch on a busy login node. Models with their own code still go the long way.
    tj = os.path.join(cfg.model.name, "tokenizer.json")
    if os.path.isfile(tj) and (not cfg.model.trust_remote_code or not _own_tokenizer_code(cfg.model.name)):
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(tj)
            rep.add("PASS", "tokenizer", f"tokenizer.json reads, vocab {tok.get_vocab_size(with_added_tokens=True)}")
            return
        except Exception:  # noqa: BLE001 -- let transformers try and report its own error
            pass
    key = _tokenizer_key(cfg.model.name)
    cache = os.path.join(os.path.expanduser("~"), ".cache", "bhaskera", "preflight_tokenizers.json")
    try:
        with open(cache) as f:
            seen = json.load(f)
    except (OSError, ValueError):
        seen = {}
    if key and seen.get(cfg.model.name, {}).get("key") == key:      # loaded before and its files have not changed
        rep.add("PASS", "tokenizer", seen[cfg.model.name]["note"] + " (checked before)")
        return
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            cfg.model.name, trust_remote_code=bool(cfg.model.trust_remote_code)
        )
        note = f"{type(tok).__name__}, vocab {len(tok)}"
        rep.add("PASS", "tokenizer", note)
        if key:
            try:
                seen[cfg.model.name] = {"key": key, "note": note}
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                with open(cache + ".tmp", "w") as f:
                    json.dump(seen, f)
                os.replace(cache + ".tmp", cache)
            except OSError:
                pass
    except Exception as e:  # noqa: BLE001 -- report any load failure verbatim
        rep.add("FAIL", "tokenizer", f"{type(e).__name__}: {str(e)[:200]}")


def _kernel_key(*mods: str) -> str:
    """The files that decide whether a compiled kernel loads (torch and the package): a reinstall of either changes the key."""
    import importlib.util
    parts = []
    for m in ("torch",) + mods:
        try:
            spec = importlib.util.find_spec(m)
        except (ImportError, ValueError):
            spec = None
        origin = getattr(spec, "origin", None) if spec else None
        parts.append(f"{m}={origin}:{os.path.getmtime(origin) if origin and os.path.exists(origin) else 'missing'}")
    return ";".join(parts)


def _kernel_imports(name: str, mods: tuple[str, ...], probe) -> tuple[bool, str]:
    """Import the kernel package once and remember the answer for these exact files (importing it loads torch: about 6 s on a
    login node). The next check of the same install answers at once; a new torch or kernel build is checked again."""
    path = os.path.join(os.path.expanduser("~"), ".cache", "bhaskera", "preflight_kernels.json")
    key = _kernel_key(*mods)
    try:
        with open(path) as f:
            seen = json.load(f)
    except (OSError, ValueError):
        seen = {}
    hit = seen.get(name)
    if isinstance(hit, dict) and hit.get("key") == key and hit.get("ok"):
        return True, hit.get("detail", "")
    try:
        ok, detail = True, probe()
    except ImportError as e:
        ok, detail = False, str(e)
    if ok:                                     # only a success is remembered: a failure is checked again next time
        seen[name] = {"key": key, "ok": True, "detail": detail}
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "w") as f:
                json.dump(seen, f)
            os.replace(path + ".tmp", path)
        except OSError:
            pass
    return ok, detail


def _check_kernels(cfg, rep: _Report) -> None:
    if cfg.model.attn_impl == "flash_attention_2":
        def probe():
            import flash_attn
            import flash_attn_2_cuda  # noqa: F401 -- fails on a torch ABI mismatch
            return flash_attn.__version__
        ok, detail = _kernel_imports("flash_attn", ("flash_attn", "flash_attn_2_cuda"), probe)
        if ok:
            rep.add("PASS", "flash-attn", f"{detail} imports against this torch")
        else:
            rep.add("FAIL", "flash-attn", f"attn_impl=flash_attention_2 but: {detail}")
    else:
        rep.add("INFO", "attention", f"attn_impl={cfg.model.attn_impl}")
    if cfg.model.use_liger_kernel:
        def probe():
            import liger_kernel  # noqa: F401
            return ""
        ok, detail = _kernel_imports("liger_kernel", ("liger_kernel",), probe)
        if ok:
            rep.add("PASS", "liger-kernel", "imports")
        else:
            rep.add("FAIL", "liger-kernel", f"use_liger_kernel=true but: {detail}")


def _check_caches(cfg, rep: _Report) -> None:
    from bhaskera.cache_meta import validate_tokenized_cache as _validate_tokenized_cache

    from bhaskera import datamix
    mix = getattr(cfg.data, "mix", None) or []
    fields = [(f"mix {i}", e["path"]) for i, e in enumerate(mix, 1)] or [("tokenized_path", getattr(cfg.data, "tokenized_path", None))]
    if mix:
        try:
            datamix.check_together([e["path"] for e in mix])
            steps = datamix.plan(mix)
            often = [s for s in steps if s["times"] > datamix.REPEAT_NOTE]
            rep.add("WARN" if often else "PASS", "data.mix", "; ".join(datamix.describe(steps)) +
                    ("; a dataset read this often is learnt by heart: lower its weight or add data" if often else ""))
        except (ValueError, OSError) as e:
            rep.add("FAIL", "data.mix", str(e)[:260])
    for field, path in [*fields, ("val_tokenized_path", getattr(cfg.data, "val_tokenized_path", None))]:
        if not path:
            rep.add("INFO", field, "not set")
            continue
        parquet = glob.glob(os.path.join(path, "*.parquet"))
        if not parquet:
            rep.add("FAIL", field, f"no parquet files at {path}")
            continue
        capture = _WarningCapture()
        logger = logging.getLogger("bhaskera.data.tokenize")
        logger.addHandler(capture)
        try:
            _validate_tokenized_cache(path, cfg)
        except ValueError as e:
            rep.add("FAIL", field, str(e)[:260])
            continue
        finally:
            logger.removeHandler(capture)
        if capture.messages:
            rep.add("WARN", field, capture.messages[0][:260])
        else:
            rep.add("PASS", field, f"{len(parquet)} parquet file(s), seq_len/model match")


def _check_config(cfg, model_cfg: dict, rep: _Report) -> None:
    fsdp = cfg.training.distributed.fsdp
    strategy = cfg.training.distributed.strategy.lower()
    num_experts = int(model_cfg.get("num_experts") or model_cfg.get("num_local_experts") or 0)
    if strategy == "fsdp" and num_experts >= 64 and fsdp.shard_experts_individually:
        layers = int(model_cfg.get("num_hidden_layers", 0))
        rep.add("WARN", "shard_experts_individually",
                f"true with {num_experts} experts x {layers} layers = "
                f"{num_experts * layers} tiny FSDP units; this hung all MoE runs in NCCL "
                "collectives here (engineering report 2.6). Use false.")
    ac = fsdp.activation_checkpointing if strategy == "fsdp" else cfg.training.distributed.ddp.activation_checkpointing
    if not ac:
        rep.add("WARN", "activation_checkpointing", "disabled; activation memory grows with layers x seq_len")
    if num_experts and cfg.lora.enabled and getattr(cfg.lora, "include_experts", False):
        rep.add("INFO", "lora.include_experts", "true: LoRA on every expert multiplies adapter count")


def _expert_parallel_problems(cfg, ep: int, experts: int, strategy: str, num_gpus: int) -> list[str]:
    problems = []
    if strategy != "ddp":
        problems.append("expert_parallel works with strategy: ddp")
    if str(getattr(cfg.model, "quantization", "none") or "none").lower() != "none":
        problems.append("expert_parallel needs the experts in 16-bit: it cannot be combined with QLoRA (model.quantization)")
    if not cfg.lora.enabled or getattr(cfg.lora, "include_experts", False):
        problems.append("expert_parallel keeps the experts frozen: it needs lora.enabled and lora.include_experts: false")
    if not experts:
        problems.append("expert_parallel is for mixture-of-experts models, and this model has no experts")
    elif experts % ep:
        problems.append(f"the model's {experts} experts cannot be shared out evenly over expert_parallel={ep} GPUs")
    if num_gpus and num_gpus % ep:
        problems.append(f"expert_parallel={ep} must divide the {num_gpus} GPUs of the job")
    return problems


def _context_parallel_problems(cfg, cp: int, experts: int, multimodal: bool, strategy: str, num_gpus: int) -> list[str]:
    problems = []
    if os.environ.get("BHASKERA_EXPERIMENTAL") != "1":
        problems.append("context_parallel is experimental: set BHASKERA_EXPERIMENTAL=1 to use it")
    if strategy not in ("ddp", "fsdp"):
        problems.append("context_parallel works with strategy: ddp or fsdp (FSDP2 and HSDP), not pipeline")
    if str(getattr(cfg.model, "attn_impl", "") or "").lower() != "sdpa":
        problems.append("context_parallel needs model.attn_impl: sdpa")
    if getattr(cfg.data, "runtime_packing", False):
        problems.append("context_parallel cannot be combined with data.runtime_packing yet")
    if multimodal:
        problems.append("context_parallel is for text models for now (not multimodal models)")
    moe = getattr(cfg, "moe", None)
    if experts and float(getattr(moe, "router_z_loss_weight", 0.0) or 0.0) > 0:
        problems.append("context_parallel does not use the router z-loss yet: set moe.router_z_loss_weight: 0")
    if getattr(cfg.data, "seq_len", 0) and int(cfg.data.seq_len) % cp:
        problems.append(f"context_parallel={cp} needs data.seq_len divisible by {cp}; it is {cfg.data.seq_len}")
    if num_gpus and num_gpus % cp:
        problems.append(f"context_parallel={cp} must divide the {num_gpus} GPUs of the job")
    return problems


def _pipeline_problems(d, num_gpus: int) -> list[str]:
    stages = int(getattr(getattr(d, "pipeline", None), "stages", 0) or 0)
    if stages and stages < 2:
        return [f"pipeline.stages={stages}: a pipeline needs at least 2 stages"]
    if stages and num_gpus and num_gpus % stages:
        return [f"pipeline.stages={stages} must divide the {num_gpus} GPUs of the job: use a node count that gives a multiple of {stages} GPUs, or change pipeline.stages"]
    return []


def _check_parallel(cfg, model_cfg: dict, num_gpus: int, rep: _Report) -> None:
    """Expert, context and pipeline parallelism: the combinations the training job would refuse at model load, refused here before the job waits in the queue."""
    d = cfg.training.distributed
    ep = int(getattr(d, "expert_parallel", 1) or 1)
    cp = int(getattr(d, "context_parallel", 1) or 1)
    text = model_cfg.get("text_config") or model_cfg
    experts = int(text.get("num_experts") or text.get("num_local_experts") or text.get("n_routed_experts") or 0)
    multimodal = any(model_cfg.get(k) is not None for k in ("vision_config", "audio_config", "thinker_config"))
    strategy = d.strategy.lower()
    problems = []
    if ep > 1:
        problems += _expert_parallel_problems(cfg, ep, experts, strategy, num_gpus)
    if cp > 1:
        problems += _context_parallel_problems(cfg, cp, experts, multimodal, strategy, num_gpus)
    if strategy == "pipeline":
        problems += _pipeline_problems(d, num_gpus)
    for problem in problems:
        rep.add("FAIL", "parallelism", problem)
    if (ep > 1 or cp > 1 or strategy == "pipeline") and not problems:
        rep.add("PASS", "parallelism", (f"expert_parallel={ep} " if ep > 1 else "") + (f"context_parallel={cp} " if cp > 1 else "") + ("pipeline" if strategy == "pipeline" else ""))


def _checkpoint_bytes(model_folder: str) -> int:
    """Size of the stored weights: from the safetensors index if there is one, else the file sizes."""
    index = os.path.join(model_folder, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return int(json.load(f).get("metadata", {}).get("total_size", 0))
    return sum(os.path.getsize(p) for p in glob.glob(os.path.join(model_folder, "*.safetensors")))


def _mlp_sizes(model_cfg: dict, hidden: int) -> tuple:
    """(width of the MLP the token passes through, extra bytes-per-token factor for expert dispatch)."""
    top_k = int(model_cfg.get("num_experts_per_tok", 0) or 0)
    moe_inter = int(model_cfg.get("moe_intermediate_size", 0) or 0)
    inter = int(model_cfg.get("intermediate_size", 0) or 0)
    if top_k and moe_inter:
        return top_k * moe_inter, 2 * top_k * hidden
    if top_k:  # Mixtral-style: intermediate_size is per expert
        return top_k * inter, 2 * top_k * hidden
    return inter, 0


class _MemoryModel:
    """Everything needed to estimate one GPU's memory use, worked out once from the config."""

    def __init__(self, cfg, model_cfg: dict, stored_bytes: int):
        if isinstance(model_cfg.get("text_config"), dict):     # a multimodal model keeps the language model's sizes here
            model_cfg = {**model_cfg, **model_cfg["text_config"]}
        dist = cfg.training.distributed
        self.strategy = dist.strategy.lower()
        self.fsdp = dist.fsdp
        self.stages = int(getattr(getattr(dist, "pipeline", None), "stages", 1) or 1)

        stored_elem = _DTYPE_BYTES.get(str(model_cfg.get("torch_dtype", "bfloat16")), 2)
        train_elem = _DTYPE_BYTES.get(str(dist.fsdp.param_dtype), 2)
        self.weights = stored_bytes / stored_elem * train_elem

        hidden = int(model_cfg.get("hidden_size", 0))
        self.layers = max(1, int(model_cfg.get("num_hidden_layers", 1)))
        vocab = int(model_cfg.get("vocab_size", 0))
        seq = int(cfg.data.seq_len)
        batch = int(cfg.training.batch_size)
        mlp_width, dispatch = _mlp_sizes(model_cfg, hidden)

        tied = 1 if model_cfg.get("tie_word_embeddings") else 2
        self.embed = vocab * hidden * train_elem * tied
        self.qlora = str(getattr(cfg.model, "quantization", "none") or "none").lower() == "qlora"
        if self.qlora:  # NF4: 0.5 byte/param + double-quantised scales; embeddings and lm_head stay in bf16
            self.weights = (self.weights - self.embed) * (0.516 / train_elem) + self.embed
        self.layer_unit = max(0.0, (self.weights - self.embed) / self.layers)  # one decoder layer's weights

        self.activations_checkpointed = self.layers * batch * seq * hidden * train_elem
        self.activations_one_layer = batch * seq * train_elem * (12 * hidden + 3 * mlp_width + dispatch)
        self.logits = 0 if cfg.model.use_liger_kernel else batch * seq * vocab * 4
        self.overhead = 3.5 * _GIB  # CUDA context, NCCL buffers, LoRA params + AdamW state
        # Every weight trained: its gradient and Adam state too, cut over the GPUs like the weights under FSDP.
        self.full = not getattr(getattr(cfg, "lora", None), "enabled", True) and not self.qlora
        self.state = self.weights / train_elem * (_FULL_FT_BYTES - train_elem) if self.full else 0.0

    def per_gpu(self, num_gpus: int) -> float:
        """Estimated bytes one GPU needs when the job runs on num_gpus."""
        if self.strategy == "ddp":
            weights_here, state_here = self.weights, self.state
        elif self.strategy == "pipeline":  # each GPU holds one stage; first/last stage also holds embeddings
            weights_here = (self.weights - self.embed) / self.stages + self.embed
            state_here = self.state / self.stages
        else:
            gathered = 2 * self.layer_unit  # current layer + prefetched/next
            root = self.embed if not self.fsdp.root_reshard_after_forward else 0
            weights_here = self.weights / num_gpus + gathered + root
            state_here = self.state / num_gpus
        # Same order of addition as always, so the printed numbers never change in the last digit.
        need = (weights_here + self.activations_checkpointed + self.activations_one_layer
                + self.logits + self.overhead)
        return need + state_here if state_here else need


def _report_min_gpus(model: _MemoryModel, budget: float, rep: _Report) -> None:
    """Say how few GPUs the job needs, in the words that fit the strategy."""
    if model.strategy == "ddp":
        fits = model.per_gpu(1) <= budget
        rep.add("PASS" if fits else "FAIL", "min GPUs (DDP)",
                "any count (full replica fits)" if fits
                else "full replica does not fit one GPU; use " + ("LoRA, or strategy: fsdp" if model.full
                                                                    else "model.quantization: qlora or strategy: pipeline"))
    elif model.strategy == "pipeline":
        fits = model.per_gpu(model.stages) <= budget
        rep.add("PASS" if fits else "FAIL", f"pipeline ({model.stages} stages)",
                f"GPU count must be a multiple of {model.stages}")
    else:
        sharded = model.weights + model.state
        fixed = model.per_gpu(1) - sharded
        min_n = math.inf if budget <= fixed else math.ceil(sharded / (budget - fixed))
        rep.add("INFO", "min GPUs (FSDP est.)", "does not fit at any scale" if min_n == math.inf
                else f"{min_n} (round up to a multiple of GPUs/node)")


def _estimate_memory(cfg, model_cfg: dict, args, rep: _Report) -> None:
    stored = _checkpoint_bytes(cfg.model.name)
    if stored <= 0:
        rep.add("WARN", "memory estimate", "could not determine checkpoint size")
        return
    model = _MemoryModel(cfg, model_cfg, stored)
    budget = 0.92 * args.gpu_mem_gb * _GIB
    dtype_name = "4-bit NF4 (QLoRA)" if model.qlora else cfg.training.distributed.fsdp.param_dtype
    rep.add("INFO", "weights", f"{model.weights / 1e9:.1f} GB in {dtype_name} "
            f"({model.layers} layers, ~{model.layer_unit / 1e9:.2f} GB per layer unit)")
    if model.full:
        rep.add("INFO", "full fine-tuning", f"{model.state / 1e9:.1f} GB more for gradients and optimizer state")
    gpu_counts = [args.num_gpus] if args.num_gpus else [8, 16, 32, 64, 128, 256]
    for n in gpu_counts:
        need = model.per_gpu(n)
        status = "PASS" if need <= budget else "FAIL" if args.num_gpus else "INFO"
        rep.add(status, f"est. per-GPU @ {n} GPUs", f"{need / _GIB:.1f} GiB of {args.gpu_mem_gb} GiB")
    _report_min_gpus(model, budget, rep)


def main() -> None:
    p = argparse.ArgumentParser(description="Preflight checks for an ExaAI training config")
    p.add_argument("--config", required=True, help="the recipe to check")
    p.add_argument("--num-gpus", type=int, default=0, help="planned GPU count (default: show a table)")
    p.add_argument("--gpu-mem-gb", type=float, default=None, help="per-GPU memory in GB (default: gpu_mem_gb of the cluster profile, else 80)")
    args = p.parse_args()
    if args.gpu_mem_gb is None:
        try:
            from bhaskera.launcher import cluster_profile
            args.gpu_mem_gb = cluster_profile.current().gpu_mem_gb or 80.0
        except Exception:
            args.gpu_mem_gb = 80.0

    from bhaskera.config import load_config_checked

    cfg, ignored = load_config_checked(args.config)
    rep = _Report()
    print(f"Preflight: {args.config}", flush=True)
    for text in ignored:                       # typos and options that do not exist would otherwise pass silently
        rep.add("WARN", "recipe option", text)
    if getattr(cfg.model, "trust_remote_code", False):
        rep.add("WARN", "trust_remote_code", "the model folder's own Python files will run with your rights: use only "
                "models you trust, from a folder nobody else can write to")
    if str(getattr(cfg.monitoring, "dashboard_host", "127.0.0.1")) not in ("127.0.0.1", "localhost", "::1"):
        rep.add("WARN", "dashboard_host", "the Ray Dashboard listens on all interfaces; anyone who can reach the node can "
                "submit jobs through it")
    model_cfg = _check_model(cfg, rep)
    _check_tokenizer(cfg, rep)
    _check_kernels(cfg, rep)
    _check_caches(cfg, rep)
    if model_cfg is not None:
        _check_config(cfg, model_cfg, rep)
        _check_parallel(cfg, model_cfg, args.num_gpus, rep)
        _estimate_memory(cfg, model_cfg, args, rep)
    print("RESULT:", "FAIL" if rep.failed else "OK", flush=True)
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
