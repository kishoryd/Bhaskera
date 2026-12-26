"""
bhaskera.models.loader
======================
Load an HF `AutoModelForCausalLM`, or `AutoModelForImageTextToText` for image-text models
(or a registered custom loader), run
introspection, and optionally attach LoRA.


"""
from __future__ import annotations

import logging
import os
from typing import Callable, Optional, Tuple

import torch
from transformers import AutoConfig

from bhaskera.introspect import ModelProfile, introspect_model
from bhaskera.models.quantization import build_quantization_config, param_numel
from bhaskera.models.multimodal import (encoder_param_counts, find_encoders, freeze_encoders, model_class_and_config,
                                        resolve_kind, strip_undeclared_output_keys, add_mm_token_type_ids,
                                        patch_conv3d_as_linear)

logger = logging.getLogger(__name__)

_DTYPE_MAP = {
    "float32":  torch.float32,
    "float16":  torch.float16,
    "bfloat16": torch.bfloat16,
}

_CUSTOM_REGISTRY: dict[str, Callable] = {}


def register_model(name: str):
    """Register a custom non-HF model loader under `name`."""
    def _wrap(fn: Callable):
        _CUSTOM_REGISTRY[name] = fn
        return fn
    return _wrap


def _maybe_apply_liger_kernel(model: torch.nn.Module, cfg) -> bool:
    """
    Apply Liger Kernel's Triton-fused RMSNorm / RoPE / SwiGLU / CrossEntropy
    kernels to an already-instantiated model.

    This is the generalized integration path: `_apply_liger_kernel_to_instance`
    dispatches on `model.config.model_type`, so it transparently supports every
    architecture Liger ships (Llama, Mistral, Mixtral, Qwen2/2.5/3, Gemma 1/2/3,
    Phi3, Granite, Olmo2, and more), and is a safe no-op for anything else.
    Compatible with FSDP2, DDP, gradient checkpointing, and flash-attn.

    Returns True iff kernels were actually applied. Never raises — a missing
    package, unsupported architecture, or internal Liger error is downgraded
    to a warning so training continues on the vanilla HF implementation.
    """
    if not getattr(cfg.model, "use_liger_kernel", True):
        logger.info("Liger Kernel disabled via config (model.use_liger_kernel=false).")
        return False

    try:
        from liger_kernel.transformers import _apply_liger_kernel_to_instance
    except ImportError:
        logger.warning(
            "liger-kernel is not installed — falling back to the standard "
            "HuggingFace kernels. Install with `pip install liger-kernel` "
            "(or re-run setup.sh) to enable Triton-fused RMSNorm/RoPE/SwiGLU/"
            "CrossEntropy and unlock ~20% throughput / ~60% memory savings."
        )
        return False

    model_type = getattr(getattr(model, "config", None), "model_type", "") or "<unknown>"
    kwargs = {}
    if _expert_parallel(cfg):
        # Liger's fused MoE kernel crashes (CUDA illegal memory access) on the experts that expert parallelism
        # leaves on each GPU, so those stay on transformers' own kernel; Liger's other kernels are kept.
        kwargs["swiglu"] = False
        logger.info("Liger Kernel: its fused MoE kernel stays off with expert parallelism (transformers' own is used).")
    try:
        _apply_liger_kernel_to_instance(model=model, **kwargs)
    except Exception as e:
        # Liger raises for model types it doesn't patch. This is expected for
        # custom / research architectures and must NOT abort training.
        logger.warning(
            f"Liger Kernel could not patch model_type={model_type!r} "
            f"({type(e).__name__}: {e}). Continuing with standard HF kernels."
        )
        return False

    logger.info(f"Liger Kernel applied (model_type={model_type}).")
    return True


def _warn_if_dequantizing(name: str, model_config, rank: int) -> None:
    """
    Loud warning when a quantized checkpoint is about to be silently
    dequantized to bf16 at load time, which multiplies host RAM by ~4x.

    Found the hard way on gpt-oss-120b: its checkpoint is MXFP4 (4-bit,
    183GB on disk), but transformers logs
        "MXFP4 quantization requires Triton and kernels installed:
         CUDA requires Triton >= 3.4.0 ... we will default to
         dequantizing the model to bf16"
    and proceeds. 120B params in bf16 is ~240GB of ANONYMOUS host memory
    per loading worker -- unsurvivable on a 192GB node, and the cause of
    the worker kills previously filed as a generic MoE host-RAM OOM
    (measured: one RayTrainWorker at 159.13GB, 158.64GB of it anonymous,
    killed at checkpoint shard 8/15). It is not visible in mmap-based
    loads, where weights stay file-backed and cost almost nothing.
    """
    quant = getattr(model_config, "quantization_config", None)
    if not quant:
        return
    method = (
        quant.get("quant_method") if isinstance(quant, dict)
        else getattr(quant, "quant_method", None)
    )
    if str(method).lower() != "mxfp4":
        return

    try:
        import triton
        triton_ver = tuple(int(x) for x in triton.__version__.split(".")[:2])
    except Exception:
        triton_ver = (0, 0)
    try:
        import kernels  # noqa: F401
        have_kernels = True
    except ImportError:
        have_kernels = False

    if triton_ver >= (3, 4) and have_kernels:
        return  # stays quantized, nothing to warn about

    n_params = getattr(model_config, "num_parameters", None)
    est = f"~{n_params * 2 / 1e9:.0f}GB" if n_params else "roughly 2 bytes/param"
    if rank == 0:
        logger.warning(
            f"{name} is an MXFP4 checkpoint, but transformers will DEQUANTIZE "
            f"it to bf16 at load: triton={'.'.join(map(str, triton_ver))} "
            f"(needs >=3.4.0), kernels={'present' if have_kernels else 'MISSING'}. "
            f"That materializes the full model as anonymous host RAM ({est}), "
            "per loading worker, before FSDP shards anything. On a 192GB node "
            "this OOM-kills the worker partway through loading. Either install "
            "triton>=3.4.0 plus the `kernels` package so it stays 4-bit, or "
            "schedule this model onto the cluster's large-memory (768GB) nodes."
        )


def _checkpoint_dtype(model_config) -> torch.dtype:
    """The dtype a checkpoint was saved in, as its config records it (float32 when it records none), which is what
    `dtype: auto` loads."""
    saved = getattr(model_config, "dtype", None) or getattr(model_config, "torch_dtype", None)
    if isinstance(saved, str):
        saved = getattr(torch, saved, None)
    return saved if isinstance(saved, torch.dtype) else torch.float32


def _build_empty_model(model_config, kwargs: dict, auto_cls=None):
    """Architecture only (meta device, no weights), with the same tied-embedding structure as rank 0's
    real model.

    Some models (custom-code ones such as Param2-17B, and small ones such as Qwen3-VL-2B) come out of
    `from_config` with separate input and output embeddings although the config ties them, so this rank
    would hold one more parameter than rank 0 (which loaded real weights and tied them). The ranks then
    disagree on the model structure and the weight broadcast at start-up never completes.
    """
    from accelerate import init_empty_weights
    if auto_cls is None:
        from transformers import AutoModelForCausalLM as auto_cls
    with init_empty_weights():
        if hasattr(auto_cls, "from_config"):
            model = auto_cls.from_config(model_config, **kwargs)
        else:   # concrete classes (the Omni thinker) have only _from_config, which rejects trust_remote_code
            model = auto_cls._from_config(model_config, **{k: v for k, v in kwargs.items() if k != "trust_remote_code"})
    # outside the context: inside it, accelerate re-wraps every assigned parameter, which breaks the tie.
    # tie_weights() follows the config, so an untied model stays untied.
    model.tie_weights()
    _keep_in_fp32_on_meta(model, kwargs.get("torch_dtype"))
    return model


def _keep_in_fp32_on_meta(model, dtype) -> int:
    """from_pretrained keeps the tensors a model lists in _keep_in_fp32_modules(_strict) in fp32 (Sarvam-30B: the
    router weight and its score bias); from_config does not. Apply the same rule to the empty model, so its tensors
    have the dtypes rank 0's real build has."""
    if not isinstance(dtype, torch.dtype) or not hasattr(model, "_get_dtype_plan"):
        return 0
    try:
        plan = model._get_dtype_plan(dtype)
        if not plan:
            return 0
        from transformers.core_model_loading import build_glob_alternation
        alt, by_group, _ = build_glob_alternation(list(plan.keys()))
    except Exception as e:
        logger.debug(f"keep_in_fp32 not applied to the meta build: {e}")
        return 0
    n = 0
    for mname, mod in model.named_modules():
        for store in (mod._parameters, mod._buffers):
            for k, t in list(store.items()):
                if t is None or not t.is_floating_point():
                    continue
                m = alt.search(f"{mname}.{k}" if mname else k)
                if m is None:
                    continue
                want = plan[by_group[m.lastgroup]]
                if t.dtype == want:
                    continue
                new = torch.empty(t.shape, dtype=want, device=t.device)
                store[k] = torch.nn.Parameter(new, requires_grad=t.requires_grad) if isinstance(t, torch.nn.Parameter) else new
                n += 1
    if n:
        logger.info(f"meta build: {n} tensor(s) kept in fp32 as the model asks (_keep_in_fp32_modules)")
    return n


def _cgroup_headroom(cgroup_file: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> float:
    """Bytes this process may still allocate under its memory cgroups (Slurm's job limit), the tightest level up to
    the root; infinity when there is no limit or it cannot be read. cgroup v2 (memory.max / memory.current) and v1
    (memory.limit_in_bytes / memory.usage_in_bytes)."""
    best = float("inf")
    try:
        with open(cgroup_file) as f:
            lines = [l.rstrip("\n").split(":", 2) for l in f if l.count(":") >= 2]
    except OSError:
        return best
    for _, ctrl, path in lines:
        if ctrl == "":
            base, lim_name, use_name = root, "memory.max", "memory.current"
        elif "memory" in ctrl.split(","):
            base, lim_name, use_name = os.path.join(root, "memory"), "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        d = os.path.normpath(base + path)
        while d.startswith(base):
            try:
                with open(os.path.join(d, lim_name)) as f:
                    lim = f.read().strip()
                with open(os.path.join(d, use_name)) as f:
                    use = float(f.read().strip())
                if lim != "max" and float(lim) < 2 ** 60:
                    best = min(best, float(lim) - use)
            except (OSError, ValueError):
                pass
            if d == base:
                break
            d = os.path.dirname(d)
    return best


def _host_mem_available() -> float:
    """Host memory this process can still use, in bytes: MemAvailable from /proc/meminfo, capped by the job's memory
    cgroup. Under Slurm the node can report far more free memory than the job may take (757 GB free against a
    180 GB job limit on one cluster). Infinity when neither can be read."""
    avail = float("inf")
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = float(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    return min(avail, _cgroup_headroom())


def _checkpoint_bytes(path: str) -> int:
    """Total size of the safetensors files in a model folder."""
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors"))


def rank0_builds_on_meta(cfg) -> bool:
    """Whether FSDP rank 0 builds an empty (meta) model like every other rank instead of loading the real weights.

    Rank 0 normally loads the whole model on the CPU so it can broadcast what the checkpoint files do not hold. Under
    transformers 5 that copy sits in anonymous host RAM (MoE experts are restacked while loading), and Qwen3-235B-A22B
    (470 GB in bf16) was killed on a 187 GB node. When every rank reads its own shard from the files anyway
    (fsdp.sharded_load), rank 0 needs the real model only for buffers and the new LoRA weights, which it can make
    without it. This is done when the checkpoint is larger than 75% of the free host memory; BHASKERA_RANK0_META=1 or 0
    forces it on or off.
    """
    if cfg.training.distributed.strategy.lower() != "fsdp" or getattr(cfg.model, "trust_remote_code", False):
        return False
    if cfg.lora.enabled and getattr(cfg.lora, "include_experts", False):
        return False
    from bhaskera.distributed.fsdp import sharded_load_dir
    d = sharded_load_dir(cfg)
    if d is None:
        return False
    force = os.environ.get("BHASKERA_RANK0_META")
    if force in ("0", "1"):
        return force == "1"
    return _checkpoint_bytes(d) > 0.75 * _host_mem_available()


def _materialize_lora_on_cpu(model) -> None:
    """Give a meta-built model real, freshly initialised LoRA weights on the CPU (PEFT's own initialisation)."""
    for m in model.modules():
        if hasattr(m, "reset_lora_parameters") and hasattr(m, "lora_A"):
            for name in list(m.lora_A.keys()):
                for d in (m.lora_A, m.lora_B):
                    d[name].to_empty(device="cpu")
                m.reset_lora_parameters(name, True)
    left = [n for n, p in model.named_parameters() if p.is_meta and p.requires_grad]
    if left:
        raise RuntimeError(f"{len(left)} trainable tensors have no value on rank 0, e.g. {left[:3]}. "
                           "Set BHASKERA_RANK0_META=0 to load the full model on rank 0 instead.")


def _check_expert_parallel(cfg) -> None:
    """Refuse what expert parallelism cannot do, before the model is loaded."""
    d = cfg.training.distributed
    if d.strategy.lower() != "ddp":
        raise ValueError("expert_parallel works with strategy: ddp")
    if str(getattr(cfg.model, "quantization", "none") or "none").lower() != "none":
        raise ValueError("expert_parallel needs the experts in 16-bit: it cannot be combined with QLoRA")
    if not cfg.lora.enabled or getattr(cfg.lora, "include_experts", False):
        raise ValueError("expert_parallel keeps the experts frozen: it needs lora.enabled and lora.include_experts: false")
    if int(getattr(d, "context_parallel", 1) or 1) > 1:
        raise ValueError("expert_parallel and context_parallel cannot be used together yet")


def _share_experts(model, cfg) -> None:
    """Expert parallelism: keep this rank's slice of every MoE layer's frozen experts (see distributed/expert_parallel.py)."""
    import torch.distributed as dist
    from bhaskera.distributed.expert_parallel import apply_expert_parallel, make_ep_group
    _check_expert_parallel(cfg)
    d = cfg.training.distributed
    ep = make_ep_group(d.expert_parallel)
    n = apply_expert_parallel(model, ep, getattr(d.pipeline, "moe_experts", "auto"))
    if (not dist.is_initialized()) or dist.get_rank() == 0:
        logger.info(f"expert parallelism: experts of {n} MoE layers shared out over groups of {ep.size} GPUs")


def _load_kwargs(cfg) -> tuple[dict, str]:
    """The keyword arguments for from_pretrained, and the dtype the recipe asked for ("auto" or a name)."""
    raw_dtype = getattr(cfg.model, "dtype", "bfloat16")
    load_dtype: "str | torch.dtype" = "auto" if raw_dtype == "auto" else _DTYPE_MAP.get(raw_dtype, torch.bfloat16)
    kwargs: dict = dict(
        low_cpu_mem_usage=True,
        trust_remote_code=getattr(cfg.model, "trust_remote_code", False),
        torch_dtype=load_dtype,
    )
    if cfg.model.attn_impl:
        kwargs["attn_implementation"] = cfg.model.attn_impl
    return kwargs, raw_dtype


def _transformers_major() -> int:
    import transformers
    try:
        return int(transformers.__version__.split(".")[0])
    except ValueError:
        return 0


def _expert_parallel(cfg) -> bool:
    return int(getattr(cfg.training.distributed, "expert_parallel", 1) or 1) > 1


def _ep_checkpoint_dir(cfg, model_kind: str, trust_remote_code: bool) -> Optional[str]:
    """The safetensors folder an expert-parallel rank can read its own experts from, or None for the old way (the
    whole model on the CPU first). Text models in transformers' own code only; BHASKERA_EP_STREAMED_LOAD=0 turns it off."""
    if not _expert_parallel(cfg) or os.environ.get("BHASKERA_EP_STREAMED_LOAD", "1") == "0":
        return None
    d = cfg.model.name
    if trust_remote_code or model_kind == "multimodal" or not d or not os.path.isdir(d):
        return None
    if not any(os.path.exists(os.path.join(d, f)) for f in ("model.safetensors.index.json", "model.safetensors")):
        return None
    return d


def _load_weights(cfg, device: torch.device, rank: int, kwargs: dict, meta_build: bool):
    """Load the model; returns (model, model_config, share_experts). A registered custom loader has no model_config."""
    name = cfg.model.name
    if name in _CUSTOM_REGISTRY:
        return _CUSTOM_REGISTRY[name](cfg, device), None, False

    trust_remote_code = kwargs["trust_remote_code"]
    from .remote_compat import honour_legacy_flags, restore_removed_helpers
    if trust_remote_code:
        restore_removed_helpers()            # helpers transformers 5 removed that 4.x-era model code imports
    model_config = AutoConfig.from_pretrained(name, trust_remote_code=trust_remote_code)
    honour_legacy_flags(model_config, trust_remote_code)
    _warn_if_dequantizing(name, model_config, rank)
    # Text-only models load through AutoModelForCausalLM; image-text models (Qwen3-VL and similar, which have a
    # vision_config) through the image-text class.
    model_kind = resolve_kind(getattr(cfg.model, "kind", "auto"), model_config)
    auto_cls, build_config = model_class_and_config(model_kind, model_config)
    if rank == 0:
        logger.info(f"Model kind: {model_kind} ({auto_cls.__name__})")
    # max_position_embeddings and output_router_logits are deliberately not set here: the tokenizer truncates to
    # seq_len, and the training loop asks for router logits per forward when the MoE aux loss needs them.
    ep_dir = None if meta_build else _ep_checkpoint_dir(cfg, model_kind, trust_remote_code)
    model = None
    if meta_build or ep_dir:
        # Same arguments as rank 0's from_pretrained, so the module trees match for fully_shard.
        meta_kwargs = {k: v for k, v in kwargs.items() if k != "low_cpu_mem_usage"}
        if meta_kwargs["torch_dtype"] == "auto":   # from_pretrained reads the checkpoint's dtype; an empty model needs it spelled out
            meta_kwargs["torch_dtype"] = _checkpoint_dtype(build_config)
        model = _build_empty_model(build_config, meta_kwargs, auto_cls)
        if ep_dir:
            # Expert parallelism: build empty, share the experts out, then read this rank's part from the files
            # (build_model). Only when the files hold every tensor in a layout the reader knows.
            from bhaskera.distributed.expert_parallel import missing_from_checkpoint
            left = missing_from_checkpoint(model, ep_dir)
            if left:
                if rank == 0:
                    logger.warning(f"expert parallelism: {len(left)} tensors are not in the checkpoint in a known layout "
                                   f"(e.g. {left[:2]}); loading the whole model on the CPU first instead")
                model, ep_dir = None, None
            else:
                from .compat import grouped_mm_bf16_only
                grouped_mm_bf16_only()
                model._bk_ep_ckpt = ep_dir
                if rank == 0:
                    logger.info("expert parallelism: every GPU reads only its own experts from the checkpoint files")
    if model is None:
        quant_cfg = build_quantization_config(cfg)   # raises under FSDP
        if quant_cfg is not None:
            # Quantize shard by shard straight onto this rank's GPU. Loading to CPU first (the bf16 DDP path) would
            # need the whole bf16 model in host RAM per rank: ~141 GB for a 70B model, two ranks per node.
            kwargs["quantization_config"] = quant_cfg
            kwargs["device_map"] = {"": device}
        elif device.type == "cuda" and not _expert_parallel(cfg) and _transformers_major() >= 5:
            # Load straight to this rank's GPU: transformers 5 converts MoE checkpoints in host RAM otherwise.
            kwargs["device_map"] = {"": device}
        from .compat import grouped_mm_bf16_only
        grouped_mm_bf16_only()              # torch < 2.9 on Hopper: grouped GEMM is bf16 only
        model = auto_cls.from_pretrained(name, config=build_config, **kwargs)
        if quant_cfg is not None and rank == 0:
            from bhaskera.models.quantization import unquantized_expert_bytes
            left = unquantized_expert_bytes(model)
            if left:
                logger.warning(f"QLoRA: {left / 2**30:.1f} GiB of MoE expert weights stay in bf16 per GPU. This "
                               "transformers version stores the experts as stacked tensors, which bitsandbytes does "
                               "not quantize, so QLoRA saves little memory on this model.")
        if trust_remote_code:
            from .remote_compat import restore_nonpersistent_buffers
            restore_nonpersistent_buffers(model)
    share_experts = int(getattr(cfg.training.distributed, "expert_parallel", 1) or 1) > 1
    if device.type != "cpu" and "quantization_config" not in kwargs and not share_experts:
        model = model.to(device)
    return model, model_config, share_experts


def _train_encoders_alongside_lora(model, cfg) -> None:
    """get_peft_model freezes every parameter outside the adapters, including encoders that freeze_encoders left
    trainable (freeze_encoders: [] would silently train nothing but the LoRA weights). Give those encoders their
    gradients back."""
    frozen = set(getattr(cfg.model, "freeze_encoders", ["all"]) or [])
    if "all" in frozen:
        return
    for enc in find_encoders(model):
        if enc.modality not in frozen:
            for p in enc.tower.parameters():
                p.requires_grad_(True)
            logger.info(f"Encoder {enc.modality} trainable alongside LoRA "
                        f"({sum(p.numel() for p in enc.tower.parameters()):,} parameters)")


def build_model(
    cfg, device: torch.device, rank: int = 0
) -> Tuple[torch.nn.Module, ModelProfile]:
    """Load the model, introspect it, and apply LoRA when the recipe asks for it.

    For FSDP2 pass device=cpu: the wrap step shards the model and moves the pieces to the GPUs. For DDP pass the
    target CUDA device.

    `rank` is the global torch.distributed rank, not local_rank. It matters only under FSDP: every non-zero rank
    builds the model on the `meta` device (the architecture, with no weights and no host RAM), while rank 0 loads the
    real weights. wrap_fsdp2() shards every rank's model the same way and then broadcasts rank 0's values into the
    other ranks' shards. This saves about 6.5 GB of host RAM per 2-GPU node on Qwen3-30B-A3B. It is not what causes the
    very large MoE out-of-memory failures: see _warn_if_dequantizing(), since a checkpoint dequantized from MXFP4 to
    bf16 sits entirely in anonymous RAM.
    """
    name = cfg.model.name
    if int(getattr(cfg.training.distributed, "expert_parallel", 1) or 1) > 1:
        _check_expert_parallel(cfg)
    if getattr(cfg.model, "trust_remote_code", False):
        from .compat import patch_transformers_for_remote_code
        patch_transformers_for_remote_code()
    rank0_meta = rank == 0 and rank0_builds_on_meta(cfg)
    if rank0_meta:
        logger.info("FSDP: rank 0 builds an empty model too; every rank reads its own shard from the checkpoint files")
    meta_build = cfg.training.distributed.strategy.lower() == "fsdp" and (rank != 0 or rank0_meta)

    kwargs, raw_dtype = _load_kwargs(cfg)
    model, model_config, share_experts = _load_weights(cfg, device, rank, kwargs, meta_build)
    custom = name in _CUSTOM_REGISTRY

    # Multimodal MoE outputs can carry keys their output class does not declare (router_logits),
    # which breaks FSDP2's post-forward hook; see strip_undeclared_output_keys.
    if not custom and resolve_kind(getattr(cfg.model, "kind", "auto"), model_config) == "multimodal":
        strip_undeclared_output_keys(model)
        add_mm_token_type_ids(model)        # transformers 5 needs it for the multimodal RoPE
        patch_conv3d_as_linear(model)       # torch >= 2.9 with cuDNN < 9.15: Conv3d is very slow

    # Introspect: layer classes are never hardcoded.
    profile = introspect_model(model)
    if profile.router_module_names and not custom:
        from .moe_precision import fp32_routers, restore_router_buffers
        restore_router_buffers(model, name, profile.router_module_names)
        if str(getattr(getattr(cfg, "moe", None), "router_dtype", "auto")).lower() == "float32":
            fp32_routers(model, profile.router_module_names)
    if raw_dtype != "auto":
        profile.model_dtype = _DTYPE_MAP.get(raw_dtype, torch.bfloat16)
    if not custom and share_experts and not meta_build:
        # Expert parallelism: the model is still on the CPU. Keep this rank's slice of every MoE layer's experts (the profile above was read from the
        # full model), then move only that to the GPU.
        _share_experts(model, cfg)
        ep_dir = getattr(model, "_bk_ep_ckpt", None)
        if ep_dir:
            from bhaskera.distributed.expert_parallel import fill_from_checkpoint
            fill_from_checkpoint(model, ep_dir, device)
        elif device.type != "cpu":
            model = model.to(device)

    param_count = sum(param_numel(p) for p in model.parameters())
    logger.info(
        f"Loaded {name} | params={param_count:,} | "
        f"dtype={profile.model_dtype} | moe={profile.is_moe}"
    )

    if profile.is_multimodal:
        freeze_encoders(model, getattr(cfg.model, "freeze_encoders", ["all"]))
        for modality, (total, trainable) in encoder_param_counts(model).items():
            logger.info(f"Encoder {modality}: {total:,} parameters, "
                        f"{'frozen' if trainable == 0 else f'{trainable:,} trainable'}")

    # Liger patching comes before LoRA (PEFT then wraps the fused modules; adapters attach to Linear children, which
    # Liger leaves alone) and before the FSDP wrap (so sharding sees the final module classes).
    if not _maybe_apply_liger_kernel(model, cfg) and not custom:
        from .fused_ce import maybe_enable_fused_ce
        profile.fused_ce = maybe_enable_fused_ce(model, cfg)

    if cfg.lora.enabled:
        from .lora import apply_lora
        if meta_build:
            # LoRA weights on meta too; rank 0's values are broadcast after wrap_fsdp2().
            from accelerate import init_empty_weights
            with init_empty_weights():
                model = apply_lora(model, cfg, profile)
            if rank0_meta:
                _materialize_lora_on_cpu(model)   # rank 0's adapter values are broadcast to every rank
        else:
            model = apply_lora(model, cfg, profile)
        if profile.is_multimodal:
            _train_encoders_alongside_lora(model, cfg)

    if profile.is_moe and not custom and not share_experts and cfg.training.distributed.strategy.lower() in ("ddp", "fsdp", "hsdp"):
        from bhaskera.distributed.moe_experts import stack_experts_for_training
        from bhaskera.distributed.fsdp import sharded_load_dir
        # FSDP2 reads each rank's experts from the checkpoint files, so the stack is left empty here: stacking rank 0's
        # full copy in host RAM ran a 2-GPU Qwen3-30B-A3B job out of memory (job 171453).
        lazy = cfg.training.distributed.strategy.lower() in ("fsdp", "hsdp") and sharded_load_dir(cfg) is not None
        stack_experts_for_training(model, cfg, profile, rank=rank, meta=meta_build, lazy=lazy)

    n_train = sum(param_numel(p) for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters after setup: {n_train:,}")
    return model, profile
