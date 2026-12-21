"""
ExaAI config — single source of truth.


"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Union

import json
import os

import yaml


# Sub-configs

@dataclass
class ModelConfig:
    name: str = "tiiuae/falcon-7b"    # Hugging Face model: a folder on disk, or a repo id that submit.sh downloads first
    dtype: str = "bfloat16"    # weights' dtype: bfloat16 (default), float16 or float32
    attn_impl: Optional[str] = None    # attention kernel: flash_attention_2, sdpa or eager (None: the model's default)
    trust_remote_code: bool = False    # allow a model's own Python code from its folder (needed by some models)
    use_liger_kernel: bool = True    # fused Liger kernels for RMSNorm, RoPE, SwiGLU and the loss (text models; needs a C compiler on the node)
    fused_linear_ce: bool = True    # where Liger is not applied: the LM head computes the loss in chunks, never the full [tokens, vocab] logits
    # "qlora": load the frozen base in 4-bit NF4 (bitsandbytes), DDP only.
    # See models/quantization.py.
    quantization: str = "none"
    # "causal_lm" | "multimodal" | "auto". auto picks multimodal when the model config declares
    # an encoder (vision_config, audio_config: Qwen3-VL, Qwen2.5-Omni and similar).
    # "image_text" is accepted as an alias of multimodal. See models/multimodal.py.
    # "image_classifier" (alias vit): a Hugging Face image classifier (ViT, DeiT, DINOv2...) trained on labelled
    # pictures by trainer/vision_loop.py.
    kind: str = "auto"
    # Multimodal models: encoders kept frozen (no gradients, no optimizer state): a list of
    # vision / audio, or ["all"]. With LoRA an encoder is frozen anyway unless it is in lora.encoders.
    freeze_encoders: list[str] = field(default_factory=lambda: ["all"])


@dataclass
class LoraConfig:
    enabled: bool = False    # train a LoRA adapter instead of every weight
    r: int = 16    # adapter rank
    alpha: int = 32    # adapter scale (the update is multiplied by alpha / r)
    dropout: float = 0.05    # dropout on the adapter input
    target_modules: list[str] = field(default_factory=lambda: ["auto"])    # layers that get adapters: [auto] (attention and MLP projections found from the model) or names such as q_proj, v_proj
    include_experts: bool = False    # mixture-of-experts models: also put adapters on the expert layers
    freeze_router: bool = True    # mixture-of-experts models: keep the router frozen
    modules_to_save: list[str] = field(default_factory=list)    # layers trained in full next to the adapter (for example embed_tokens, lm_head)
    # Multimodal models: encoders that also get adapters, e.g. [vision] (default []: language model only).
    encoders: list[str] = field(default_factory=list)


@dataclass
class MoEConfig:
    aux_loss_weight: float = 0.01    # weight of the load-balancing loss that keeps the experts evenly used
    router_z_loss_weight: float = 0.001    # weight of the router z-loss (keeps router logits small)
    freeze_router: bool = True    # keep the router frozen in full fine-tuning
    log_expert_utilization: bool = True    # log how many tokens each expert receives
    log_every_n_steps: int = 10    # steps between expert-use logs
    expert_backend: str = "auto"    # auto: frozen experts (LoRA) stored stacked, one host sync per MoE layer; native: the model's own per-expert loop
    router_dtype: str = "auto"    # float32: router logits computed in fp32 (nn.Linear routers), so near-tied expert choices are not decided by bf16 rounding; auto: the model's own precision


@dataclass
class TurboQuantConfig:
    enabled: bool = False    # compress the KV cache with TurboQuant
    key_bits: int = 4    # bits per key value
    value_bits: int = 2    # bits per value entry
    residual_window: int = 128    # newest tokens kept uncompressed
    protected_layers: int = 2    # first and last layers kept uncompressed


@dataclass
class SpeculativeConfig:
    enabled: bool = False    # speculative decoding with a small draft model
    draft_model_name: str = ""    # folder of the draft model (same tokenizer as the main model)
    num_draft_tokens: int = 5    # tokens the draft model proposes per step


@dataclass
class InferenceConfig:
    max_new_tokens: int = 512    # longest answer, in tokens
    temperature: float = 1.0    # sampling temperature (higher: more varied answers)
    top_p: float = 0.9    # nucleus sampling: keep the smallest set of tokens whose probability adds up to this
    top_k: int = 50    # sample only among the k likeliest tokens
    do_sample: bool = True    # sample; false gives greedy answers
    batch_size: int = 1    # prompts answered together
    kv_cache: str = "static"    # static, turboquant (compressed, see inference.turboquant) or none
    device: str = "auto"    # auto (a GPU when there is one), cuda or cpu
    torch_compile: bool = False    # compile the model with torch.compile (slow start, faster answers)
    turboquant: TurboQuantConfig = field(default_factory=TurboQuantConfig)
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)


@dataclass
class DataConfig:
    name: str = "ultrachat"    # dataset: local (your files, see train_path), ultrachat, openassistant, or a Hugging Face dataset id
    seq_len: int = 2048    # tokens per training row; longer rows are cut
    num_workers: int = 4    # Ray CPU workers that tokenise the data

    # ── Phase 1: persistent-cache plumbing ─────────────────────────────────
    tokenized_path: Optional[str] = None    # a ready tokenised cache to train on (written by bhaskera-tokenize); skips tokenising
    cache_dir: Optional[str] = None    # where tokenised caches are written (one folder per data + tokenizer + settings)
    overwrite_cache: bool = False    # tokenise again even when a matching cache exists
    tokenize_batch_size: int = 128    # rows tokenised per batch by each worker
    tokenize_compression: str = "snappy"     # snappy | zstd | none
    prefetch_batches: int = 2    # training batches prepared ahead of the GPU
    local_shuffle_buffer_multiplier: int = 10    # shuffle buffer per worker, in batches (batch_size x this, at least 1000 rows)
    pack_sequences: bool = False    # the cache is already packed (fixed length, no padding): an all-ones attention mask is made when it has none
    # Runtime packing of a padded cache (data/packing.py): several examples per
    # seq_len row, boundaries via position_ids. Distinct from pack_sequences
    # above, which only synthesizes masks for caches that are already packed.
    # Train split only; requires model.attn_impl: flash_attention_2.
    runtime_packing: bool = False
    deterministic: bool = False    # same batches on the same GPU every run (Ray preserve_order); a little slower, for comparisons and checks
    packing_window_rows: int = 2048   # rows packed together per Ray Data batch

    # ── Multimodal data (data/multimodal.py) ────────────────────────────────
    # Which kinds of input a row can carry: any of text, image, video, audio (default [text]).
    # With a non-text entry the cache holds the token ids with media placeholders already
    # expanded, plus the file paths; pixels / waveforms are loaded and processed while
    # training. Needs a multimodal model (model.kind multimodal or auto).
    modalities: list[str] = field(default_factory=lambda: ["text"])
    media_root: Optional[str] = None      # prefix for relative image / video / audio paths
    image_root: Optional[str] = None      # older name of media_root (used when media_root is unset)
    # "assistant" (default): loss on assistant turns only; "all": every text token
    # (media placeholders are never trained on).
    loss_on: str = "assistant"
    video_fps: Optional[float] = None     # frames sampled per second (processor default if None)
    video_max_frames: Optional[int] = None    # most frames taken from one clip (processor default if None)
    video_max_pixels: Optional[int] = None    # pixel budget for a whole clip (frames x H x W)
    audio_max_seconds: Optional[float] = None # clips are cut to this length
    image_min_pixels: Optional[int] = None   # per-image resolution bounds (processor default if None)
    image_max_pixels: Optional[int] = None    # largest picture size in pixels; bigger pictures are scaled down (processor default if None)
    image_workers: int = 4                # threads loading media per GPU worker (all modalities)
    image_prefetch_batches: int = 2       # batches of pixels prepared ahead of the GPU

    # ── Phase 2: chat-format / local-files plumbing ────────────────────────
    # Name of a registered format renderer (chatml, alpaca, sharegpt, or
    # whatever you @register_format yourself). When set, TokenizerActor
    # renders each row to a single string before tokenising.
    format: Optional[str] = None
    # Free-form dict passed to the renderer. Hashed into the cache key,
    # so changing it triggers a re-tokenize automatically.
    format_options: dict = field(default_factory=dict)

    # Local data sources (used by the "local" dataset and the tokenize CLI).
    # Each may be a single file, a directory, or a glob pattern.
    path: Optional[str] = None        # single-source shorthand (used as train)
    train_path: Optional[str] = None    # training data: a file, a folder or a glob (hf://owner/dataset downloads one)
    val_path: Optional[str] = None    # validation data, same forms as train_path; used for eval loss
    test_path: Optional[str] = None   # held-out test data, same forms: training never reads it; for a final score (Evaluation)
    # Image classifiers (model.kind: image_classifier): the class names, in label-id order. Read from the training file by the
    # launcher when not given; listing them fixes the order (and so the label ids) across runs.
    class_names: list[str] = field(default_factory=list)

    # Optional pre-tokenized validation set, populated by bhaskera-tokenize
    # when run with --split both. Loaded by the trainer alongside
    # tokenized_path. (Wire this into your training loop where it makes
    # sense — see launcher/train.py.)
    val_tokenized_path: Optional[str] = None

    # ── External / custom pre-tokenized caches ──────────────────────────────
    # For tokenized_path datasets that didn't come from bhaskera-tokenize (e.g.
    # a teammate's own packing script). column_map renames source columns to
    # bhaskera's expected names before use; pack_sequences (see above) tells
    # load_tokenized() it's safe to synthesize an all-ones attention_mask when
    # the cache doesn't have one (only true for fixed-length/packed data with
    # no padding).
    column_map: dict = field(default_factory=dict)


@dataclass
class FSDPConfig:
    sharding_strategy: str = "FULL_SHARD"    # FULL_SHARD (weights split over every GPU) or HYBRID_SHARD (HSDP: split within a group, see hsdp_shard_size)
    transformer_layer_cls: list[str] = field(default_factory=list)    # not used: the blocks to shard are found from the model
    param_dtype: str = "bfloat16"    # dtype of the gathered weights in forward and backward
    reduce_dtype: str = "auto"    # dtype of the gradient reduce (auto: float32 for mixture-of-experts models, else param_dtype)
    buffer_dtype: str = "bfloat16"    # dtype of the model outputs and buffers (auto: param_dtype)
    activation_checkpointing: bool = True    # recompute each block's activations in backward instead of keeping them (less memory, about 30% more compute)
    cpu_offload: bool = False    # keep the weight shards in CPU memory (much slower; for models that do not fit otherwise)
    shard_experts_individually: bool = True    # mixture-of-experts models: each expert is its own shard unit
    # Multimodal models: every encoder block (vision, audio) is its own shard unit, so the
    # tower is gathered one block at a time instead of all at once with the root.
    shard_encoder_blocks: bool = True
    # Activation checkpointing for encoder blocks too (the towers are small; usually off).
    checkpoint_encoders: bool = False

    # ── Forward/backward overlap scheduling ─────────────────────────────────
    # Root params are needed again at the very start of backward, so
    # resharding them right after forward just to re-gather microseconds
    # later is wasted communication — default False.
    root_reshard_after_forward: bool = False
    # Explicit next/previous-layer prefetch hints for a per-layer-wrapped
    # transformer stack (see _apply_prefetch_hints in distributed/fsdp.py).
    # Without these FSDP2 falls back to implicit prefetch heuristics that
    # often fail to overlap a layer's all-gather with the previous layer's
    # compute, leaving every layer blocked on its own gather.
    forward_prefetch: bool = False
    backward_prefetch: bool = False   # prefetch the previous layer's weights in backward (see forward_prefetch)
    # How many layers ahead each layer prefetches (1 = next layer only). Deeper
    # lets a slow all-gather start earlier, at the cost of more gathered layers
    # resident at once.
    prefetch_depth: int = 1
    # Each rank reads its own slice of every weight straight from the checkpoint's
    # safetensors files instead of rank 0 reading everything and broadcasting it
    # (distributed/fsdp.py). Falls back to the broadcast for anything not in the files.
    sharded_load: bool = True
    # Backward all-gather cost (distributed/fsdp.py, Step 2). 0 = off (default,
    # old behaviour). reshard_after_forward_group=K keeps a 1/K weight shard
    # after forward so backward gathers inside blocks of K ranks; K must divide
    # the world size. keep_gathered_layers=N keeps the last N layers whole
    # between forward and backward (no backward gather for them).
    reshard_after_forward_group: int = 0
    keep_gathered_layers: int = 0     # keep the last N layers gathered between forward and backward (0: off)

    # ── HSDP (sharding_strategy: "HYBRID_SHARD") ────────────────────────────
    # GPUs per shard group. Weights are sharded within a group and replicated
    # across groups, so the per-layer all-gathers only span the group while
    # the cross-group traffic is one gradient all-reduce per step (tiny under
    # LoRA, where only adapter params have grads). 0 = one node's worth
    # (LOCAL_WORLD_SIZE). Must divide world_size, and the model's weights /
    # group_size must still leave activation headroom on each GPU.
    hsdp_shard_size: int = 0


@dataclass
class DDPConfig:
    find_unused_parameters: bool = False    # allow parameters that get no gradient in a step (slower; needed by some models)
    gradient_as_bucket_view: bool = True    # gradients share memory with DDP's buckets (saves one gradient copy)
    broadcast_buffers: bool = False    # copy buffers from rank 0 to every GPU at each forward

    # ── DDP-parity additions ───────────────────────────────────────────────
    # Activation checkpointing under DDP. Identical mechanism to FSDP's AC
    # (same activation_ckpt.apply_activation_checkpointing call), but applied
    # to the raw module BEFORE the DDP wrap so DDP's parameter-graph snapshot
    # sees the checkpoint-wrapped modules.
    # Works for both dense (decoder-layer granularity) and MoE
    # (per-expert granularity), driven off the ModelProfile from
    # introspect.py — no hardcoded layer names.
    activation_checkpointing: bool = False

    # DDP static_graph optimisation. When True, DDP caches the autograd
    # reduction order from iteration 1 and reuses it, enabling extra
    # bucketing optimisations. NOTE: mutually exclusive with
    # find_unused_parameters=True (DDP itself enforces this) and with
    # manual grad-sync toggling for grad accumulation. The training loop
    # detects static_graph and falls back to per-micro-step all-reduces.
    static_graph: bool = False


@dataclass
class PipelineConfig:
    """strategy: pipeline. The frozen model is split by layers across `stages` GPUs and
    stays there; only activations cross stages and only LoRA grads cross pipeline copies.
    A step runs `microbatches` micro-batches of training.batch_size sequences through
    each pipeline copy (grad_accum is not used). See distributed/pipeline.py."""
    stages: int = 4    # GPUs per pipeline copy; the layers are split over them
    microbatches: int = 16    # micro-batches per step per pipeline copy
    schedule: str = "1f1b"              # "1f1b" | "gpipe"
    activation_checkpointing: bool = True    # recompute activations in backward (less memory)
    eval_micro_batches: int = 16        # per pipeline copy, per periodic eval (bounds eval time)
    moe_experts: str = "auto"           # frozen-expert compute: auto | loop | bmm | hf (HF's per-expert loop)


@dataclass
class DistributedConfig:
    strategy: str = "fsdp"    # how the GPUs share the work: ddp, fsdp (FSDP2; HSDP with fsdp.sharding_strategy: HYBRID_SHARD) or pipeline
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    ddp: DDPConfig = field(default_factory=DDPConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    # Expert parallelism (strategy: ddp, mixture-of-experts models, LoRA with frozen experts): the experts of every MoE layer are shared out over
    # groups of this many GPUs, so each GPU holds 1/N of them. 1 = off. Must divide the GPUs of the job. See distributed/expert_parallel.py.
    expert_parallel: int = 1
    # Context parallelism (strategy: ddp): one sequence is cut into this many pieces over a group of GPUs, so sequences N times longer fit.
    # 1 = off. Must divide the GPUs of the job. See distributed/context_parallel.py.
    context_parallel: int = 1


@dataclass
class OptimizerConfig:
    backend: str = "default"            # default: fused AdamW | torch: any torch.optim class | plugin: one registered by name
    name: Optional[str] = None          # plugin name (muon, ademamix, adan, lion, galore, or your own)
    class_name: Optional[str] = None    # torch.optim class, e.g. RAdam
    kwargs: dict = field(default_factory=dict)   # passed to the optimizer (betas, eps, weight_decay, lr, ...)


@dataclass
class PluginsConfig:
    optimizers: list = field(default_factory=list)   # modules imported before the optimizer is built


@dataclass
class TrainingConfig:
    batch_size: int = 2    # rows per GPU per micro-step
    grad_accum: int = 4    # micro-steps added up before each optimizer step
    lr: float = 2e-4    # peak learning rate (AdamW)
    weight_decay: float = 0.01    # AdamW weight decay
    max_steps: int = 1000    # optimizer steps to train; the run stops here even inside an epoch
    num_epochs: int = 1    # passes over the training data (max_steps stops it earlier)
    warmup_steps: int = 100    # steps of linear learning-rate warmup
    max_grad_norm: float = 1.0    # gradients are clipped to this norm
    seed: int = 42    # random seed (data order, adapter init, dropout)
    deterministic: bool = False    # deterministic CUDA kernels: repeatable runs, slower
    grad_clip: Optional[float] = 1.0          # Phase 1: used by no_sync loop
    max_grad_skip_steps: int = 100    # steps in a row with a non-finite gradient (skipped) before the run stops with an error
    # Seconds a worker may take from start to its first completed
    # forward+backward (dist init, model load/wrap, first batch). On expiry the
    # worker dumps every thread's stack and exits (utils/watchdog.py), instead
    # of hanging silently -- two runs sat 3.5h/1.4h at 0 steps before this.
    # 0 disables. Raise it for very large models whose load is slow.
    startup_timeout_s: int = 3600
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    # ── Eval / MLPerf-style convergence early-stop ──────────────────────────
    # eval_steps=0 disables periodic eval entirely (default — no behavior
    # change for existing configs). Requires data.val_tokenized_path to be
    # set; a value here with no val cache configured is a no-op.
    eval_steps: int = 0
    eval_batch_size: int = 0                  # 0 -> reuse training batch_size
    eval_max_rows: int = 0                    # cap on validation rows per eval, all ranks together (0 = whole set)
    target_eval_loss: Optional[float] = None  # stop once eval_loss <= this


@dataclass
class CheckpointConfig:
    enabled: bool = True    # save checkpoints
    save_dir: str = "./checkpoints"    # checkpoint folder (the run's name is added as a sub-folder)
    save_interval: int = 1           # epochs between checkpoints (steps for the pipeline strategy)
    save_every_steps: int = 500      # also save every N steps, so a failed job loses at most that much (0: only at the end of an epoch)
    keep_last_n: int = 2             # keep the newest N checkpoints (0: all); raise it to be able to roll back further
    resume_step: int = 0             # resume from this step instead of the latest checkpoint (0: the latest)
    resume_skip_data: bool = True    # when resuming, skip the training data that earlier steps already used
    export_hf: bool = False          # when training ends, write a Hugging Face model folder (LoRA merged into the base model)
    export_hf_dir: Optional[str] = None   # where (default: <save_dir>/hf_final)


@dataclass
class LoggingConfig:
    # str | list[str] | None — see _normalize_trackers in loggers/__init__
    tracker: Optional[Union[str, list]] = None
    project: str = "bhaskera"    # project name; the MLflow experiment unless mlflow_experiment is set
    run_name: str = "run"    # the run's name in MLflow and on the page
    mlflow_tracking_uri: Optional[str] = None    # MLflow store (default file://$HOME/mlflow-runs)
    log_gpu_every_n_steps: int = 10    # steps between GPU readings in MLflow
    # Which curves MLflow gets: essential (default), detailed or full; see utils/loggers/mlflow_metrics.py.
    mlflow_metrics: str = "essential"
    mlflow_experiment: Optional[str] = None      # experiment name; default: project
    mlflow_log_all_ranks: bool = False           # also log from ranks other than 0 (one curve set per node)
    mlflow_log_artifacts_every: int = 50         # steps between uploads of training.log
    # Export the trained LoRA adapter in the standard PEFT format when training ends, keep it with the MLflow run,
    # and (mlflow_register_model) register it as a version of that model in the MLflow model registry.
    mlflow_log_adapter: bool = False
    # Record evaluations, checkpoints and epochs as traces in MLflow (the Traces tab). Off by default.
    mlflow_tracing: bool = False
    # Store the evaluation history and a summary with the run, and (mlflow_eval_samples > 0) that many
    # teacher-forced example predictions at each evaluation.
    mlflow_eval_report: bool = True
    mlflow_eval_samples: int = 0      # example predictions stored at each evaluation (0: none)
    mlflow_register_model: Optional[str] = None    # register the exported adapter under this model name (needs mlflow_log_adapter)
    tags: list[str] = field(default_factory=list)    # labels added to the run (sweeps add sweep:<name> and trial:<n>)
    group: Optional[str] = None    # a label that groups runs (a sweep, a series of tries)


# ── Monitoring sub-configs ────────────────────────────────────────────────


@dataclass
class MetricsConfig:
    """Per-step custom-metric toggles."""
    enabled: bool = True    # log the per-step system and speed metrics
    system_every_n_steps: int = 10    # steps between CPU and GPU readings
    cuda_every_n_steps: int = 10    # steps between CUDA memory readings
    gpu: bool = True    # log GPU use, memory, power and temperature
    cpu: bool = True    # log CPU and host memory use
    cuda_memory: bool = True    # log CUDA allocated and reserved memory
    throughput: bool = True    # log tokens per second and MFU
    peak_tflops_per_gpu: Optional[float] = None   # the GPU's peak bf16 TFLOPS for MFU; None: from the GPU the job runs on
    throughput_window: int = 50    # steps averaged for the speed numbers
    throughput_warmup: int = 5    # first steps left out of the speed numbers
    # Per-step data/compute/optimizer breakdown (trainer/step_timing.py) and,
    # every straggler_every_n_steps, a cross-rank all-gather naming the
    # slowest rank and host. 0 disables the straggler check.
    step_timing: bool = True
    straggler_every_n_steps: int = 10    # steps between checks naming the slowest GPU and host (0: off)
    # GPU and host readings of every node, gathered to rank 0 (utils/node_stats.py); 0 disables it.
    # Per-node curves are logged only while the job has at most node_stats_per_node_max nodes.
    node_stats_every_n_steps: int = 10
    node_stats_per_node_max: int = 16    # per-node curves only up to this many nodes

@dataclass
class MonitoringConfig:
    """Ray Dashboard + per-step metrics (MLflow handles experiment tracking)."""
    dashboard:           bool          = True    # start the Ray Dashboard with the job
    dashboard_host:      str           = "127.0.0.1"   # the Ray Dashboard can submit jobs: not on all interfaces by default
    dashboard_port:      int           = 8265    # Ray Dashboard port on the head node
    metrics_export_port: int           = 8080    # port where Ray exports Prometheus metrics
    metrics:             MetricsConfig = field(default_factory=MetricsConfig)


# Root config

@dataclass
class ResourcesConfig:
    # The GPU type the recipe was made for, one of the cluster profile's gpu_types ("" = the profile's default).
    # Batch size, parallelism and the method depend on it; submit.sh asks for these nodes unless --gpu says otherwise.
    gpu: str = ""


@dataclass
class Config:
    model: ModelConfig            = field(default_factory=ModelConfig)
    data: DataConfig              = field(default_factory=DataConfig)
    lora: LoraConfig              = field(default_factory=LoraConfig)
    moe: MoEConfig                = field(default_factory=MoEConfig)
    training: TrainingConfig      = field(default_factory=TrainingConfig)
    checkpoint: CheckpointConfig  = field(default_factory=CheckpointConfig)
    logging: LoggingConfig        = field(default_factory=LoggingConfig)
    inference: InferenceConfig    = field(default_factory=InferenceConfig)
    monitoring: MonitoringConfig  = field(default_factory=MonitoringConfig)
    plugins: PluginsConfig        = field(default_factory=PluginsConfig)
    resources: ResourcesConfig    = field(default_factory=ResourcesConfig)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return _dict_to_config(d or {})


# Loader

_MEDIA_KEYS = ("modalities", "media_root", "image_min_pixels", "image_max_pixels", "video_fps", "video_max_frames",
               "video_max_pixels", "audio_max_seconds", "loss_on")


def _multimodal_defaults(model_raw: dict, data_raw: dict) -> tuple[dict, dict]:
    """Fill what a multimodal YAML leaves out the way the dashboard's recipe does, so a run started from the command line
    gets the same settings. The media settings (what the data holds, picture size, frames, audio length) and the sequence
    length come from the prepared data's metadata.json, because training must cut pictures exactly as tokenising did.
    Anything written in the YAML wins."""
    # Filled in place, not copied: the sections are tracked to report keys that do nothing, and every key set here is read below.
    media: dict = {}
    seq_len = None
    path = data_raw.get("tokenized_path")
    if isinstance(path, str) and path:
        try:
            with open(os.path.join(path, "metadata.json")) as f:
                meta = json.load(f)
            media = dict((meta.get("format_options") or {}).get("media") or {})
            seq_len = meta.get("seq_len")
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    for k in _MEDIA_KEYS:
        if data_raw.get(k) in (None, "", []) and media.get(k) not in (None, "", []):
            data_raw[k] = (["text"] + [m for m in media[k] if m != "text"]) if k == "modalities" else media[k]
    mods = set(_as_str_list(data_raw.get("modalities") or []))
    multi = bool(mods - {"text"}) or str(model_raw.get("kind", "")).lower() == "multimodal"
    if not multi:
        return model_raw, data_raw
    if "seq_len" not in data_raw and seq_len:
        data_raw["seq_len"] = int(seq_len)
    model_raw.setdefault("use_liger_kernel", False)      # Liger patches text models only
    data_raw.setdefault("num_workers", 8)
    data_raw.setdefault("image_workers", 8)
    data_raw.setdefault("image_prefetch_batches", 4)
    return model_raw, data_raw


def _get(d: Any, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
        if d is default:
            return default
    return d


def _as_str_list(value) -> list[str]:
    """A YAML scalar or list as a lower-cased list of strings ("vision" -> ["vision"])."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    return [str(v).lower() for v in value]


_QUANT_ALIASES = {"none": "none", "no": "none", "off": "none", "qlora": "qlora", "4bit": "qlora", "nf4": "qlora"}


def _quantization(value) -> str:
    """model.quantization as none or qlora. 4bit and nf4 mean qlora; anything else is refused, so a typo
    never trains the model in full precision without a word."""
    key = str(value or "none").strip().lower()
    if key not in _QUANT_ALIASES:
        raise ValueError(f"model.quantization: {value!r} is not known. Use qlora (4-bit NF4 base, DDP only) or none.")
    return _QUANT_ALIASES[key]


def _model_config(model_raw) -> ModelConfig:
    """The model: which one, its precision, quantization and kind."""
    return ModelConfig(
        name=model_raw.get("name", "tiiuae/falcon-7b"),
        dtype=model_raw.get("dtype", "bfloat16"),
        attn_impl=model_raw.get("attn_impl"),
        trust_remote_code=model_raw.get("trust_remote_code", False),
        use_liger_kernel=bool(model_raw.get("use_liger_kernel", True)),
        fused_linear_ce=bool(model_raw.get("fused_linear_ce", True)),
        quantization=_quantization(model_raw.get("quantization", "none")),
        kind=str(model_raw.get("kind", "auto") or "auto").lower(),
        freeze_encoders=_as_str_list(model_raw.get("freeze_encoders", ["all"])),
    )


def _data_config(data_raw) -> DataConfig:
    """The training data and how it is read."""
    return DataConfig(
        name=data_raw.get("name", "ultrachat"),
        seq_len=int(data_raw.get("seq_len", 2048)),
        num_workers=int(data_raw.get("num_workers", 4)),

        tokenized_path=data_raw.get("tokenized_path"),
        cache_dir=data_raw.get("cache_dir"),
        overwrite_cache=bool(data_raw.get("overwrite_cache", False)),
        tokenize_batch_size=int(data_raw.get("tokenize_batch_size", 128)),
        tokenize_compression=str(data_raw.get("tokenize_compression", "snappy")),
        prefetch_batches=int(data_raw.get("prefetch_batches", 2)),
        local_shuffle_buffer_multiplier=int(
            data_raw.get("local_shuffle_buffer_multiplier", 10)
        ),
        pack_sequences=bool(data_raw.get("pack_sequences", False)),
        runtime_packing=bool(data_raw.get("runtime_packing", False)),
        deterministic=bool(data_raw.get("deterministic", False)),
        packing_window_rows=int(data_raw.get("packing_window_rows", 2048)),
        modalities=_as_str_list(data_raw.get("modalities", ["text"])) or ["text"],
        media_root=data_raw.get("media_root"),
        image_root=data_raw.get("image_root"),
        loss_on=str(data_raw.get("loss_on", "assistant") or "assistant").lower(),
        video_fps=(float(data_raw["video_fps"]) if data_raw.get("video_fps") else None),
        video_max_frames=(int(data_raw["video_max_frames"]) if data_raw.get("video_max_frames") else None),
        video_max_pixels=(int(data_raw["video_max_pixels"]) if data_raw.get("video_max_pixels") else None),
        audio_max_seconds=(float(data_raw["audio_max_seconds"]) if data_raw.get("audio_max_seconds") else None),
        image_min_pixels=(int(data_raw["image_min_pixels"]) if data_raw.get("image_min_pixels") else None),
        image_max_pixels=(int(data_raw["image_max_pixels"]) if data_raw.get("image_max_pixels") else None),
        image_workers=int(data_raw.get("image_workers", 4)),
        image_prefetch_batches=int(data_raw.get("image_prefetch_batches", 2)),

        format=data_raw.get("format"),
        format_options=dict(data_raw.get("format_options", {}) or {}),
        path=data_raw.get("path"),
        train_path=data_raw.get("train_path"),
        val_path=data_raw.get("val_path"),
        test_path=data_raw.get("test_path"),
        class_names=_as_str_list(data_raw.get("class_names", [])),
        val_tokenized_path=data_raw.get("val_tokenized_path"),
        column_map=dict(data_raw.get("column_map", {}) or {}),
    )


def _lora_config(lora_raw) -> LoraConfig:
    """The LoRA add-on."""
    return LoraConfig(
        enabled=bool(lora_raw.get("enabled", False)),
        r=int(lora_raw.get("r", 16)),
        alpha=int(lora_raw.get("alpha", 32)),
        dropout=float(lora_raw.get("dropout", 0.05)),
        target_modules=list(lora_raw.get("target_modules", ["auto"])),
        include_experts=bool(lora_raw.get("include_experts", False)),
        freeze_router=bool(lora_raw.get("freeze_router", True)),
        modules_to_save=list(lora_raw.get("modules_to_save", [])),
        encoders=_as_str_list(lora_raw.get("encoders", [])),
    )


def _moe_config(moe_raw) -> MoEConfig:
    """Mixture-of-experts settings."""
    return MoEConfig(
        aux_loss_weight=float(moe_raw.get("aux_loss_weight", 0.01)),
        router_z_loss_weight=float(moe_raw.get("router_z_loss_weight", 0.001)),
        freeze_router=bool(moe_raw.get("freeze_router", True)),
        log_expert_utilization=bool(moe_raw.get("log_expert_utilization", True)),
        log_every_n_steps=int(moe_raw.get("log_every_n_steps", 10)),
        expert_backend=str(moe_raw.get("expert_backend", "auto")),
        router_dtype=_router_dtype(moe_raw.get("router_dtype", "auto")),
    )


def _router_dtype(v) -> str:
    v = str(v or "auto").lower()
    v = {"fp32": "float32"}.get(v, v)
    if v not in ("auto", "float32"):
        raise ValueError(f"moe.router_dtype={v!r}: use auto or float32")
    return v


def _fsdp_config(fsdp_raw) -> FSDPConfig:
    """FSDP2 settings."""
    return FSDPConfig(
        sharding_strategy=fsdp_raw.get("sharding_strategy", "FULL_SHARD"),
        transformer_layer_cls=list(fsdp_raw.get("transformer_layer_cls", [])),
        param_dtype=fsdp_raw.get("param_dtype", "bfloat16"),
        reduce_dtype=fsdp_raw.get("reduce_dtype", "auto"),
        buffer_dtype=fsdp_raw.get("buffer_dtype", "bfloat16"),
        activation_checkpointing=bool(fsdp_raw.get("activation_checkpointing", True)),
        cpu_offload=bool(fsdp_raw.get("cpu_offload", False)),
        shard_experts_individually=bool(
            fsdp_raw.get("shard_experts_individually", True)
        ),
        shard_encoder_blocks=bool(fsdp_raw.get("shard_encoder_blocks", True)),
        checkpoint_encoders=bool(fsdp_raw.get("checkpoint_encoders", False)),
        root_reshard_after_forward=bool(
            fsdp_raw.get("root_reshard_after_forward", False)
        ),
        sharded_load=bool(fsdp_raw.get("sharded_load", True)),
        reshard_after_forward_group=int(fsdp_raw.get("reshard_after_forward_group", 0) or 0),
        keep_gathered_layers=int(fsdp_raw.get("keep_gathered_layers", 0) or 0),
        forward_prefetch=bool(fsdp_raw.get("forward_prefetch", False)),
        backward_prefetch=bool(fsdp_raw.get("backward_prefetch", False)),
        prefetch_depth=max(1, int(fsdp_raw.get("prefetch_depth", 1) or 1)),
        hsdp_shard_size=int(fsdp_raw.get("hsdp_shard_size", 0) or 0),
    )


def _ddp_config(ddp_raw) -> DDPConfig:
    """DDP settings."""
    return DDPConfig(
        find_unused_parameters=bool(ddp_raw.get("find_unused_parameters", False)),
        gradient_as_bucket_view=bool(ddp_raw.get("gradient_as_bucket_view", True)),
        broadcast_buffers=bool(ddp_raw.get("broadcast_buffers", False)),
        # ── DDP-parity additions ──
        activation_checkpointing=bool(ddp_raw.get("activation_checkpointing", False)),
        static_graph=bool(ddp_raw.get("static_graph", False)),
    )


def _pipeline_config(pp_raw) -> PipelineConfig:
    """Pipeline-parallel settings."""
    return PipelineConfig(
        stages=int(pp_raw.get("stages", 4)),
        microbatches=int(pp_raw.get("microbatches", 16)),
        schedule=str(pp_raw.get("schedule", "1f1b")).lower(),
        activation_checkpointing=bool(pp_raw.get("activation_checkpointing", True)),
        eval_micro_batches=int(pp_raw.get("eval_micro_batches", 16)),
        moe_experts=str(pp_raw.get("moe_experts", "auto")),
    )


def _distributed_config(dist_raw, fsdp_raw, ddp_raw, pp_raw) -> DistributedConfig:
    """How the model is spread over the GPUs."""
    return DistributedConfig(
        strategy=str(dist_raw.get("strategy", "fsdp")),
        expert_parallel=max(1, int(dist_raw.get("expert_parallel", 1) or 1)),
        context_parallel=max(1, int(dist_raw.get("context_parallel", 1) or 1)),
        fsdp=_fsdp_config(fsdp_raw),
        ddp=_ddp_config(ddp_raw),
        pipeline=_pipeline_config(pp_raw),
    )


def _training_config(train_raw, dist_raw, fsdp_raw, ddp_raw, pp_raw) -> TrainingConfig:
    """The optimizer, the schedule and the distributed method."""
    return TrainingConfig(
        batch_size=int(train_raw.get("batch_size", 2)),
        grad_accum=int(train_raw.get("grad_accum", 4)),
        lr=float(train_raw.get("lr", 2e-4)),
        weight_decay=float(train_raw.get("weight_decay", 0.01)),
        max_steps=int(train_raw.get("max_steps", 1000)),
        num_epochs=int(train_raw.get("num_epochs", 1)),
        warmup_steps=int(train_raw.get("warmup_steps", 100)),
        max_grad_norm=float(train_raw.get("max_grad_norm", 1.0)),
        seed=int(train_raw.get("seed", 42)),
        deterministic=bool(train_raw.get("deterministic", False)),
        grad_clip=train_raw.get("grad_clip", 1.0),
        max_grad_skip_steps=int(train_raw.get("max_grad_skip_steps", 100)),
        startup_timeout_s=int(train_raw.get("startup_timeout_s", 3600) or 0),
        eval_steps=int(train_raw.get("eval_steps", 0)),
        eval_batch_size=int(train_raw.get("eval_batch_size", 0)),
        eval_max_rows=int(train_raw.get("eval_max_rows", 0)),
        target_eval_loss=(
            float(train_raw["target_eval_loss"])
            if train_raw.get("target_eval_loss") is not None
            else None
        ),
        distributed=_distributed_config(dist_raw, fsdp_raw, ddp_raw, pp_raw),
        optimizer=_optimizer_config(train_raw.get("optimizer") or {}),
    )


def _optimizer_config(opt_raw) -> OptimizerConfig:
    backend = str(opt_raw.get("backend", "default") or "default").lower()
    if backend not in ("default", "torch", "plugin"):
        raise ValueError(f"training.optimizer.backend={backend!r}: use default, torch or plugin")
    kwargs = opt_raw.get("kwargs") or {}
    return OptimizerConfig(backend=backend, name=opt_raw.get("name") or None,
                           class_name=opt_raw.get("class_name") or None,
                           kwargs={str(k): kwargs[k] for k in kwargs})


def _checkpoint_config(ckpt_raw) -> CheckpointConfig:
    """Saving and resuming."""
    return CheckpointConfig(
        enabled=bool(ckpt_raw.get("enabled", True)),
        save_dir=str(ckpt_raw.get("save_dir", "./checkpoints")),
        save_interval=int(ckpt_raw.get("save_interval", 1)),
        save_every_steps=int(ckpt_raw.get("save_every_steps", 500)),
        keep_last_n=int(ckpt_raw.get("keep_last_n", 2)),
        resume_step=int(ckpt_raw.get("resume_step", 0)),
        resume_skip_data=bool(ckpt_raw.get("resume_skip_data", True)),
        export_hf=bool(ckpt_raw.get("export_hf", False)),
        export_hf_dir=ckpt_raw.get("export_hf_dir") or None,
    )


def _logging_config(log_raw) -> LoggingConfig:
    """Where metrics go and what is stored with the run."""
    return LoggingConfig(
        tracker=log_raw.get("tracker"),
        project=str(log_raw.get("project", "bhaskera")),
        run_name=str(log_raw.get("run_name", "run")),
        mlflow_tracking_uri=log_raw.get("mlflow_tracking_uri"),
        log_gpu_every_n_steps=int(log_raw.get("log_gpu_every_n_steps", 10)),
        mlflow_metrics=str(log_raw.get("mlflow_metrics", "essential")),
        mlflow_experiment=(str(log_raw["mlflow_experiment"]) if log_raw.get("mlflow_experiment") else None),
        mlflow_log_all_ranks=bool(log_raw.get("mlflow_log_all_ranks", False)),
        mlflow_log_artifacts_every=int(log_raw.get("mlflow_log_artifacts_every", 50)),
        mlflow_log_adapter=bool(log_raw.get("mlflow_log_adapter", False)),
        mlflow_tracing=bool(log_raw.get("mlflow_tracing", False)),
        mlflow_eval_report=bool(log_raw.get("mlflow_eval_report", True)),
        mlflow_eval_samples=int(log_raw.get("mlflow_eval_samples", 0) or 0),
        mlflow_register_model=(str(log_raw["mlflow_register_model"]) if log_raw.get("mlflow_register_model") else None),
        tags=list(log_raw.get("tags", []) or []),
        group=log_raw.get("group"),
    )


def _turboquant_config(tq_raw) -> TurboQuantConfig:
    """Compressed key-value cache settings."""
    return TurboQuantConfig(
        enabled=bool(tq_raw.get("enabled", False)),
        key_bits=int(tq_raw.get("key_bits", 4)),
        value_bits=int(tq_raw.get("value_bits", 2)),
        residual_window=int(tq_raw.get("residual_window", 128)),
        protected_layers=int(tq_raw.get("protected_layers", 2)),
    )


def _speculative_config(spec_raw) -> SpeculativeConfig:
    """Speculative decoding settings."""
    return SpeculativeConfig(
        enabled=bool(spec_raw.get("enabled", False)),
        draft_model_name=str(spec_raw.get("draft_model_name", "")),
        num_draft_tokens=int(spec_raw.get("num_draft_tokens", 5)),
    )


def _inference_config(infer_raw, tq_raw, spec_raw) -> InferenceConfig:
    """Text generation settings."""
    return InferenceConfig(
        max_new_tokens=int(infer_raw.get("max_new_tokens", 512)),
        temperature=float(infer_raw.get("temperature", 1.0)),
        top_p=float(infer_raw.get("top_p", 0.9)),
        top_k=int(infer_raw.get("top_k", 50)),
        do_sample=bool(infer_raw.get("do_sample", True)),
        batch_size=int(infer_raw.get("batch_size", 1)),
        kv_cache=str(infer_raw.get("kv_cache", "static")),
        device=str(infer_raw.get("device", "auto")),
        torch_compile=bool(infer_raw.get("torch_compile", False)),
        turboquant=_turboquant_config(tq_raw),
        speculative=_speculative_config(spec_raw),
    )


def _metrics_config(metrics_raw) -> MetricsConfig:
    """What is measured during training, and how often."""
    return MetricsConfig(
        enabled=bool(metrics_raw.get("enabled", True)),
        system_every_n_steps=int(metrics_raw.get("system_every_n_steps", 10)),
        cuda_every_n_steps=int(metrics_raw.get("cuda_every_n_steps", 10)),
        gpu=bool(metrics_raw.get("gpu", True)),
        cpu=bool(metrics_raw.get("cpu", True)),
        cuda_memory=bool(metrics_raw.get("cuda_memory", True)),
        throughput=bool(metrics_raw.get("throughput", True)),
        peak_tflops_per_gpu=(float(metrics_raw["peak_tflops_per_gpu"]) if metrics_raw.get("peak_tflops_per_gpu") else None),
        throughput_window=int(metrics_raw.get("throughput_window", 50)),
        throughput_warmup=int(metrics_raw.get("throughput_warmup", 5)),
        step_timing=bool(metrics_raw.get("step_timing", True)),
        straggler_every_n_steps=int(metrics_raw.get("straggler_every_n_steps", 10)),
        node_stats_every_n_steps=int(metrics_raw.get("node_stats_every_n_steps", 10)),
        node_stats_per_node_max=int(metrics_raw.get("node_stats_per_node_max", 16)),
    )


def _monitoring_config(mon_raw, metrics_raw) -> MonitoringConfig:
    """The Ray Dashboard and the system metrics."""
    return MonitoringConfig(
        dashboard=bool(mon_raw.get("dashboard", True)),
        dashboard_host=str(mon_raw.get("dashboard_host", "127.0.0.1")),
        dashboard_port=int(mon_raw.get("dashboard_port", 8265)),
        metrics_export_port=int(mon_raw.get("metrics_export_port", 8080)),
        metrics=_metrics_config(metrics_raw),
    )


def _dict_to_config(raw: dict) -> Config:
    """The recipe (a dict read from YAML) as a Config. Every section has its own function above; a missing section or key
    takes the default written there."""
    def section(*keys):
        return _get(raw, *keys, default={}) or {}

    model_raw, data_raw = _multimodal_defaults(section("model"), section("data"))
    section("monitoring", "prometheus"), section("monitoring", "grafana")    # no settings are read from these, but they are valid keys
    return Config(
        model=_model_config(model_raw),
        data=_data_config(data_raw),
        lora=_lora_config(section("lora")),
        moe=_moe_config(section("moe")),
        training=_training_config(section("training"), section("training", "distributed"), section("training", "distributed", "fsdp"),
                                  section("training", "distributed", "ddp"), section("training", "distributed", "pipeline")),
        checkpoint=_checkpoint_config(section("checkpoint")),
        logging=_logging_config(section("logging")),
        inference=_inference_config(section("inference"), section("inference", "turboquant"), section("inference", "speculative")),
        monitoring=_monitoring_config(section("monitoring"), section("monitoring", "metrics")),
        plugins=PluginsConfig(optimizers=_as_str_list(section("plugins").get("optimizers"))),
        resources=ResourcesConfig(gpu=str(section("resources").get("gpu") or "").strip()),
    )


class _Tracked(dict):
    """A recipe section that remembers which keys the parser asked for, so that keys it never looked at (a
    typo, a misplaced option, an option that does not exist) can be reported. Looking at all keys at once
    (``items()``, ``**section`` and so on) counts as having asked for every one of them."""

    def __init__(self, data: dict, path: str = "") -> None:
        super().__init__(data)
        self.path = path
        self.asked: set = set()
        self.looked_at_all = False
        self.children = {k: _Tracked(v, f"{path}{k}.") for k, v in data.items() if isinstance(v, dict)}

    def get(self, key, default=None):
        self.asked.add(key)
        return self.children[key] if key in self.children else super().get(key, default)

    def __getitem__(self, key):
        self.asked.add(key)
        return self.children[key] if key in self.children else super().__getitem__(key)

    def __contains__(self, key):
        self.asked.add(key)
        return super().__contains__(key)

    def keys(self):
        self.looked_at_all = True
        return super().keys()

    def items(self):
        self.looked_at_all = True
        return super().items()

    def values(self):
        self.looked_at_all = True
        return super().values()

    def __iter__(self):
        self.looked_at_all = True
        return super().__iter__()


def find_unknown_keys(tracked: "_Tracked") -> list[str]:
    """One sentence for every recipe key the parser never looked at, with the closest known name when there is one."""
    import difflib
    problems: list[str] = []
    if tracked.looked_at_all:
        return problems
    for key in dict.keys(tracked):
        if key in tracked.asked:
            if key in tracked.children:
                problems += find_unknown_keys(tracked.children[key])
            continue
        if str(key).startswith(("_", "#")):
            continue
        near = difflib.get_close_matches(str(key), sorted(map(str, tracked.asked)), n=1, cutoff=0.6)
        hint = f" (did you mean '{near[0]}'?)" if near else ""
        problems.append(f"'{tracked.path}{key}' is not an option and has no effect{hint}")
    return problems


def load_config_checked(path: str) -> tuple[Config, list[str]]:
    """The config of a recipe file, and a sentence for every key in it that does nothing."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    tracked = _Tracked(raw) if isinstance(raw, dict) else raw
    cfg = _dict_to_config(tracked)
    return cfg, (find_unknown_keys(tracked) if isinstance(tracked, _Tracked) else [])


def load_config(path: str) -> Config:
    """Load a recipe. Keys that do nothing are reported as warnings (an error with BHASKERA_STRICT_CONFIG=1)."""
    import logging
    import os
    cfg, problems = load_config_checked(path)
    for text in problems:
        logging.getLogger(__name__).warning(f"{path}: {text}")
    if problems and os.environ.get("BHASKERA_STRICT_CONFIG") == "1":
        raise ValueError(f"{path} has options that do nothing:\n  " + "\n  ".join(problems))
    return cfg
