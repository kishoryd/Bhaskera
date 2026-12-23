"""What the "How it runs" view of a job draws: the job's own settings, read from its recipe and the model's config.json.

Only settings are returned (no live numbers): the page draws a training step, the inside of the model, tokenising, a
benchmark or a chat server from them. Anything that cannot be read is left out, and the page draws a plainer box.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

EXPERT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
TOPK_KEYS = ("num_experts_per_tok", "moe_topk", "num_selected_experts", "top_k")


def _yaml(path: Path) -> dict:
    import yaml
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _sec(raw: dict, *keys) -> dict:
    for k in keys:
        raw = raw.get(k) if isinstance(raw, dict) else None
    return raw if isinstance(raw, dict) else {}


def _first(d: dict, keys) -> Optional[int]:
    for k in keys:
        v = d.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def model_shape(name: str) -> dict:
    """Layers, widths, heads, vocabulary and experts from a model folder's config.json ({} when it is not a folder here)."""
    out = {"name": Path(str(name or "")).name or str(name or "")}
    try:
        cfg = json.loads((Path(name) / "config.json").read_text())
    except (OSError, ValueError, TypeError):
        return out
    if not isinstance(cfg, dict):
        return out
    out["multimodal"] = any(k in cfg for k in ("vision_config", "audio_config", "thinker_config"))
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else None
    if text is None and isinstance(cfg.get("thinker_config"), dict):
        text = _sec(cfg, "thinker_config", "text_config") or None
    src = text or cfg
    for key, keys in (("layers", ("num_hidden_layers", "n_layer", "num_layers")), ("hidden", ("hidden_size", "n_embd", "d_model")),
                      ("heads", ("num_attention_heads", "n_head")), ("kv_heads", ("num_key_value_heads",)),
                      ("vocab", ("vocab_size",)), ("ffn", ("intermediate_size",)), ("ctx", ("max_position_embeddings",))):
        v = _first(src, keys) or _first(cfg, keys)
        if v:
            out[key] = v
    experts, topk = _first(src, EXPERT_KEYS) or _first(cfg, EXPERT_KEYS), _first(src, TOPK_KEYS) or _first(cfg, TOPK_KEYS)
    if experts and experts > 1:
        out["experts"], out["top_k"] = experts, topk or 1
        shared = _first(src, ("n_shared_experts", "num_shared_experts"))
        if shared:
            out["shared_experts"] = shared
    out["type"] = str(src.get("model_type") or cfg.get("model_type") or "")
    if out["multimodal"]:
        out["encoders"] = [k.split("_")[0] for k in ("vision_config", "audio_config") if k in cfg or k in _sec(cfg, "thinker_config")]
    return out


def train(recipe: Path) -> dict:
    raw = _yaml(recipe)
    m, d, lo, t = _sec(raw, "model"), _sec(raw, "data"), _sec(raw, "lora"), _sec(raw, "training")
    dist, ck, lg = _sec(t, "distributed"), _sec(raw, "checkpoint"), _sec(raw, "logging")
    fsdp, ddp, pp = _sec(dist, "fsdp"), _sec(dist, "ddp"), _sec(dist, "pipeline")
    strategy = str(dist.get("strategy") or "fsdp").lower()
    if strategy == "fsdp" and str(fsdp.get("sharding_strategy", "")).upper() == "HYBRID_SHARD":
        strategy = "hsdp"
    side = fsdp if strategy in ("fsdp", "hsdp") else ddp
    quant = str(m.get("quantization") or "none").lower()
    out = {
        "kind": "train", "recipe": recipe.name,
        "model": model_shape(str(m.get("name") or "")),
        "dtype": str(m.get("dtype") or "bfloat16"),
        "method": {"lora": bool(lo.get("enabled")), "r": lo.get("r", 16), "alpha": lo.get("alpha", 32),
                   "qlora": quant in ("qlora", "nf4", "4bit"), "experts": bool(lo.get("include_experts")),
                   "targets": [str(x) for x in (lo.get("target_modules") or ["auto"])], "encoders": [str(x) for x in (lo.get("encoders") or [])],
                   "freeze_router": bool(lo.get("freeze_router", _sec(raw, "moe").get("freeze_router", True)))},
        "data": {"name": " + ".join(Path(p).name for p in _train_folders(d)) or Path(str(d.get("train_path") or d.get("name") or "")).name,
                 "seq_len": d.get("seq_len", 2048), "packing": bool(d.get("runtime_packing") or d.get("pack_sequences")),
                 "val": bool(d.get("val_tokenized_path") or d.get("val_path")), "modalities": [str(x) for x in (d.get("modalities") or ["text"])],
                 "loss_on": str(d.get("loss_on") or "assistant")},
        "train": {"batch": t.get("batch_size", 2), "grad_accum": t.get("grad_accum", 4), "lr": t.get("lr", 2e-4),
                  "weight_decay": t.get("weight_decay", 0.01), "warmup": t.get("warmup_steps", 100), "steps": t.get("max_steps", 1000),
                  "clip": t.get("max_grad_norm", 1.0), "eval_steps": t.get("eval_steps", 0), "target_eval_loss": t.get("target_eval_loss")},
        "dist": {"strategy": strategy, "ep": int(dist.get("expert_parallel") or 1), "cp": int(dist.get("context_parallel") or 1),
                 "hsdp_shard": int(fsdp.get("hsdp_shard_size") or 0), "stages": int(pp.get("stages") or 4),
                 "microbatches": int(pp.get("microbatches") or 16), "act_ckpt": bool(side.get("activation_checkpointing", True)),
                 "cpu_offload": bool(fsdp.get("cpu_offload")) and strategy in ("fsdp", "hsdp")},
        "moe": {"aux": _sec(raw, "moe").get("aux_loss_weight", 0.01)},
        "ckpt": {"on": bool(ck.get("enabled", True)), "every": ck.get("save_every_steps", 500), "keep": ck.get("keep_last_n", 2)},
        "log": {"tracker": str(lg.get("tracker") or "mlflow"), "adapter": bool(lg.get("mlflow_log_adapter", True))},
    }
    return out


def _train_folders(d: dict) -> list:
    from bhaskera import datamix
    try:
        return datamix.train_paths(d)
    except datamix.MixError:
        return []


def tokenize(recipe: Path) -> dict:
    raw = _yaml(recipe)
    d = _sec(raw, "data")
    return {"kind": "tokenize", "recipe": recipe.name, "model": model_shape(str(_sec(raw, "model").get("name") or "")),
            "data": {"format": str(d.get("format") or "chatml"), "train": Path(str(d.get("train_path") or d.get("name") or "")).name,
                     "val": bool(d.get("val_path")), "seq_len": d.get("seq_len", 2048), "workers": d.get("num_workers", 4),
                     "packing": bool(d.get("pack_sequences") or d.get("runtime_packing")), "loss_on": str(d.get("loss_on") or "assistant"),
                     "modalities": [str(x) for x in (d.get("modalities") or ["text"])]}}


def _opt(args: list, name: str, default=None):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


def serve_or_eval(args: list) -> dict:
    """A chat server or a benchmark, from the arguments the page started it with (submit.sh serve|eval ...)."""
    kind = args[0] if args else ""
    model = _opt(args, "--model")
    out = {"kind": kind, "run": _opt(args, "--run"), "model": model_shape(model) if model else {},
           "four_bit": "--4bit" in args, "dtype": _opt(args, "--dtype", "bfloat16")}
    if kind == "serve":
        out.update({"engine": _opt(args, "--engine", "vllm" if "--share" in args else "ray"), "nodes": int(_opt(args, "--nodes", 1)), "replicas": int(_opt(args, "--replicas", 1)),
                    "tp": int(_opt(args, "--tensor-parallel", 1)), "max_len": _opt(args, "--max-model-len") or _opt(args, "--context-len"),
                    "cap": _opt(args, "--max-new-tokens-cap"), "checkpoint": _opt(args, "--checkpoint")})
        gpus = int(_opt(args, "--gpus", 0))
        if gpus:
            split = out["engine"] == "transformers" or (out["nodes"] > 1 and out["engine"] in ("vllm", "sglang"))
            out["tp"] = gpus if split else out["tp"]
            out["replicas"] = 1 if split else gpus // max(1, out["tp"]) * (out["nodes"] if out["engine"] == "ray" else 1)
    else:
        tasks = _opt(args, "--tasks", "")
        out.update({"tasks": [x for x in tasks.split(",") if x], "shots": _opt(args, "--num-fewshot"), "limit": _opt(args, "--limit"),
                    "skip_base": "--skip-base" in args, "samples": "--save-samples" in args, "gpus": int(_opt(args, "--gpus", 1)),
                    "judge": "--judge" in args})
    return out


def describe(kind: str, recipe: Optional[str] = None, args: Optional[list] = None, kit: Optional[Path] = None) -> dict:
    """The settings of one job for the page, or {"kind": kind, "unknown": reason}."""
    if kind in ("train", "tokenize"):
        path = Path(recipe) if recipe else None
        if path is not None and not path.is_absolute() and kit is not None:
            path = kit / path
        if path is None or not path.is_file():
            return {"kind": kind, "unknown": "the job's recipe was not found"}
        return train(path) if kind == "train" and "tokenize" not in path.name else tokenize(path)
    if kind in ("serve", "eval"):
        if not args:
            return {"kind": kind, "unknown": "this job was not started from this page, so its settings are not known"}
        return serve_or_eval([str(a) for a in args])
    return {"kind": kind, "unknown": "no drawing for this kind of job"}
