"""Create a training recipe from a few plain choices, instead of writing the YAML by hand.

The dashboard's *Create a recipe* card calls this. It asks for what a person knows (the model folder, the method, the tokenised data,
how long to train) and fills in the rest from sensible defaults, writes ``recipes/<name>.yaml`` next to ``submit.sh``, and checks
the result with the same loader the training job uses, so a recipe it writes loads without warnings. It never overwrites a file.

Tokenised data is found, not typed: every folder with a ``metadata.json`` and Parquet files in the cache folders it knows about is
offered with its model, sequence length and number of rows. Raw JSONL data is turned into a tokenising recipe the same way
(``tokenize_recipe``), which the page submits as a CPU job.

Text and multimodal models are covered, with QLoRA + DDP, DDP, FSDP2, HSDP and Pipeline. Every other setting is reachable through
``settings`` (the page's *All settings* list, built from ``bhaskera.config`` by ``schema``), and *Custom* takes a whole recipe as
YAML, for example a starter from ``configs/`` that you then edit.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,60}$")
METHODS = {
    "qlora": {"label": "QLoRA + DDP", "quantization": "qlora", "strategy": "ddp", "batch_size": 2, "kinds": ("text",),
              "about": "The usual starting point. The base model is squeezed to 4 bits so it needs far less memory, and only a small add-on is trained on top. Text models only."},
    "ddp": {"label": "DDP", "quantization": "none", "strategy": "ddp", "batch_size": 1, "kinds": ("text", "multimodal"),
            "about": "Every GPU keeps a full copy of the model. Simple and fast when the model fits on one GPU, up to about 14 billion parameters."},
    "fsdp": {"label": "FSDP2", "quantization": "none", "strategy": "fsdp", "batch_size": 1, "kinds": ("text", "multimodal"),
             "about": "The model is split across all the GPUs, so it can be bigger than one GPU holds. Pick this when DDP runs out of memory."},
    "hsdp": {"label": "HSDP", "quantization": "none", "strategy": "fsdp", "batch_size": 1, "kinds": ("text", "multimodal"),
             "about": "Like FSDP2, but the model is split only inside each machine and copied between machines, which keeps the busiest traffic on the fastest links."},
    "pipeline": {"label": "Pipeline", "quantization": "none", "strategy": "pipeline", "batch_size": 1, "kinds": ("text",),
                 "about": "The model is cut into consecutive pieces, one piece per group of GPUs. For the very largest text models. Text models only."},
    "custom": {"label": "Custom", "quantization": "none", "strategy": "", "batch_size": 1, "kinds": ("text", "multimodal"),
               "about": "For people who already know the settings: write or paste the whole recipe, or start from a starter or one of your recipes and edit it."},
}
KINDS = {"text": "Text model", "multimodal": "Multimodal model"}
MODALITIES = ("image", "video", "audio")
MAX_YAML = 100_000
MAX_SETTINGS = 400
FORMATS = ("chatml", "alpaca", "sharegpt", "prompt_completion", "dolly", "qa", "scored_response", "tool_calling", "reasoning")


class RecipeError(ValueError):
    """A problem with the form, in words for the person who filled it in."""


def _num(value, name: str, low: float, high: float, integer: bool = True, default: Optional[float] = None):
    if value in (None, ""):
        if default is None:
            raise RecipeError(f"{name} is missing")
        return default
    try:
        n = int(value) if integer else float(value)
    except (TypeError, ValueError):
        raise RecipeError(f"{name} must be a number")
    if isinstance(value, bool) or not low <= n <= high:
        raise RecipeError(f"{name} must be between {low:g} and {high:g}")
    return n


def _folder(value, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RecipeError(f"{what} is missing")
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        raise RecipeError(f"{what} must be a full path (starting with /)")
    if not path.is_dir():
        raise RecipeError(f"{what} {path} is not a folder that exists on this machine")
    return str(path.resolve())


def model_folder(value) -> str:
    path = _folder(value, "the model folder")
    if not (Path(path) / "config.json").is_file():
        raise RecipeError(f"{path} has no config.json: it is not a Hugging Face model folder (download the model first: compute nodes have no internet)")
    return path


def cache_side(name: str) -> str:
    """'train' or 'val' from the words in a name (split at _ - and .): local_train_ab12, nemotron-chat_qwen3_seq4096_val; '' when neither."""
    words = set(re.split(r"[_\-.\s]+", name.lower()))
    if words & {"val", "validation", "eval", "dev"}:
        return "val"
    if words & {"train", "training"}:
        return "train"
    return ""


def cache_info(path: Path) -> Optional[dict]:
    """What a tokenised cache folder holds (from its metadata.json), or None when it is not one."""
    meta = path / "metadata.json"
    if not meta.is_file() or not any(path.glob("*.parquet")):
        return None
    try:
        m = json.loads(meta.read_text())
    except (OSError, ValueError):
        return None
    name = path.name
    side = cache_side(name) or cache_side(str(m.get("dataset_name", "")))
    return {"path": str(path), "name": name, "side": side, "model": os.path.basename(str(m.get("model_name", "")).rstrip("/")),
            "seq_len": m.get("seq_len"), "rows": m.get("num_rows"), "dataset": m.get("dataset_name", "")}


def cache_folders(kit: Optional[Path], recipe_files: list[Path], extra: Optional[list[str]] = None) -> list[Path]:
    """Folders that may hold tokenised caches: those named by existing recipes, a ``cache`` folder next to submit.sh, and any given."""
    found: list[Path] = []

    def add(p):
        try:
            p = Path(p).expanduser().resolve()
        except OSError:
            return
        if p.is_dir() and p not in found:
            found.append(p)

    for p in extra or []:
        add(p)
    if kit:
        add(kit / "cache")
        add(kit.parent / "cache")
    for f in recipe_files:
        try:
            import yaml
            d = (yaml.safe_load(f.read_text()) or {}).get("data") or {}
        except Exception:
            continue
        used = [e.get("path") for e in (d.get("mix") if isinstance(d.get("mix"), list) else []) if isinstance(e, dict)]
        for p in [d.get("tokenized_path"), d.get("val_tokenized_path"), *used]:
            if isinstance(p, str) and "<" not in p:
                add(Path(p).parent)
        if isinstance(d.get("cache_dir"), str) and "<" not in d["cache_dir"]:
            add(d["cache_dir"])
    return found


GROUP_FOLDERS = ("text", "multimodal")   # a shared models or data folder may sort what it holds into these two


def items_in_shared_folder(folder: Path) -> list[Path]:
    """The model or data folders inside a shared folder, looking one level into ``text`` and ``multimodal``."""
    items: list[Path] = []
    for child in sorted(p for p in folder.iterdir() if p.is_dir()):
        if child.name in GROUP_FOLDERS:
            items += sorted(p for p in child.iterdir() if p.is_dir())
        else:
            items.append(child)
    return items


def find_caches(folders: list[Path]) -> list[dict]:
    out, seen = [], set()
    for folder in folders:
        try:
            children = items_in_shared_folder(folder)
        except OSError:
            continue
        for p in children:
            if p.resolve() in seen:                  # a shared folder and the ``text`` folder in it can both be searched
                continue
            seen.add(p.resolve())
            info = cache_info(p)
            if info:
                out.append(info)
    return out


def shared_folders(env: dict, kind: str) -> list[Path]:
    """Folders of models or data shared on this cluster: $BHASKERA_MODELS / $BHASKERA_DATA (colon separated), else a ``models`` or ``data``
    folder next to the ExaAI install (the parent of $BHASKERA_HOME). Only folders that exist are returned."""
    var = {"models": "BHASKERA_MODELS", "data": "BHASKERA_DATA"}[kind]
    found = [Path(p) for p in (env.get(var) or "").split(":") if p]
    if not found and env.get("BHASKERA_HOME"):
        found = [Path(env["BHASKERA_HOME"]).parent / kind]
    return [p for p in found if p.is_dir()]


def _model_info(path: Path) -> Optional[dict]:
    """What the model list shows about a model folder: its name, whether it reads images or sound, and its size on disk."""
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    arch = str((cfg.get("architectures") or [""])[0])
    multi = any(k in cfg for k in ("vision_config", "audio_config", "thinker_config")) or any(w in arch for w in ("VL", "Omni", "ImageText"))
    size = 0
    try:
        with os.scandir(path) as it:
            size = sum(e.stat().st_size for e in it if e.name.endswith((".safetensors", ".bin")) and e.is_file())
    except OSError:
        pass
    return {"path": str(path), "name": path.name, "kind": "multimodal" if multi else "text", "arch": arch, "size_gb": round(size / 1e9, 1),
            "custom_code": bool(cfg.get("auto_map"))}


def needs_remote_code(folder: str) -> bool:
    """True when the model folder brings its own Python code (``auto_map`` in config.json, as the BharatGen Param models do): loading it needs
    ``trust_remote_code``. Only use model folders you trust."""
    try:
        cfg = json.loads((Path(folder) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and bool(cfg.get("auto_map"))


def model_catalog(shared: list[Path], mine: list[str]) -> list[dict]:
    """The models to offer: every model folder inside the shared folders, then those named by your own recipes."""
    found: list[dict] = []
    seen: set[str] = set()
    candidates: list[tuple[str, Path]] = []
    for folder in shared:
        try:
            candidates += [("shared", c) for c in items_in_shared_folder(folder)]
        except OSError:
            continue
    candidates += [("yours", Path(m)) for m in mine]
    for group, path in candidates:
        try:
            key = str(path.resolve())
        except OSError:
            continue
        if key in seen:
            continue
        info = _model_info(path)
        if info:
            if group == "yours" and any(m["group"] == "shared" and m["name"] == info["name"] and m["size_gb"] == info["size_gb"] for m in found):
                continue                                       # your recipe uses a copy of a model that is shared: offer the shared one only
            seen.add(key)
            found.append({**info, "group": group})
    return found


def suggested_models(recipe_files: list[Path]) -> list[str]:
    """Model folders that existing, ready recipes use, to offer in the form."""
    out = []
    for f in recipe_files:
        try:
            import yaml
            name = ((yaml.safe_load(f.read_text()) or {}).get("model") or {}).get("name")
        except Exception:
            continue
        if isinstance(name, str) and name.startswith("/") and "<" not in name and name not in out and Path(name).is_dir():
            out.append(name)
    return out


def _choice(form: dict) -> tuple[str, dict, str, list[str]]:
    """(method key, method, kind, modalities) from the form, checked against each other."""
    key = form.get("method")
    method = METHODS.get(key)
    if method is None:
        raise RecipeError("choose a method: " + ", ".join(m["label"] for m in METHODS.values()))
    kind = form.get("model_kind") or "text"
    if kind not in KINDS:
        raise RecipeError("the model is a text model or a multimodal model")
    if kind not in method["kinds"]:
        raise RecipeError(f"{method['label']} is not available for {KINDS[kind].lower()}s" + (": QLoRA is not supported for multimodal models yet" if key == "qlora" else ""))
    mods: list[str] = []
    if kind == "multimodal":
        raw = form.get("modalities") or ["image"]
        raw = raw if isinstance(raw, list) else [raw]
        mods = [m for m in MODALITIES if m in raw]
        if not mods or len(mods) != len(set(raw)):
            raise RecipeError("choose what the data holds: image, video and audio (any of them)")
    return key, method, kind, mods


def _save_name(form: dict) -> str:
    """The name of the trained model: its checkpoint folder and its MLflow run. The recipe name unless one is given."""
    save = form.get("save_name") or form.get("name")
    if not isinstance(save, str) or not NAME.match(save):
        raise RecipeError("the name of the trained model is letters, digits, - and _, starting with a letter (at most 61 characters)")
    return save


def _recipe_name(form: dict) -> str:
    name = form.get("name")
    if not isinstance(name, str) or not NAME.match(name):
        raise RecipeError("the recipe name is letters, digits, - and _, starting with a letter (at most 61 characters)")
    return name


def _tuning_is_full(form: dict, key: str) -> bool:
    """True for a full fine-tune (every weight trains), False for a LoRA add-on."""
    tuning = form.get("tuning", "lora")
    if tuning not in ("lora", "full"):
        raise RecipeError("choose what to train: a small add-on (LoRA) or the whole model (full fine-tune)")
    full = tuning == "full"
    if full and key in ("qlora", "pipeline"):
        reason = ("QLoRA squeezes the model to 4 bits and trains a small add-on on it, so it cannot train every weight"
                  if key == "qlora" else "Pipeline trains a LoRA add-on only")
        raise RecipeError(reason + ": choose DDP (a model that fits on one GPU), FSDP2 or HSDP to train the whole model")
    return full


def _data_folders(form: dict, model: str, multimodal: bool) -> tuple[str, Optional[str], int]:
    """The training folder, the validation folder (or None) and the sequence length, checked against the data's own
    metadata: it must be a tokenised cache, made for this sequence length and for this model's vocabulary."""
    train = _folder(form.get("train_cache"), "the training data")
    val = _folder(form.get("val_cache"), "the validation data") if form.get("val_cache") else None
    for folder, what in ((train, "training"), (val, "validation")):
        if folder and cache_info(Path(folder)) is None:
            raise RecipeError(f"the {what} data {folder} is not a tokenised cache (it needs metadata.json and Parquet files; "
                              "tokenise your data first with 'Prepare data' or ./submit.sh tokenize)")
    info = cache_info(Path(train))
    seq_len = _num(form.get("seq_len"), "sequence length", 128, 262144,
                   default=int(info["seq_len"] or (1280 if multimodal else 4096)))
    if info["seq_len"] and int(info["seq_len"]) != seq_len:
        raise RecipeError(f"the training data was tokenised with sequence length {info['seq_len']}, not {seq_len}: "
                          f"tokenise again, or use {info['seq_len']}")
    for folder in (train, val):
        if folder:
            _check_vocabulary(folder, model)
    return train, val, seq_len


def _mixed_data(form: dict, train: str, model: str, seq_len: int) -> list[dict]:
    """data.mix of the recipe when the form adds more training data to the first folder, else []."""
    from bhaskera import datamix
    more = form.get("mix") or []
    if not more:
        return []
    if not isinstance(more, list) or not all(isinstance(m, dict) for m in more):
        raise RecipeError("more training data is a list of folders with their shares")
    rows = [{"path": train, "weight": form.get("train_weight")}, *({"path": m.get("path") or "", "weight": m.get("weight")} for m in more)]
    rows = [{"path": r["path"], **({"weight": r["weight"]} if r["weight"] not in (None, "") else {})} for r in rows]
    for r in rows[1:]:
        r["path"] = _folder(r["path"], "the added training data")
        info = cache_info(Path(r["path"]))
        if info is None:
            raise RecipeError(f"the added training data {r['path']} is not a tokenised cache (tokenise it first with 'Prepare data' or ./submit.sh tokenize)")
        if info["seq_len"] and int(info["seq_len"]) != seq_len:
            raise RecipeError(f"{Path(r['path']).name} was tokenised with sequence length {info['seq_len']}, not {seq_len}: data that is mixed must have the same one")
        _check_vocabulary(r["path"], model)
    try:
        mix = datamix.entries(rows)
        datamix.check_together([m["path"] for m in mix])
    except datamix.MixError as e:
        raise RecipeError(str(e).replace("data.mix: ", ""))
    whole = lambda w: int(w) if w == int(w) else w
    return [{"path": m["path"], **({"weight": whole(m["weight"])} if m["weight"] is not None else {})} for m in mix]


def _check_vocabulary(cache_folder: str, model: str) -> None:
    """The data must have been tokenised with a vocabulary that fits the model."""
    from bhaskera import vocab
    try:
        made_with = str(json.loads((Path(cache_folder) / "metadata.json").read_text()).get("model_name") or "")
    except (OSError, ValueError):
        made_with = ""
    problem = vocab.data_problem(cache_folder, made_with, model) if made_with else None
    if problem:
        raise RecipeError(problem)


def _checkpoint_folder(form: dict, workdir: Path, save_name: str, model: str, keep: int, full: bool, ckpt_on: bool) -> Path:
    """Where the checkpoints go. The folder can be given by the user; there must be room on the disk."""
    base = workdir / "checkpoints"
    if form.get("checkpoint_dir") not in (None, ""):
        from .. import downloads
        try:
            base = downloads.check_target(form.get("checkpoint_dir"))   # a full path the user can write to, never a system folder
        except downloads.DownloadError as e:
            raise RecipeError(str(e).replace("the folder to download into", "the folder for the checkpoints").replace("download", "save"))
    save_dir = (base / save_name).resolve()
    if ckpt_on:
        from .. import diskguard
        try:
            diskguard.require(save_dir, diskguard.checkpoint_need(model, keep, full=full)[0], "the checkpoints")
        except diskguard.DiskError as e:
            raise RecipeError(str(e))
    return save_dir


def _check_parallelism(key: str, full: bool, multimodal: bool, seq_len: int, expert: int, context: int) -> None:
    """Expert and context parallelism have several conditions; say which one is not met."""
    if expert <= 1 and context <= 1:
        return
    if key != "ddp" or full:
        raise RecipeError("expert and context parallelism work with the DDP method and a LoRA add-on: choose DDP (not QLoRA, FSDP2, HSDP or Pipeline)")
    if expert > 1 and context > 1:
        raise RecipeError("expert and context parallelism cannot be used together yet: choose one")
    if context > 1 and multimodal:
        raise RecipeError("context parallelism is for text models for now")
    if context > 1 and seq_len % context:
        raise RecipeError(f"context parallelism over {context} GPUs needs a sequence length that divides by {context}; it is {seq_len}")


def _data_section(train: str, val: Optional[str], seq_len: int, multimodal: bool, modalities: list[str], mix: Optional[list] = None) -> dict:
    data: dict[str, Any] = {"name": "local", "seq_len": seq_len, **({"mix": mix} if mix else {"tokenized_path": train})}
    if val:
        data["val_tokenized_path"] = val
    if multimodal:
        data.update({"modalities": ["text"] + modalities, "num_workers": 8, "image_workers": 8, "image_prefetch_batches": 4})
    else:
        data.update({"runtime_packing": True, "num_workers": 8, "prefetch_batches": 2})
    return data


def _model_section(model: str, method: dict, multimodal: bool) -> dict:
    section = {"name": model, "dtype": "bfloat16", "attn_impl": "flash_attention_2", "trust_remote_code": needs_remote_code(model),
               "use_liger_kernel": not multimodal, "quantization": method["quantization"]}
    if multimodal:
        section.update({"kind": "multimodal", "freeze_encoders": ["all"]})
    return section


def _lora_section(full: bool, rank: int) -> dict:
    if full:
        return {"enabled": False}
    return {"enabled": True, "r": rank, "alpha": 2 * rank, "dropout": 0.05, "target_modules": ["auto"]}


def build(form: dict, workdir: Path) -> dict:
    """The recipe as a dict, from the form; raises RecipeError. The checks run in the order the form is filled in."""
    name = _recipe_name(form)
    save_name = _save_name(form)
    key, method, kind, modalities = _choice(form)
    full = _tuning_is_full(form, key)
    if key == "custom":
        return custom(form, workdir)
    multimodal = kind == "multimodal"

    model = model_folder(form.get("model"))
    train, val, seq_len = _data_folders(form, model, multimodal)

    steps = _num(form.get("steps"), "steps", 1, 10_000_000, default=300)
    lr = _num(form.get("lr"), "learning rate", 1e-7, 1.0, integer=False, default=1e-5 if full else 1e-4)
    rank = _num(form.get("rank"), "LoRA rank", 1, 512, default=16)
    batch = _num(form.get("batch_size"), "batch size", 1, 256, default=2 if multimodal else method["batch_size"])
    accum = _num(form.get("grad_accum"), "gradient accumulation", 1, 1024, default=1)
    save_every = _num(form.get("save_every_steps"), "save every (steps)", 1, 10_000_000, default=min(500, max(20, steps // 4)))
    checkpoints_on = form.get("checkpoints", True)
    if not isinstance(checkpoints_on, bool):
        raise RecipeError("checkpoints are on or off")
    if full and not checkpoints_on:
        raise RecipeError("a full fine-tune keeps its result only in its checkpoints, so they cannot be switched off")
    keep = _num(form.get("keep_last_n"), "checkpoints to keep", 0, 1000, default=3)
    save_dir = _checkpoint_folder(form, workdir, save_name, model, keep, full, checkpoints_on)
    eval_steps = _num(form.get("eval_steps"), "evaluate every (steps)", 0, 10_000_000, default=max(1, steps // 6)) if val else 0

    recipe: dict[str, Any] = {
        "model": _model_section(model, method, multimodal),
        "data": _data_section(train, val, seq_len, multimodal, modalities, _mixed_data(form, train, model, seq_len)),
        "lora": _lora_section(full, rank),
        "training": {"batch_size": batch, "grad_accum": accum, "lr": lr, "weight_decay": 0.0, "max_steps": steps, "num_epochs": 100,
                     "warmup_steps": max(1, min(100, steps // 20)), "grad_clip": 1.0, "eval_steps": eval_steps,
                     "eval_batch_size": batch, "seed": 42, "distributed": {"strategy": method["strategy"]}},
        "checkpoint": {"enabled": checkpoints_on, "save_dir": str(save_dir), "save_interval": 1,
                       "save_every_steps": save_every, "keep_last_n": keep},
        "logging": {"tracker": "mlflow", "project": "bhaskera", "run_name": save_name, "mlflow_log_adapter": not full, "mlflow_eval_samples": 5},
        "monitoring": {"dashboard_host": "127.0.0.1"},
    }
    _set_parallelism(recipe, form, key, method, full, multimodal, seq_len, save_every)
    return finish(recipe, form, workdir)


def _set_parallelism(recipe: dict, form: dict, key: str, method: dict, full: bool, multimodal: bool, seq_len: int, save_every: int) -> None:
    """Fill in training.distributed for the chosen method, with expert or context parallelism if asked for."""
    dist = recipe["training"]["distributed"]
    if method["strategy"] == "ddp":
        dist["ddp"] = {"activation_checkpointing": True}      # off by default under DDP: a 14B model at 4096 tokens then runs out of memory

    expert = _num(form.get("expert_parallel"), "expert parallelism (GPUs per group)", 1, 4096, default=1)
    context = _num(form.get("context_parallel"), "context parallelism (GPUs per sequence)", 1, 4096, default=1)
    _check_parallelism(key, full, multimodal, seq_len, expert, context)
    if expert > 1:
        dist["expert_parallel"] = expert            # mixture-of-experts models: each GPU of a group holds 1/expert of the experts
    if context > 1:
        dist["context_parallel"] = context          # experimental: ring attention over SDPA, without packing; the job gets BHASKERA_EXPERIMENTAL=1
        recipe["model"]["attn_impl"] = "sdpa"
        recipe["data"]["runtime_packing"] = False

    if key == "fsdp":
        dist["fsdp"] = {"sharding_strategy": "FULL_SHARD", "activation_checkpointing": True}
    elif key == "hsdp":
        shard_size = _num(form.get("hsdp_shard_size"), "GPUs per shard group", 0, 4096, default=0)
        dist["fsdp"] = {"sharding_strategy": "HYBRID_SHARD", "hsdp_shard_size": shard_size, "activation_checkpointing": True}
    elif key == "pipeline":
        stages = _num(form.get("stages"), "pipeline stages", 2, 1024, default=4)
        microbatches = _num(form.get("microbatches"), "micro-batches", 1, 4096, default=2 * stages)
        dist["pipeline"] = {"stages": stages, "microbatches": microbatches, "schedule": "1f1b", "activation_checkpointing": True}
        recipe["checkpoint"]["save_interval"] = save_every


def finish(recipe: dict, form: dict, workdir: Path) -> dict:
    """The user's own settings on top, then the one thing no setting may change: the Ray Dashboard stays on this machine."""
    apply_settings(recipe, form.get("settings"))
    gpu = form.get("gpu")
    if gpu:
        _set_gpu(recipe, gpu)
    recipe.setdefault("monitoring", {})["dashboard_host"] = "127.0.0.1"
    return recipe


def _set_gpu(recipe: dict, gpu: Any) -> None:
    """The GPU type the recipe was made for, checked against the cluster profile, so Train can preselect it later."""
    if not isinstance(gpu, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", gpu):
        raise RecipeError("the GPU type is not a valid name")
    from bhaskera.launcher import cluster_profile
    try:
        cluster_profile.load().with_gpu(gpu)
    except ValueError as e:
        raise RecipeError(str(e))
    recipe.setdefault("resources", {})["gpu"] = gpu


def custom(form: dict, workdir: Path) -> dict:
    """A recipe written by hand: the YAML from the form. A copy of an existing recipe gets its own run name and checkpoint folder."""
    import yaml
    text = form.get("yaml")
    if not isinstance(text, str) or not text.strip():
        raise RecipeError("the recipe text is empty: write it, or pick a starter or one of your recipes to start from")
    if len(text) > MAX_YAML:
        raise RecipeError(f"the recipe is longer than {MAX_YAML:,} characters")
    try:
        recipe = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise RecipeError(f"the recipe is not valid YAML: {str(e).splitlines()[0] if str(e) else e}")
    if not isinstance(recipe, dict):
        raise RecipeError("the recipe must be a YAML mapping (model:, data:, training: ...)")
    values = json.dumps(recipe, default=str)
    for needle in ("<project>", "<username>", "REPLACE_", "RUN_NAME", "TOKENIZED_TRAIN", "TOKENIZED_VAL"):
        if needle in values:
            raise RecipeError(f"the recipe still has a placeholder ({needle}): put a real value there")
    name = form["name"]
    if form.get("copy") or form.get("save_name"):         # a copy, or a name given for the trained model: its own run name and folder
        save_name = _save_name(form)
        recipe.setdefault("logging", {})["run_name"] = save_name
        ck = recipe.setdefault("checkpoint", {})
        parent = Path(ck["save_dir"]).parent if form.get("save_name") and ck.get("save_dir") and not form.get("copy") else workdir / "checkpoints"
        ck["save_dir"] = str((parent / save_name).resolve())
    return finish(recipe, form, workdir)


# What every setting is called, its type and what it does, taken from bhaskera.config so the page and the loader cannot drift apart.

def _comments(cls) -> dict:
    """{field: the comment written next to it in the source}."""
    import inspect
    out: dict = {}
    pending: list[str] = []
    for line in inspect.getsource(cls).splitlines():
        t = line.strip()
        if not t:
            pending = []
        elif t.startswith("#"):
            if "──" not in t:
                pending.append(t.lstrip("# ").strip())
        else:
            m = re.match(r"(\w+)\s*:", t)
            if m and not t.startswith(("class ", "def ", '"""')):
                trailing = t.split("#", 1)[1].strip() if "#" in t else ""
                text = " ".join(pending + ([trailing] if trailing else [])).strip()
                if text:
                    cut = text[:240]
                    out[m.group(1)] = cut if len(text) <= 240 else (cut[:cut.rfind(". ") + 1] if ". " in cut else cut.rstrip() + " …")
            pending = []
    return out


def _kind_of(tp) -> str:
    import typing
    origin = typing.get_origin(tp)
    if origin is typing.Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _kind_of(args[0]) if len(args) == 1 else "text-or-list"
    if tp is bool:
        return "bool"
    if tp is int:
        return "int"
    if tp is float:
        return "float"
    if tp is str:
        return "str"
    if origin is list or tp is list:
        return "list"
    if origin is dict or tp is dict:
        return "dict"
    return "str"


def _walk(cls, prefix: str, hints_of, out: dict) -> None:
    import dataclasses
    hints = hints_of(cls)
    notes = _comments(cls)
    for f in dataclasses.fields(cls):
        tp = hints[f.name]
        if dataclasses.is_dataclass(tp):
            _walk(tp, f"{prefix}{f.name}.", hints_of, out)
            continue
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        out[f"{prefix}{f.name}"] = {"key": f"{prefix}{f.name}", "type": _kind_of(tp), "default": default, "optional": type(None) in getattr(tp, "__args__", ()),
                                    "help": notes.get(f.name, "")}


def fields() -> dict:
    """{dotted key: {type, default, help}} for every setting of a recipe."""
    import typing
    from bhaskera.config import Config
    out: dict = {}
    _walk(Config, "", typing.get_type_hints, out)
    return out


def schema() -> list[dict]:
    """The settings grouped by section (``training.distributed.fsdp``), in the order of the config file."""
    groups: dict = {}
    for k, f in fields().items():
        groups.setdefault(k.rsplit(".", 1)[0], []).append({**f, "name": k.rsplit(".", 1)[1]})
    return [{"section": s, "fields": fs} for s, fs in groups.items()]


def _to_bool(value):
    if isinstance(value, bool):
        return value
    low = str(value).lower()
    if low in ("true", "yes", "on", "1"):
        return True
    if low in ("false", "no", "off", "0"):
        return False
    raise ValueError


def _to_int(value):
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError
    return int(value)


def _to_float(value):
    if isinstance(value, bool):
        raise ValueError
    return float(value)


def _comma_list(value) -> list:
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _to_list(value):
    return value if isinstance(value, list) else _comma_list(value)


def _to_text_or_list(value):
    """One word stays text, several words separated by commas become a list."""
    if isinstance(value, list):
        return value
    parts = _comma_list(value)
    if len(parts) > 1:
        return parts
    return parts[0] if parts else None


def _to_dict(value):
    if isinstance(value, dict):
        return value
    parsed = json.loads(str(value))
    if not isinstance(parsed, dict):
        raise ValueError
    return parsed


def _to_text(value):
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise ValueError
    return str(value)


_CONVERTERS = {"bool": _to_bool, "int": _to_int, "float": _to_float, "list": _to_list,
               "text-or-list": _to_text_or_list, "dict": _to_dict}
_EXPECTED = {"bool": "true or false", "int": "a whole number", "float": "a number",
             "dict": 'a JSON object like {"a": "b"}', "list": "a comma-separated list"}


def _coerce(key: str, f: dict, value):
    """The value typed into the form, as the type the setting has (empty means "not set": None)."""
    kind = f["type"]
    if isinstance(value, str):
        value = value.strip()
    if value in (None, ""):
        return None
    try:
        return _CONVERTERS.get(kind, _to_text)(value)
    except (ValueError, TypeError):
        raise RecipeError(f"{key} must be {_EXPECTED.get(kind, 'text')}")


def apply_settings(recipe: dict, settings) -> None:
    """Set each dotted key of ``settings`` in the recipe; an empty value leaves the recipe's own value. Unknown keys are refused."""
    if not settings:
        return
    if not isinstance(settings, dict) or len(settings) > MAX_SETTINGS:
        raise RecipeError("the settings could not be read")
    known = fields()
    for key, value in settings.items():
        f = known.get(key)
        if f is None:
            import difflib
            near = difflib.get_close_matches(str(key), list(known), n=1, cutoff=0.6)
            raise RecipeError(f"'{key}' is not a recipe setting" + (f" (did you mean '{near[0]}'?)" if near else ""))
        if isinstance(value, str) and len(value) > 4000:
            raise RecipeError(f"{key} is too long")
        v = _coerce(key, f, value)
        if v is None:
            continue
        node = recipe
        parts = key.split(".")
        for p in parts[:-1]:
            nxt = node.get(p)
            if not isinstance(nxt, dict):
                nxt = node[p] = {}
            node = nxt
        node[parts[-1]] = v


def render(recipe: dict, note: str = "") -> str:
    import yaml
    head = ["# Written by the ExaAI dashboard (Create a recipe). Edit it freely: the job reads it again every time it starts.",
            "# Run it with:  ./submit.sh recipes/<this file> <nodes> <hours>"]
    if note:
        head.append(f"# {note}")
    return "\n".join(head) + "\n" + yaml.safe_dump(recipe, sort_keys=False, default_flow_style=False)


def validate(text: str) -> None:
    """Load the recipe with the training job's own loader; any problem or ignored option is an error."""
    import tempfile
    from bhaskera.config import load_config_checked
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(text)
        tmp = f.name
    try:
        _cfg, unknown = load_config_checked(tmp)
    except Exception as e:
        raise RecipeError(f"the recipe does not load: {e}")
    finally:
        os.unlink(tmp)
    if unknown:
        raise RecipeError("the recipe has options that do nothing: " + "; ".join(unknown))
    from bhaskera.mm_settings import check_multimodal_settings     # reads the config only: no torch, so the page answers at once
    try:
        check_multimodal_settings(_cfg)
    except ValueError as e:
        raise RecipeError(str(e))


def write(recipes_dir: Path, name: str, text: str) -> Path:
    """Write recipes/<name>.yaml; never over an existing file."""
    recipes_dir.mkdir(parents=True, exist_ok=True)
    path = recipes_dir / f"{name}.yaml"
    try:
        with open(path, "x") as f:
            f.write(text)
    except FileExistsError:
        raise RecipeError(f"recipes/{name}.yaml exists already: pick another name, or edit that file")
    return path


PICTURE_PROMPT = "What is in this picture? Answer with its class name only."


def _class_names(path) -> Optional[list]:
    """The class names of a Hugging Face image-classification Parquet file (an image column and a ClassLabel "label"), or None."""
    f = Path(path) if path else None
    if not f or not f.is_file() or not f.name.endswith(".parquet"):
        return None
    try:
        import pyarrow.parquet as pq
        meta = pq.read_schema(f).metadata or {}
        feats = json.loads(meta.get(b"huggingface", b"{}")).get("info", {}).get("features", {})
    except Exception:
        return None
    lab, img = feats.get("label") or {}, feats.get("image") or {}
    if img.get("_type") == "Image" and lab.get("_type") == "ClassLabel" and lab.get("names"):
        return [str(n) for n in lab["names"]]
    return None


def _picture_lists(name, train, val, test, workdir: Path, multi: bool):
    """Pictures sorted into one folder per class cannot be read as rows. Write each part as a JSONL list
    ({"image": path, "label": class}) under data/_rows/<name>/ and tokenise that. A dataset folder holding
    train / validation / test class folders gives each part its own list. Returns (train, val, test, pictures)."""
    from bhaskera import dataparts
    if train and Path(train).is_dir() and not dataparts.is_class_folder(train):
        try:
            found = dataparts.find(train)
        except dataparts.PartsError:
            found = {}
        if found.get("train") and dataparts.is_class_folder(found["train"]):
            train, val, test = found["train"], val or found.get("val"), test or found.get("test")
    paths = {"train": train, "validation": val, "test": test}
    if not any(p and Path(p).is_dir() and dataparts.is_class_folder(p) for p in paths.values()):
        return train, val, test, False
    if not multi:
        raise RecipeError("these are pictures in class folders: choose a multimodal model to tokenise them")
    out = Path(workdir) / "data" / "_rows" / name
    out.mkdir(parents=True, exist_ok=True)
    for key, p in paths.items():
        if not p:
            continue
        if not (Path(p).is_dir() and dataparts.is_class_folder(p)):
            raise RecipeError(f"{p} is not a folder of pictures in class folders like the training data: give the same kind for every part")
        rows = dataparts.picture_rows(p)
        if not rows:
            raise RecipeError(f"{p} has no pictures")
        f = out / f"{key}.jsonl"
        with open(f, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        paths[key] = str(f)
    return paths["train"], paths["validation"], paths["test"], True


def tokenize_recipe(form: dict, workdir: Path) -> tuple[str, str]:
    """(file name, text) of a recipe that tokenises raw JSONL data; raises RecipeError."""
    name = form.get("name")
    if not isinstance(name, str) or not NAME.match(name):
        raise RecipeError("the name is letters, digits, - and _, starting with a letter")
    model = model_folder(form.get("model"))
    fmt = form.get("format") or "chatml"
    multi = form.get("model_kind") == "multimodal"
    if multi:
        from bhaskera.data import mm_formats
        if fmt not in mm_formats.FORMATS:
            raise RecipeError("the data format of a multimodal model is one of " + ", ".join(mm_formats.FORMATS))
    elif fmt not in FORMATS:
        raise RecipeError("the data format is one of chatml, alpaca, sharegpt, prompt_completion, dolly, qa, scored_response, tool_calling, reasoning")

    def raw(value, what, required):
        if not value:
            if required:
                raise RecipeError(f"{what} is missing")
            return None
        p = Path(str(value)).expanduser()
        if not p.is_absolute() or not (p.is_file() or p.is_dir()):
            raise RecipeError(f"{what} {value} must be a full path to a file or folder that exists")
        return str(p.resolve())

    train, val = raw(form.get("train_path"), "the training data file", True), raw(form.get("val_path"), "the validation data file", False)
    test = raw(form.get("test_path"), "the test data file", False)
    train, val, test, pictures = _picture_lists(name, train, val, test, workdir, multi)
    label_names = _class_names(train) if multi and not pictures else None
    if pictures or label_names:
        fmt = "caption"                      # the class name is the answer the model learns to give
    seq_len = _num(form.get("seq_len"), "sequence length", 128, 262144, default=1280 if multi else 4096)
    data: dict[str, Any] = {"name": "local", "format": fmt, "train_path": train, **({"val_path": val} if val else {}), **({"test_path": test} if test else {}),
                            "seq_len": seq_len,
                            "cache_dir": str((workdir / "cache").resolve()), "num_workers": 8, "tokenize_batch_size": 32,
                            "tokenize_compression": "snappy"}
    if multi:
        raw_mods = ["image"] if form.get("modalities") is None else form.get("modalities")      # an empty list is an error below, not a silent "image"
        mods = [m for m in MODALITIES if m in (raw_mods if isinstance(raw_mods, list) else [raw_mods])]
        if not mods:
            raise RecipeError("choose what the data holds: image, video and audio (any of them)")
        data["modalities"] = ["text"] + mods
        if "image" in mods:
            data["image_max_pixels"] = 1048576     # the sample configs' budget: at most 1024 visual tokens an image, so rows fit seq_len
        root = raw(form.get("media_root"), "the media folder", False)
        if root:
            data["media_root"] = root
        # Pictures, video or audio kept inside the data file (Hugging Face Parquet) are written out here once, for training to read.
        data["format_options"] = {"media_dir": str((workdir / "data" / "media" / name).resolve())}
        if pictures or label_names:
            data["format_options"].update({"caption_field": "label", "prompt": PICTURE_PROMPT})
        if label_names:
            data["format_options"]["label_names"] = label_names
        data["loss_on"] = "assistant"
    import yaml
    text = ("# Written by the ExaAI dashboard (Prepare data): tokenises your files once. The training recipe then uses the cache it makes.\n"
            + yaml.safe_dump({"model": {"name": model, "trust_remote_code": needs_remote_code(model), **({"kind": "multimodal"} if multi else {})}, "data": data}, sort_keys=False))
    return f"tokenize-{name}.yaml", text
