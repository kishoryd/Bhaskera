"""Export a trained model as an ordinary Hugging Face model folder, so any tool can load it (vLLM, llama.cpp converters, ``transformers``).

    python -m bhaskera.launcher.export merge   --run <run id | name@alias> --out <folder>      # LoRA / QLoRA: adapter merged into the base model
    python -m bhaskera.launcher.export merge   --model <base model folder> --adapter <adapter folder> --out <folder>
    python -m bhaskera.launcher.export adapter --checkpoint <save_dir | step_N> --config <training yaml> --out <adapter folder>
    python -m bhaskera.launcher.export full    --run <run id | name@alias> --out <folder>      # full fine-tuning
    python -m bhaskera.launcher.export full    --checkpoint <save_dir | step_N> --config <training yaml> --out <folder>

``merge`` adds the adapter's change to every adapted weight (W + alpha/r x B A) one weight file at a time, so it needs memory for one
file (a few GB), not for the model, and works for a 235 B model on a login node. The result has the same files, names and
``config.json`` as the base model, plus its tokenizer, and loads with ``AutoModelForCausalLM.from_pretrained(<folder>)``. A QLoRA run
trained against 4-bit weights; the merge goes into the 16-bit original, which is what everything downstream expects and differs from
the 4-bit model by the (small) quantisation error: ``--check`` compares the answers of both on a prompt when the model is small enough.

``full`` turns the sharded checkpoint of a full fine-tuning run into the same kind of folder: every tensor the checkpoint holds replaces
the base model's, in groups so that memory stays bounded; tensors the checkpoint lacks (frozen parts) are copied from the base.
``adapter`` writes the LoRA tensors of a sharded checkpoint, or of a pipeline checkpoint, as a standard PEFT adapter folder.
"""
from __future__ import annotations

from bhaskera import paths

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

WEIGHT_FILES = re.compile(r"\.(safetensors|bin|pt|pth)$|\.index\.json$")
SHARD = re.compile(r"\.safetensors$")
_STEP = re.compile(r"step_(\d+)$")
GROUP_BYTES = 4 << 30                     # `full`: tensors loaded from the checkpoint at one time


class ExportError(Exception):
    """A problem the user can fix, in words."""


def latest_checkpoint(path: str) -> str:
    if _STEP.search(path.rstrip("/")):
        return path
    done = [d for d in os.listdir(path) if _STEP.search(d) and os.path.exists(os.path.join(path, d, ".complete"))]
    if not done:
        raise ExportError(f"no completed step_* checkpoint under {path}")
    return os.path.join(path, max(done, key=lambda d: int(_STEP.search(d).group(1))))


def all_checkpoints(path: str) -> list:
    """Every completed step_* checkpoint under path, oldest first."""
    done = [d for d in os.listdir(path) if _STEP.search(d) and os.path.exists(os.path.join(path, d, ".complete"))]
    if not done:
        raise ExportError(f"no completed step_* checkpoint under {path}")
    return [os.path.join(path, d) for d in sorted(done, key=lambda d: int(_STEP.search(d).group(1)))]


def base_model_of(config_yaml: str) -> str:
    import yaml
    cfg = yaml.safe_load(open(config_yaml))
    try:
        return cfg["model"]["name"]
    except (KeyError, TypeError):
        raise ExportError(f"{config_yaml} has no model.name")


def resolve_source(args) -> tuple[str, str]:
    """(base model folder, adapter folder) from --run or from --model and --adapter."""
    if getattr(args, "run", None):
        from .evaluate import EvalError, from_run, resolve_run
        store = args.store or paths.mlflow_store()
        try:
            return from_run(store, resolve_run(store, args.run))
        except EvalError as e:
            raise ExportError(str(e))
    if not (args.model and args.adapter):
        raise ExportError("give --run <run id or name@alias>, or both --model <base folder> and --adapter <adapter folder>")
    return args.model, args.adapter


def _weight_files(model_dir: Path) -> list[Path]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise ExportError(f"{model_dir} has no .safetensors weight files (only safetensors models can be merged; convert the base model first)")
    return files


def adapter_settings(adapter_dir: Path) -> dict:
    cfg_file = adapter_dir / "adapter_config.json"
    if not cfg_file.is_file():
        raise ExportError(f"{adapter_dir} has no adapter_config.json")
    cfg = json.loads(cfg_file.read_text())
    if cfg.get("use_dora"):
        raise ExportError("this adapter uses DoRA, which the merge does not support yet")
    r = int(cfg.get("r") or 0)
    if r <= 0:
        raise ExportError("adapter_config.json has no rank r")
    alpha = float(cfg.get("lora_alpha") or r)
    scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    return {"r": r, "alpha": alpha, "scale": scale}


_PREFIXES = ("base_model.model.",)


def _strip(name: str) -> str:
    for p in _PREFIXES:
        if name.startswith(p):
            name = name[len(p):]
    return name.replace("._checkpoint_wrapped_module", "").replace("._orig_mod", "")


def load_adapter(adapter_dir: Path) -> tuple[dict, dict]:
    """({module path: (A, B)}, {tensor name: replacement}) from an adapter folder (PEFT names)."""
    from safetensors.torch import load_file
    f = adapter_dir / "adapter_model.safetensors"
    if not f.is_file():
        raise ExportError(f"{adapter_dir} has no adapter_model.safetensors")
    pairs: dict[str, dict] = {}
    replace: dict[str, Any] = {}
    for key, tensor in load_file(str(f)).items():
        name = _strip(key)
        m = re.match(r"(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$", name)
        if m:
            pairs.setdefault(m.group(1), {})[m.group(2)] = tensor
            continue
        m = re.match(r"(.+)\.modules_to_save\.[^.]+\.(.+)$", name)
        if m:
            replace[f"{m.group(1)}.{m.group(2)}"] = tensor
            continue
        raise ExportError(f"adapter tensor '{key}' is not a LoRA weight the merge understands")
    bad = [k for k, v in pairs.items() if set(v) != {"A", "B"}]
    if bad:
        raise ExportError(f"adapter has an incomplete LoRA pair for {bad[0]}")
    return {k: (v["A"], v["B"]) for k, v in pairs.items()}, replace


def merge(model_dir: str | Path, adapter_dir: str | Path, out_dir: str | Path, progress=print) -> dict:
    """Write ``out_dir``: the base model with the adapter added to its weights. Returns what was done."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    model_dir, adapter_dir, out_dir = Path(model_dir), Path(adapter_dir), Path(out_dir)
    if out_dir.resolve() == model_dir.resolve():
        raise ExportError("--out must be a new folder, not the base model's")
    settings = adapter_settings(adapter_dir)
    pairs, replace = load_adapter(adapter_dir)
    files = _weight_files(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{path}.weight" for path in pairs}
    found: set[str] = set()
    replaced: set[str] = set()
    for n, f in enumerate(files, 1):
        tensors: dict[str, Any] = {}
        with safe_open(str(f), framework="pt") as sf:
            meta = sf.metadata() or {}
            for name in sf.keys():
                w = sf.get_tensor(name)
                if name in wanted:
                    a, b = pairs[name[: -len(".weight")]]
                    delta = (b.to(torch.float32) @ a.to(torch.float32)) * settings["scale"]
                    if delta.shape != w.shape:
                        raise ExportError(f"{name}: the adapter's change is {tuple(delta.shape)} but the weight is {tuple(w.shape)}: wrong base model for this adapter?")
                    w = (w.to(torch.float32) + delta).to(w.dtype)
                    found.add(name)
                elif name in replace:
                    w = replace[name].to(w.dtype)
                    replaced.add(name)
                tensors[name] = w.contiguous()
        save_file(tensors, str(out_dir / f.name), metadata={"format": "pt", **{k: v for k, v in meta.items() if k != "format"}})
        progress(f"  {n}/{len(files)} {f.name}")
        del tensors
    missing = sorted(wanted - found)
    if missing:
        raise ExportError(f"the adapter changes {len(missing)} weights the base model does not have (e.g. {missing[0]}): wrong base model for this adapter?")
    for name in sorted(set(replace) - replaced):
        raise ExportError(f"the adapter replaces {name}, which the base model does not have")
    copied = copy_support_files(model_dir, out_dir)
    info = {"base_model": str(model_dir), "adapter": str(adapter_dir), "rank": settings["r"], "alpha": settings["alpha"],
            "merged_weights": len(found), "replaced_weights": len(replaced), "weight_files": len(files), "files_copied": copied}
    (out_dir / "export_info.json").write_text(json.dumps(info, indent=1))
    return info


def copy_support_files(model_dir: Path, out_dir: Path) -> list[str]:
    """config, tokenizer, chat template, generation config and everything else that is not a weight file."""
    copied = []
    for f in sorted(model_dir.iterdir()):
        if f.is_file() and not WEIGHT_FILES.search(f.name) and f.name != "export_info.json":
            shutil.copy2(f, out_dir / f.name)
            copied.append(f.name)
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        shutil.copy2(index, out_dir / index.name)
        copied.append(index.name)
    return copied


def check_merge(model_dir: str | Path, adapter_dir: str | Path, out_dir: str | Path, prompt: str = "The capital of France is",
                tolerance: float = 0.05) -> dict:
    """Compare the next-token scores of base + adapter (PEFT) with the merged folder on one prompt. Needs the model in memory."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        ids = dict(AutoTokenizer.from_pretrained(out_dir)(prompt, return_tensors="pt"))
    except Exception:                                        # no usable tokenizer in the folder: a fixed few token ids still compare the models
        ids = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    dtype = torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype)
    peft = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    with torch.no_grad():
        ref = peft(**ids).logits[0, -1].float()
    del peft, base
    merged = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=dtype).eval()
    with torch.no_grad():
        got = merged(**ids).logits[0, -1].float()
    diff = (ref - got).abs().max().item()
    spread = (ref.max() - ref.min()).item() or 1.0
    return {"max_logit_difference": round(diff, 4), "relative": round(diff / spread, 5), "same_top_token": bool(ref.argmax() == got.argmax()),
            "ok": diff / spread <= tolerance and bool(ref.argmax() == got.argmax())}


def _dcp_meta(model_dir: str):
    import torch.distributed.checkpoint as dcp
    reader = dcp.FileSystemReader(model_dir)
    return reader, reader.read_metadata().state_dict_metadata


def _norm(key: str) -> str:
    return key.replace("._checkpoint_wrapped_module", "").replace("._orig_mod", "")


def read_lora_tensors(model_dir: str) -> dict:
    """Every tensor whose key contains lora_, read straight from the DCP shards (``model.`` prefix of the saved state removed)."""
    import torch
    import torch.distributed.checkpoint as dcp
    reader, meta = _dcp_meta(model_dir)
    keys = [k for k in meta if "lora_" in k]
    if not keys:
        raise ExportError(f"no lora_ tensors in {model_dir}: was this run trained with lora.enabled?")
    state = {k: torch.empty(meta[k].size, dtype=meta[k].properties.dtype) for k in keys}
    dcp.load(state, storage_reader=reader)
    return {(k[len("model."):] if k.startswith("model.") else k): v for k, v in state.items()}


def read_pipeline_lora(ckpt: str, stages: int = 0) -> dict:
    """The LoRA tensors of a pipeline checkpoint: one file per stage, already under the whole model's names."""
    import torch
    files = sorted(Path(ckpt).glob("lora_stage*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    numbers = [int(re.search(r"(\d+)", p.stem).group(1)) for p in files]
    if numbers != list(range(stages or len(files))):
        raise ExportError(f"{ckpt} lacks the file of a stage (found stages {', '.join(map(str, numbers))})")
    state: dict = {}
    for f in files:
        state.update(torch.load(f, map_location="cpu", weights_only=True))
    lora = {f"base_model.model.{k}": v for k, v in state.items() if "lora_" in k}
    if not lora:
        raise ExportError(f"no LoRA tensors in {ckpt}")
    if len(lora) < len(state):
        raise ExportError("this run also trained the router of a mixture-of-experts model (lora.freeze_router: false), which an adapter cannot hold")
    return lora


def is_pipeline(ckpt: str) -> bool:
    return any(Path(ckpt).glob("lora_stage*.pt"))


def to_peft_keys(state: dict) -> dict:
    """model-state-dict names -> PEFT adapter-file names (the adapter name is dropped, wrappers removed)."""
    out = {}
    for k, v in state.items():
        k = k.replace("._checkpoint_wrapped_module", "").replace("._orig_mod", "")
        k = re.sub(r"\.lora_([AB])\.[^.]+\.weight$", r".lora_\1.weight", k)
        out[k] = v.contiguous()
    return out


def target_module_paths(peft_state: dict) -> list[str]:
    paths_ = set()
    for k in peft_state:
        m = re.match(r"(?:base_model\.model\.)?(.+)\.lora_[AB]\.weight$", k)
        if m:
            paths_.add(m.group(1))
    return sorted(paths_)


def export_adapter(checkpoint: str, config_yaml: str, out: str, progress=print) -> dict:
    import yaml
    cfg = yaml.safe_load(open(config_yaml))
    lora, base = cfg.get("lora", {}), cfg["model"]["name"]
    ckpt = latest_checkpoint(checkpoint)
    meta_path = os.path.join(ckpt, "meta.json")
    step = json.load(open(meta_path))["step"] if os.path.exists(meta_path) else int(_STEP.search(ckpt.rstrip("/")).group(1))
    progress(f"checkpoint {ckpt} (step {step})")
    state = to_peft_keys(read_pipeline_lora(ckpt) if is_pipeline(ckpt) else read_lora_tensors(os.path.join(ckpt, "model")))
    info = write_adapter(state, out, base, lora, step)
    info["checkpoint"] = ckpt
    with open(os.path.join(out, "export_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def write_adapter(state: dict, out: str, base: str, lora: dict, step: int) -> dict:
    """A PEFT adapter folder from LoRA tensors under PEFT's names. ``lora``: r, alpha and dropout of the recipe."""
    import torch
    from safetensors.torch import save_file
    targets = target_module_paths(state)
    n_params = sum(v.numel() for v in state.values())
    bad = [k for k, v in state.items() if not torch.isfinite(v.float()).all()]
    if bad:
        raise ExportError(f"non-finite LoRA tensors: {bad[:3]}")
    from peft import LoraConfig
    os.makedirs(out, exist_ok=True)
    save_file({k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v for k, v in state.items()}, os.path.join(out, "adapter_model.safetensors"))
    LoraConfig(r=int(lora.get("r", 16)), lora_alpha=int(lora.get("alpha", 32)), lora_dropout=float(lora.get("dropout", 0.0)), bias="none",
               target_modules=targets, base_model_name_or_path=base).save_pretrained(out)
    return {"step": step, "tensors": len(state), "parameters": n_params, "modules": len(targets)}


def export_full(checkpoint: str, model_dir: str | Path, out_dir: str | Path, progress=print, group_bytes: int = GROUP_BYTES) -> dict:
    """The sharded checkpoint of a full fine-tuning run as a Hugging Face folder with the base model's file layout."""
    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors import safe_open
    from safetensors.torch import save_file
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    if out_dir.resolve() == model_dir.resolve():
        raise ExportError("--out must be a new folder, not the base model's")
    ckpt = latest_checkpoint(checkpoint)
    if is_pipeline(ckpt):
        raise ExportError("the pipeline method trains an adapter, not the whole model: use `export adapter`, then `export merge`")
    reader, meta = _dcp_meta(os.path.join(ckpt, "model"))
    normal: dict[str, str] = {}
    for key in meta:
        k = key[len("model."):] if key.startswith("model.") else key
        normal[_norm(k)] = key
    files = _weight_files(model_dir)
    if any("lora_" in k for k in normal):
        raise ExportError("this checkpoint holds an adapter, not the whole model: use `export adapter`, then `export merge`")
    out_dir.mkdir(parents=True, exist_ok=True)
    experts = _StackedExperts(normal, meta, reader)
    used: set[str] = set()
    from_ckpt = from_base = 0
    for n, f in enumerate(files, 1):
        with safe_open(str(f), framework="pt") as sf:
            names = list(sf.keys())
            fmeta = sf.metadata() or {}
            tensors: dict[str, Any] = {}
            take = [nm for nm in names if nm in normal]
            batch: list[str] = []
            size = 0
            def flush(tensors=tensors):
                nonlocal batch, size
                if not batch:
                    return
                state = {normal[nm]: torch.empty(meta[normal[nm]].size, dtype=meta[normal[nm]].properties.dtype) for nm in batch}
                dcp.load(state, storage_reader=reader)
                for nm in batch:
                    t = state[normal[nm]]
                    ref = sf.get_slice(nm)
                    if tuple(t.shape) != tuple(ref.get_shape()):
                        raise ExportError(f"{nm}: checkpoint shape {tuple(t.shape)} differs from the base model's {tuple(ref.get_shape())}: wrong base model?")
                    tensors[nm] = t.to(_DTYPES.get(ref.get_dtype(), t.dtype)).contiguous()
                    used.add(nm)
                batch, size = [], 0
            for nm in names:
                if nm in normal:
                    nbytes = 1
                    for d in meta[normal[nm]].size:
                        nbytes *= d
                    nbytes *= meta[normal[nm]].properties.dtype.itemsize
                    if size + nbytes > group_bytes:
                        flush()
                    batch.append(nm)
                    size += nbytes
                elif experts.holds(nm):
                    ref = sf.get_slice(nm)
                    t = experts.get(nm)
                    if tuple(t.shape) != tuple(ref.get_shape()):
                        raise ExportError(f"{nm}: checkpoint shape {tuple(t.shape)} differs from the base model's {tuple(ref.get_shape())}: wrong base model?")
                    tensors[nm] = t.to(_DTYPES.get(ref.get_dtype(), t.dtype)).clone().contiguous()
                    from_ckpt += 1
                else:
                    tensors[nm] = sf.get_tensor(nm).contiguous()
                    from_base += 1
            flush()
            from_ckpt += len(take)
        save_file(tensors, str(out_dir / f.name), metadata={"format": "pt", **{k: v for k, v in fmeta.items() if k != "format"}})
        progress(f"  {n}/{len(files)} {f.name}")
        del tensors
    unused = sorted(k for k in normal if k not in used and k not in experts.used)
    if from_ckpt == 0:
        raise ExportError("no tensor of the checkpoint matches the base model's names: wrong base model?")
    lost = [k for k in unused if not (k == "lm_head.weight" and _tied(model_dir))]
    if lost:                                   # a model with some weights trained and some not would look fine and answer badly
        raise ExportError(f"{len(lost)} trained weights have no place in the base model's files (e.g. {lost[0]}): wrong base model, or a model type "
                          "the export does not know yet")
    copied = copy_support_files(model_dir, out_dir)
    info = {"base_model": str(model_dir), "checkpoint": ckpt, "from_checkpoint": from_ckpt, "from_base": from_base,
            "checkpoint_tensors_not_in_base": unused[:10], "files_copied": copied}
    (out_dir / "export_info.json").write_text(json.dumps(info, indent=1))
    return info


def _tied(model_dir: Path) -> bool:
    """Whether the model uses its input embedding as output layer too, so its files have no lm_head."""
    try:
        cfg = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return bool(cfg.get("tie_word_embeddings", (cfg.get("text_config") or {}).get("tie_word_embeddings", False)))


class _StackedExperts:
    """transformers 5 trains the experts of a layer as one stacked tensor (gate and up joined), while model files keep them one by one."""

    _ONE = re.compile(r"(.+\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

    def __init__(self, normal: dict, meta: dict, reader):
        self.normal, self.meta, self.reader = normal, meta, reader
        self.used: set[str] = set()
        self._name, self._tensor = "", None

    def _place(self, name: str):
        m = self._ONE.match(name)
        if not m:
            return None
        stacked = f"{m.group(1)}.{'down_proj' if m.group(3) == 'down_proj' else 'gate_up_proj'}"
        return (stacked, int(m.group(2)), m.group(3)) if stacked in self.normal else None

    def holds(self, name: str) -> bool:
        return self._place(name) is not None

    def get(self, name: str):
        import torch
        import torch.distributed.checkpoint as dcp
        stacked, e, part = self._place(name)
        if stacked != self._name:                       # the experts of a layer follow each other: keep one layer in memory
            key = self.normal[stacked]
            state = {key: torch.empty(self.meta[key].size, dtype=self.meta[key].properties.dtype)}
            dcp.load(state, storage_reader=self.reader)
            self._name, self._tensor = stacked, state[key]
            self.used.add(stacked)
        t = self._tensor[e]
        half = t.shape[0] // 2
        return t if part == "down_proj" else t[:half] if part == "gate_proj" else t[half:]


def _dtype_table() -> dict:
    import torch
    return {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class _LazyDtypes(dict):
    def get(self, k, default=None):
        if not self:
            self.update(_dtype_table())
        return super().get(k, default)


_DTYPES = _LazyDtypes()


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Export a trained model as a Hugging Face model folder.", formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    m = sub.add_parser("merge", help="LoRA / QLoRA adapter merged into the base model")
    m.add_argument("--run", help="an MLflow run id or a registry name (name, name:3, name@champion)")
    m.add_argument("--model", help="base model folder (with --adapter)")
    m.add_argument("--adapter", help="adapter folder (with --model)")
    m.add_argument("--out", required=True, help="folder to write")
    m.add_argument("--store", help="MLflow store (default: the usual one)")
    m.add_argument("--check", action="store_true", help="afterwards compare answers of base + adapter and the merged folder (loads both: small models only)")
    a = sub.add_parser("adapter", help="LoRA tensors of a sharded checkpoint as a PEFT adapter folder")
    a.add_argument("--checkpoint", required=True, help="the run's checkpoint folder (checkpoint.save_dir)")
    a.add_argument("--config", required=True, help="the recipe the run used")
    a.add_argument("--out", required=True, help="folder to write")
    a.add_argument("--all", action="store_true", help="every completed checkpoint, each into <out>/step_N (default: the newest)")
    f = sub.add_parser("full", help="full fine-tuning checkpoint as a Hugging Face folder")
    f.add_argument("--run", help="an MLflow run id or a registry name (instead of --checkpoint)")
    f.add_argument("--store", help="MLflow store (default: the usual one)")
    f.add_argument("--checkpoint", help="the run's checkpoint folder (checkpoint.save_dir)")
    f.add_argument("--config", help="the training yaml (names the base model)")
    f.add_argument("--model", help="base model folder (instead of --config)")
    f.add_argument("--out", required=True, help="folder to write")
    f.add_argument("--all", action="store_true", help="every completed checkpoint, each into <out>/step_N (default: the newest)")
    args = p.parse_args(argv)
    try:
        if args.action == "merge":
            whole = _full_run(args)
            if whole:                                      # every weight was trained: nothing to merge, the model is written as it is
                return _export_run(whole, args)
            model, adapter = resolve_source(args)
            print(f"merging {adapter} into {model}")
            info = merge(model, adapter, args.out)
            if getattr(args, "run", None):
                try:  # remember which trained run this full model came from (the Models page links them)
                    info_file = Path(args.out) / "export_info.json"
                    info_file.write_text(json.dumps({**info, "run": args.run}, indent=1))
                except OSError:
                    pass
            print(f"wrote {args.out}: {info['merged_weights']} weights merged (rank {info['rank']}), {info['weight_files']} weight files, "
                  f"tokenizer and config copied")
            if args.check:
                r = check_merge(model, adapter, args.out)
                print(f"check: max logit difference {r['max_logit_difference']} ({r['relative']:.2%} of the spread), "
                      f"same top token: {r['same_top_token']} -> {'ok' if r['ok'] else 'DIFFERENT: look before using it'}")
                return 0 if r["ok"] else 2
        elif args.action == "adapter":
            for ck, out in _targets(args):
                info = export_adapter(ck, args.config, out)
                print(f"wrote {out}: {info['tensors']} tensors, {info['parameters']:,} parameters, {info['modules']} adapted modules (step {info['step']})")
        else:
            if args.run:
                whole = _full_run(args)
                if not whole:
                    raise ExportError("this run trained an adapter: use `export merge --run`")
                return _export_run(whole, args)
            if not args.checkpoint:
                raise ExportError("give --run <run id or name@alias>, or --checkpoint <checkpoint folder>")
            model = args.model or (base_model_of(args.config) if args.config else None)
            if not model:
                raise ExportError("give --config <training yaml> or --model <base model folder>")
            for ck, out in _targets(args):
                info = export_full(ck, model, out)
                print(f"wrote {out}: {info['from_checkpoint']} tensors from the checkpoint, {info['from_base']} from the base model")
    except ExportError as e:
        print(f"error: {e}")
        return 1
    return 0


def _full_run(args) -> Optional[Path]:
    """The MLflow folder of --run when that run trained every weight, else None."""
    if not getattr(args, "run", None):
        return None
    from . import fullmodel
    from .evaluate import EvalError, resolve_run
    store = args.store or paths.mlflow_store()
    try:
        run_id = resolve_run(store, args.run)
    except EvalError as e:
        raise ExportError(str(e))
    hit = next(iter(Path(store).glob(f"*/{run_id}/meta.yaml")), None)
    if hit is None or (hit.parent / "artifacts" / "adapter" / "adapter_config.json").exists() or not fullmodel.trains_everything(hit.parent):
        return None
    return hit.parent


def _export_run(run_dir: Path, args) -> int:
    from . import fullmodel
    steps = fullmodel.steps(run_dir)
    if not steps:
        raise ExportError(f"this run trained the whole model, and its checkpoint is not in {fullmodel.save_dir(run_dir) or 'any folder'} any more")
    root = fullmodel.save_dir(run_dir)
    for n in (steps if getattr(args, "all", False) else steps[-1:]):
        out = os.path.join(args.out, f"step_{n}") if getattr(args, "all", False) else args.out
        info = export_full(str(fullmodel.step_folder(root, n)), getattr(args, "model", None) or fullmodel.base_model(run_dir), out)
        (Path(out) / "export_info.json").write_text(json.dumps({**info, "run": run_dir.name, "step": n}, indent=1))
        print(f"wrote {out}: {info['from_checkpoint']} tensors from the checkpoint (step {n}), {info['from_base']} from the base model")
    return 0


def _targets(args) -> list:
    """(checkpoint, output folder) pairs: the one given, or with --all every checkpoint into <out>/step_N."""
    if not getattr(args, "all", False):
        return [(args.checkpoint, args.out)]
    if _STEP.search(args.checkpoint.rstrip("/")):
        raise ExportError("--all takes the checkpoint folder (checkpoint.save_dir), not one step_N folder")
    return [(ck, os.path.join(args.out, os.path.basename(ck))) for ck in all_checkpoints(args.checkpoint)]


if __name__ == "__main__":
    sys.exit(main())
