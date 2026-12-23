"""The model of a run that trained every weight (full fine-tuning).

Such a run has no adapter: its result is the newest checkpoint, saved in pieces that only a training job can read. The first time
the model is needed (chat, benchmark, judge, export) it is written as an ordinary Hugging Face folder beside the checkpoints,
``<checkpoint folder>/<run name>-step<N>``, and used from there afterwards.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sys
from pathlib import Path
from typing import Callable, Optional

_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


class FullModelError(Exception):
    """Why the model cannot be used, in words."""


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def trains_everything(run_dir: str | Path) -> bool:
    """Whether the run trained every weight. A run that did not record it counts as an adapter run."""
    return _read(Path(run_dir) / "params" / "lora.enabled").lower() in ("false", "0")


def save_dir(run_dir: str | Path) -> str:
    """The run's checkpoint folder: the full path when the run recorded it, else the recipe's path seen from the run folder."""
    run_dir = Path(run_dir)
    noted = _read(run_dir / "tags" / "checkpoint_dir")
    if noted:
        return noted
    text = _read(run_dir / "params" / "checkpoint.save_dir")
    if not text or Path(text).is_absolute():
        return text
    from bhaskera import paths
    return str(Path(paths.run_folder() or Path.cwd()) / text)


def steps(run_dir: str | Path) -> list[int]:
    """The steps of a full fine-tuning run whose weights can be used, oldest first ([] for an adapter run)."""
    if not trains_everything(run_dir):
        return []
    from .resume import checkpoint_steps
    folder = save_dir(run_dir)
    return [n for n in checkpoint_steps(folder) if (step_folder(folder, n) / "model").is_dir()]


def step_folder(folder: str | Path, step: int) -> Path:
    """step_0000040 (step_40 from the pipeline method)."""
    long = Path(folder) / f"step_{step:07d}"
    return long if long.is_dir() else Path(folder) / f"step_{step}"


def _run_name(run_dir: Path) -> str:
    for line in _read(run_dir / "meta.yaml").splitlines():
        if line.startswith("run_name:"):
            return _NAME.sub("-", line.split(":", 1)[1].strip().strip("'\"")).strip("-.")
    return ""


def base_model(run_dir: str | Path) -> str:
    return _read(Path(run_dir) / "params" / "model.name")


def _written(run_dir: Path, root: Path) -> dict[int, Path]:
    """{step: model folder} already written for this run: by ``folder`` or by checkpoint.export_hf when the training ended."""
    ours = [p for p in (root.iterdir() if root.is_dir() else []) if re.search(r"-step\d+$", p.name) and not p.name.startswith(".")]
    out = {}
    chosen = _read(run_dir / "params" / "checkpoint.export_hf_dir")
    for p in [Path(chosen) if chosen not in ("", "None", "null") else root / "hf_final", *ours]:
        m = re.search(r"step_(\d+)/*$", _checkpoint_of(p))
        if m and (p / "config.json").is_file():
            out[int(m.group(1))] = p
    return out


def _checkpoint_of(model: Path) -> str:
    try:
        return str(json.loads((model / "export_info.json").read_text()).get("checkpoint") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def folder(run_dir: str | Path, step: int = 0, progress: Optional[Callable] = None) -> str:
    """The run's model as a Hugging Face folder, written now if it is not there yet. ``step``: an earlier checkpoint."""
    from . import export
    run_dir = Path(run_dir)
    say = progress or (lambda m: print(m, file=sys.stderr, flush=True))
    have, base, root = steps(run_dir), base_model(run_dir), Path(save_dir(run_dir))
    made = _written(run_dir, root)
    step = step or max([*have, *made], default=0)
    if step in made:
        return str(made[step])
    if step not in have:
        raise FullModelError(f"this run trained the whole model, and its checkpoint is not in {root or 'any folder'} any more" if not have else
                             f"this run has no complete checkpoint at step {step}; it has steps {', '.join(map(str, have))}")
    if not Path(base).is_dir():
        raise FullModelError(f"the base model folder {base or '(unknown)'} is needed to write the trained model, and it is not there")
    from bhaskera import diskguard
    try:
        diskguard.require(root, diskguard.model_bytes(base), "the trained model")
    except diskguard.DiskError as e:
        raise FullModelError(str(e))
    out = root / f"{_run_name(run_dir) or 'model'}-step{step}"
    part = root / f".{out.name}.{socket.gethostname()}.{os.getpid()}"      # two jobs may do this at once: each writes its own
    say(f"writing the trained model of step {step} to {out} (once; a large model takes some minutes)")
    try:
        info = export.export_full(str(step_folder(root, step)), base, part, progress=say)
        (part / "export_info.json").write_text(json.dumps({**info, "run": run_dir.name, "step": step}, indent=1))
        try:
            os.rename(part, out)
        except OSError:
            if not (out / "export_info.json").is_file():
                raise
    except export.ExportError as e:
        raise FullModelError(str(e))
    except OSError as e:
        raise FullModelError(f"could not write the trained model to {out}: {e}")
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return str(out)


def original(model: str | Path) -> str:
    """The base model a folder written by ``folder`` came from, or ""."""
    try:
        info = json.loads((Path(model) / "export_info.json").read_text())
        return str(info.get("base_model") or "") if info.get("checkpoint") else ""
    except (OSError, ValueError, AttributeError):
        return ""
