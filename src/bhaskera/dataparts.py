"""The training, validation and test parts of a dataset folder.

A dataset arrives in one of a few shapes: separate train / validation / test files or folders (named so, as Hugging Face
datasets and most exports are), or one set of rows that still has to be split. ``find`` names the parts by their file and
folder names; ``hold_out`` makes the parts that are missing from the training rows, when asked. The test part is never read
in training, so a score on it is a fair check of the finished model.

Only the standard library and the data tools are used, so login-node code can call this.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

TRAIN = {"train", "training"}
VAL_ORDER = ({"validation", "valid", "val"}, {"dev"})
TEST = {"test", "testing"}
EXTS = (".jsonl", ".json", ".ndjson", ".parquet", ".csv", ".tsv", ".arrow", ".feather")
TEXT = (".txt", ".text")                  # plain text counts only when the dataset has nothing else (a stray readme.txt is not data)
HOLD_MAX_BYTES = 4 << 30                  # rows are split here only up to this size; bigger data is split with the Split tool (a job)
SPLITS = "_splits"


class PartsError(ValueError):
    pass


def _words(path: Path) -> set[str]:
    return {w for w in re.split(r"[_\-.\s/]+", str(path).lower()) if w}


def data_files(root: Path) -> list[Path]:
    every = [f for f in sorted(root.rglob("*")) if f.is_file() and SPLITS not in f.parts and not f.name.startswith(".")]
    ends = lambda f, exts: f.name.lower().removesuffix(".gz").endswith(exts)
    return [f for f in every if ends(f, EXTS)] or [f for f in every if ends(f, TEXT)]


def groups(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """(train files, validation files, test files) of a folder, by their names. Without any train-named file, every file that
    is not validation or test is training data; a folder with no names at all is all training data."""
    files = data_files(root)
    if not files:
        raise PartsError(f"{root} has no data files of a supported format ({', '.join(EXTS + TEXT)}, optionally .gz)")
    rel = {f: _words(f.relative_to(root)) for f in files}
    held = lambda f: any(rel[f] & g for g in VAL_ORDER) or bool(rel[f] & TEST)
    train = [f for f in files if rel[f] & TRAIN] or [f for f in files if not held(f)] or files
    val: list[Path] = []
    for g in VAL_ORDER:                                   # validation, then dev: the first that exists
        val = [f for f in files if rel[f] & g and f not in train]
        if val:
            break
    test = [f for f in files if rel[f] & TEST and f not in train and f not in val]
    return train, val, test


def _links(root: Path, name: str, files: list[Path]) -> Path:
    folder = root / SPLITS / name
    if folder.exists():
        for old in folder.iterdir():
            if old.is_symlink() or old.is_file():
                old.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        (folder / f"{i:04d}_{f.name}").symlink_to(f.resolve())
    return folder


def _place(root: Path, name: str, files: list[Path], others: list[Path]) -> Optional[Path]:
    """One path for a part: its file when it is one file, its own folder when the part is a whole folder, else a folder of links."""
    if not files:
        return None
    if len(files) == 1:
        return files[0]
    common = Path(*Path(files[0]).parts[:min(len(f.parts) for f in files)])
    while not all(f.is_relative_to(common) for f in files):
        common = common.parent
    if common == root and not others:
        return root
    if common != root and not any(o.is_relative_to(common) for o in others):
        return common
    return _links(root, name, files)


def find(root) -> dict:
    """{"train": path, "val": path or None, "test": path or None} of a data file or folder."""
    root = Path(root).expanduser().resolve()
    if root.is_file():
        return {"train": str(root), "val": None, "test": None}
    if not root.is_dir():
        raise PartsError(f"{root} does not exist")
    train, val, test = groups(root)
    if not val and not test:                                  # one set: the folder itself, as it always was
        return {"train": str(root), "val": None, "test": None}
    out = {}
    for name, part, rest in (("train", train, val + test), ("val", val, train + test), ("test", test, train + val)):
        p = _place(root, name, part, rest)
        out[name] = str(p) if p else None
    return out


def _check_share(value, what: str) -> float:
    try:
        x = float(value or 0)
    except (TypeError, ValueError):
        raise PartsError(f"the {what} share is a number")
    if x > 1:                                             # 2 means 2%
        x /= 100
    if not 0 <= x < 0.5:
        raise PartsError(f"the {what} share is between 0 and 50%")
    return x


def hold_out(parts: dict, root, val_share=0.0, test_share=0.0, seed: int = 0) -> dict:
    """Make the missing validation and test parts from the training rows (a repeatable random split). A part that the data
    already has is kept as it is. Returns the parts, with "rows" when something was split. The new files are written to
    <root>/_splits/held (JSONL); nothing that was there is changed."""
    from .launcher import data_tools
    vs = _check_share(val_share, "validation") if not parts.get("val") else 0.0
    ts = _check_share(test_share, "test") if not parts.get("test") else 0.0
    if not vs and not ts:
        return parts
    if vs + ts >= 0.5:
        raise PartsError("the validation and test shares together are less than 50%")
    train = Path(parts["train"])
    files = [train] if train.is_file() else data_files(train)
    if sum(f.stat().st_size for f in files) > HOLD_MAX_BYTES:
        raise PartsError(f"{train} is too big to split here; use More > Split data, which runs as a job")
    root = Path(root).expanduser().resolve()
    out = (root if root.is_dir() else root.parent) / SPLITS / "held"
    out.mkdir(parents=True, exist_ok=True)
    t, v, x = out / "train.jsonl", out / "validation.jsonl", out / "test.jsonl"
    if vs:
        r = data_tools.split(str(train), str(t), str(v), vs, seed, str(x) if ts else None, ts)
    else:                                                 # only the test part is missing
        r = data_tools.split(str(train), str(t), str(x), ts, seed)
        r = {"train": r["train"], "test": r["validation"]}
    if not r.get("train"):
        raise PartsError(f"no rows could be read from {train}: splitting works on row files (JSONL, JSON, CSV, Parquet, Arrow)")
    new = dict(parts, train=str(t), rows=r)
    if vs:
        new["val"] = str(v)
    if ts:
        new["test"] = str(x)
    return new


def describe(parts: dict) -> str:
    got = [k for k in ("train", "val", "test") if parts.get(k)]
    names = {"train": "training", "val": "validation", "test": "test"}
    return ", ".join(names[k] for k in got) + (" parts" if len(got) > 1 else " part")
