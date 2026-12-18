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
PICTURES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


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
    if not data_files(root):
        pics = _picture_parts(root)
        if pics:
            return pics
    train, val, test = groups(root)
    if not val and not test:                                  # one set: the folder itself, as it always was
        return {"train": str(root), "val": None, "test": None}
    out = {}
    for name, part, rest in (("train", train, val + test), ("val", val, train + test), ("test", test, train + val)):
        p = _place(root, name, part, rest)
        out[name] = str(p) if p else None
    return out


# ---- pictures sorted into one folder per class (ImageFolder) --------------------------------------------------------

def _pictures(folder: Path) -> list[Path]:
    return [f for f in sorted(folder.rglob("*")) if f.is_file() and f.suffix.lower() in PICTURES and not any(p.startswith(".") for p in f.parts)]


def is_class_folder(folder) -> bool:
    """A folder of sub-folders, one per class, that hold pictures (train/cat/1.jpg), with no row files beside them."""
    d = Path(folder)
    if not d.is_dir() or data_files(d):
        return False
    subs = [s for s in d.iterdir() if s.is_dir() and not s.name.startswith(".") and s.name != SPLITS]
    if any(_words(Path(s.name)) & _PART_WORDS for s in subs):    # train/ val/ test/ folders: parts, not classes
        return False
    return bool(subs) and any(next((f for f in s.rglob("*") if f.suffix.lower() in PICTURES), None) for s in subs)


_PART_WORDS = TRAIN | TEST | set().union(*VAL_ORDER)


def picture_rows(folder) -> list[dict]:
    d = Path(folder)
    return [{"image": str(f.resolve()), "label": cls.name} for cls in sorted(s for s in d.iterdir() if s.is_dir() and not s.name.startswith(".")
                                                                           and s.name != SPLITS) for f in _pictures(cls)]


def _picture_parts(root: Path) -> Optional[dict]:
    """Parts of a folder of pictures: train/ val/ test/ class folders, or the whole folder as one set."""
    named = {}
    for s in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != SPLITS):
        w = _words(Path(s.name))
        key = "train" if w & TRAIN else "val" if any(w & g for g in VAL_ORDER) else "test" if w & TEST else None
        if key and key not in named and is_class_folder(s):
            named[key] = str(s)
    if "train" in named:
        return {"train": named["train"], "val": named.get("val"), "test": named.get("test")}
    if is_class_folder(root):
        return {"train": str(root), "val": None, "test": None}
    return None


def picture_records(path):
    """The pictures of a picture dataset as rows, for viewing: {"image", "label"}, with "part" when the folder holds
    train / validation / test class folders. None when the path is not a picture dataset."""
    p = Path(path)
    if not p.is_dir() or data_files(p):
        return None
    if is_class_folder(p):
        return picture_rows(p)
    parts = _picture_parts(p)
    if not parts:
        return None
    names = {"train": "train", "val": "validation", "test": "test"}
    return [{"part": names[k], **r} for k in ("train", "val", "test") if parts.get(k) for r in picture_rows(parts[k])]


def split_pictures(folder, train_out, val_out, test_out=None, val_share: float = 0.02, test_share: float = 0.0, seed: int = 0) -> dict:
    """A repeatable split of a class-per-folder set of pictures into JSONL lists ({"image": path, "label": class}).
    Each class is split on its own, so every part has every class in the same proportion. The pictures are not copied."""
    import json
    import random
    by_class: dict = {}
    for r in picture_rows(folder):
        by_class.setdefault(r["label"], []).append(r)
    if not by_class:
        raise PartsError(f"{folder} has no pictures in class sub-folders ({folder}/<class>/<picture>.jpg)")
    rng = random.Random(seed)
    parts = {"train": [], "validation": [], "test": []}
    for cls in sorted(by_class):
        rows = by_class[cls]
        rng.shuffle(rows)
        nv = round(len(rows) * val_share) if val_share else 0
        nt = round(len(rows) * test_share) if test_share and test_out else 0
        if len(rows) - nv - nt < 1:
            nv, nt = 0, 0                                 # a class this small stays in training
        parts["validation"] += rows[:nv]
        parts["test"] += rows[nv:nv + nt]
        parts["train"] += rows[nv + nt:]
    outs = {"train": train_out, "validation": val_out, "test": test_out}
    for k, rows in parts.items():
        if outs[k] and (rows or k != "test"):
            Path(outs[k]).parent.mkdir(parents=True, exist_ok=True)
            with open(outs[k], "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
    counts = {k: len(v) for k, v in parts.items()}
    if not test_out:
        counts.pop("test")
    return counts


# ---- archives sent as one file ------------------------------------------------------------------------------------

def unpack_archives(root) -> list[str]:
    """Unpack the .zip and .tar files at the top of an uploaded dataset in place (a folder of many pictures travels best
    as one archive), then remove each archive that was unpacked. Members that would land outside the folder are refused."""
    import tarfile
    import zipfile
    root = Path(root).resolve()
    done = []
    found = [p for p in sorted(root.rglob("*")) if p.is_file() and p.name.lower().endswith(ARCHIVES) and len(p.relative_to(root).parts) <= 3
             and SPLITS not in p.parts]
    for a in found:                                       # at the top, or inside a part folder (train/x.zip)
        where = a.parent
        if a.name.lower().endswith(".zip"):
            with zipfile.ZipFile(a) as z:
                names = z.namelist()
                _inside(where, names)
                z.extractall(where)
        else:
            with tarfile.open(a) as t:
                members = [m for m in t.getmembers() if m.isfile() or m.isdir()]   # no links or devices
                _inside(where, [m.name for m in members])
                t.extractall(where, members=members)
        a.unlink()
        done.append(str(a.relative_to(root)))
        _lift(where)
    return done


def _inside(root: Path, names) -> None:
    for n in names:
        if n.startswith("/") or ".." in Path(n).parts or not (root / n).resolve().is_relative_to(root):
            raise PartsError(f"the archive has a file outside its own folder ({n[:120]}); it was not unpacked")


def _lift(root: Path) -> None:
    """An archive that held one folder (EuroSAT.zip -> EuroSAT/...): its contents become the dataset folder's contents."""
    kids = [p for p in root.iterdir() if not p.name.startswith(".") and p.name != "__MACOSX"]
    if len(kids) == 1 and kids[0].is_dir():
        inner = kids[0]
        for p in list(inner.iterdir()):
            if not (root / p.name).exists():
                p.rename(root / p.name)
        if not any(inner.iterdir()):
            inner.rmdir()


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
    root = Path(root).expanduser().resolve()
    out = (root if root.is_dir() else root.parent) / SPLITS / "held"
    if is_class_folder(train):                            # pictures: lists of paths and labels, per class
        t, v, x = out / "train.jsonl", out / "validation.jsonl", out / "test.jsonl"
        r = split_pictures(train, t, v if vs else None, x if ts else None, vs, ts, seed)
        if not vs:
            r.pop("validation", None)
        new = dict(parts, train=str(t), rows=r)
        if vs:
            new["val"] = str(v)
        if ts:
            new["test"] = str(x)
        return new
    files = [train] if train.is_file() else data_files(train)
    if sum(f.stat().st_size for f in files) > HOLD_MAX_BYTES:
        raise PartsError(f"{train} is too big to split here; use More > Split data, which runs as a job")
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
