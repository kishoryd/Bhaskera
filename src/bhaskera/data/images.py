"""Labelled pictures for image classifiers (model.kind: image_classifier).

Two layouts are read:

* a JSONL file with one picture per line: ``{"image": "cats/001.jpg", "label": "cat"}`` (``path`` / ``file`` and ``class``
  are accepted too). A relative picture path is resolved against ``data.media_root`` when set, else against the file's folder.
* a folder with one sub-folder per class (``train/cat/*.jpg``, ``train/dog/*.jpg``), the usual ImageFolder layout.

Only the paths and labels travel through Ray; each training worker opens its own pictures (see trainer/vision_loop.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Optional

PICTURE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
IMAGE_KEYS = ("image", "path", "file")
LABEL_KEYS = ("label", "class")


class ImageDataError(ValueError):
    """The labelled pictures cannot be used; the message says why in plain words."""


def _pick(row: dict, keys: Iterable[str]):
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return None


def read_rows(path: str, media_root: Optional[str] = None) -> list[dict]:
    """[{"image": absolute path, "label": class name}] from a JSONL file or a class-per-folder directory."""
    p = Path(os.path.expanduser(str(path or "")))
    if not str(path or "").strip():
        raise ImageDataError("data.train_path is empty: give a JSONL file of pictures and labels, or a folder with one sub-folder per class")
    if p.is_dir():
        rows = []
        for cls in sorted(d for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")):
            for f in sorted(cls.rglob("*")):
                if f.suffix.lower() in PICTURE_EXT and f.is_file():
                    rows.append({"image": str(f), "label": cls.name})
        if not rows:
            raise ImageDataError(f"{p} has no pictures in class sub-folders (expected {p}/<class>/<picture>.jpg)")
        return rows
    if not p.is_file():
        raise ImageDataError(f"{p} does not exist")
    base = Path(os.path.expanduser(media_root)) if media_root else p.parent
    rows = []
    with open(p) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ImageDataError(f"{p} line {n} is not JSON")
            img, label = _pick(row, IMAGE_KEYS), _pick(row, LABEL_KEYS)
            if img is None or label is None:
                raise ImageDataError(f"{p} line {n} needs a picture ('image') and a 'label'")
            img = Path(os.path.expanduser(str(img)))
            rows.append({"image": str(img if img.is_absolute() else base / img), "label": str(label)})
    if not rows:
        raise ImageDataError(f"{p} has no rows")
    return rows


def class_names(rows: list[dict], given: Optional[list[str]] = None) -> list[str]:
    """The classes in label-id order: the given list (every label must be in it), else the sorted labels of the rows."""
    found = sorted({r["label"] for r in rows})
    if not given:
        if len(found) < 2:
            raise ImageDataError(f"the data has {len(found)} class; a classifier needs at least 2")
        return found
    missing = [c for c in found if c not in given]
    if missing:
        raise ImageDataError(f"labels not in data.class_names: {missing[:10]}")
    return list(given)


def check_pictures(rows: list[dict], sample: int = 50) -> None:
    """Fail before any GPU starts when the first pictures are missing."""
    gone = [r["image"] for r in rows[:sample] if not os.path.isfile(r["image"])]
    if gone:
        raise ImageDataError(f"{len(gone)} of the first {min(sample, len(rows))} pictures are missing, for example {gone[0]}")


def shuffled(rows: list[dict], seed: int) -> list[dict]:
    """The rows in a random order fixed by the seed. Folder layouts and most datasets list one class after another: unshuffled, every
    batch would hold one class and every GPU (Ray splits the list into blocks) would see only some of the classes."""
    import random
    out = list(rows)
    random.Random(seed).shuffle(out)
    return out


def with_ids(rows: list[dict], names: list[str]) -> list[dict]:
    index = {n: i for i, n in enumerate(names)}
    return [{"image": r["image"], "label": index[r["label"]]} for r in rows]


def load_picture(path: str):
    """One picture as RGB (PIL), whatever its format."""
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")
