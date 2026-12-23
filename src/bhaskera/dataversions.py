"""Dataset versions: a name, a number and a content fingerprint for the data a run trains on.

A version is one registered state of a data folder (raw files or a tokenised cache). The registry is one small JSON file in
the run folder's settings (``<run folder>/.bhaskera/datasets.json``, see ``paths.state_dir``), so it needs no server.

* Registering the same content again finds the version it already has; changed content becomes the next number. Versions are never rewritten.
* The fingerprint reads every byte once (SHA-256 over the file names, sizes and contents). A *quick signature* of names, sizes and
  modification times is stored too, so that "has this folder changed since it was registered?" can be answered without reading the files.
* A training run records the version of its data as run tags (``dataset.name``, ``dataset.version``, ``dataset.hash``, ``dataset.status``).

Command line: ``python -m bhaskera.dataversions add|list|show|verify``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from . import paths

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
KINDS = ("raw", "tokenized")
CHUNK = 8 << 20
ROWS_LIMIT = 256 << 20            # count the lines of raw JSONL only up to this many bytes
_lock = threading.Lock()


class DataError(ValueError):
    """A problem with a name, a folder or a version, in words for the person who asked."""


def registry_file() -> Path:
    return paths.state_dir() / "datasets.json"


def _load() -> dict:
    try:
        data = json.loads(registry_file().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data: dict) -> None:
    f = registry_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(f.parent), prefix=".datasets-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(data, out, indent=1, sort_keys=True)
        os.replace(tmp, f)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _files(root: Path) -> list[Path]:
    """The files of a folder (or the file itself), sorted, without Hugging Face's download bookkeeping."""
    if root.is_file():
        return [root]
    out = []
    for dirpath, dirnames, names in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".cache")
        out += [Path(dirpath) / n for n in sorted(names)]
    return out


def _rel(root: Path, f: Path) -> str:
    return f.name if root.is_file() else str(f.relative_to(root))


def quick_signature(root: Path) -> str:
    """Names, sizes and modification times: cheap, and changes when a file is edited, added or removed."""
    h = hashlib.sha256()
    for f in _files(root):
        st = f.stat()
        h.update(f"{_rel(root, f)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:24]


def fingerprint(root: Path, progress: Optional[Callable[[int], None]] = None, stop: Optional[threading.Event] = None) -> tuple[str, int, int]:
    """(SHA-256 of the content, number of files, bytes). ``progress`` gets the bytes read so far."""
    h = hashlib.sha256()
    nfiles = nbytes = 0
    for f in _files(root):
        size = f.stat().st_size
        h.update(f"{_rel(root, f)}\0{size}\0".encode())
        with open(f, "rb") as fh:
            while True:
                if stop is not None and stop.is_set():
                    raise DataError("stopped")
                block = fh.read(CHUNK)
                if not block:
                    break
                h.update(block)
                nbytes += len(block)
                if progress:
                    progress(nbytes)
        nfiles += 1
    return h.hexdigest(), nfiles, nbytes


def describe(root: Path) -> dict:
    """What a folder holds: tokenised cache (rows, sequence length, tokenizer) or raw files (rows when cheap to count, and the layout)."""
    from .launcher import recipes
    info = recipes.cache_info(root) if root.is_dir() else None
    if info:
        return {"kind": "tokenized", "rows": info.get("rows"), "seq_len": info.get("seq_len"), "tokenizer": info.get("model") or None}
    from . import dataparts
    pics = dataparts.picture_records(root) if root.is_dir() else None
    if pics is not None:                                # pictures in one folder per class (or train/ val/ test/ of them)
        return {"kind": "raw", "rows": len(pics), "seq_len": None, "tokenizer": None, "layout": "image_folder"}
    from .launcher import peek
    got = peek.describe(str(root))                      # Parquet is read in a child process: never in the dashboard's threads
    return {"kind": "raw", "rows": got.get("rows"), "seq_len": None, "tokenizer": None, "layout": got.get("layout")}


def _count_rows(root: Path) -> Optional[int]:
    """Rows of JSONL (lines, when small) and Parquet (from the file footer); None when other files make the count unknown."""
    rows, small, known = 0, 0, False
    from .launcher.rows_io import HUB_METADATA
    for f in _files(root):
        suffix = f.suffix.lower()
        if f.name.lower() in HUB_METADATA:
            continue
        if suffix in (".jsonl", ".ndjson"):
            small += f.stat().st_size
            if small > ROWS_LIMIT:
                return None
            with open(f, "rb") as fh:
                rows += sum(block.count(b"\n") for block in iter(lambda: fh.read(CHUNK), b""))
            known = True
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
                rows += pq.ParquetFile(f).metadata.num_rows
                known = True
            except Exception:
                return None
        elif suffix in (".json", ".csv", ".tsv", ".arrow", ".txt", ".gz"):
            return None
    return rows if known else None


def guess_layout(row) -> Optional[str]:
    """The training layout one record is written in, from its fields: chatml, sharegpt, alpaca, dolly, prompt_completion, qa or text."""
    if not isinstance(row, dict):
        return None
    keys = set(row)
    msgs = row.get("messages")
    if isinstance(msgs, list):
        if any(isinstance(m, dict) and m.get("tool_calls") for m in msgs):
            return "tool_calling"
        if any(isinstance(m, dict) and m.get("reasoning_content") for m in msgs):
            return "reasoning"
        return "chatml"
    if isinstance(row.get("conversations"), list):
        return "sharegpt"
    if "image" in keys and ({"label", "class"} & keys) and len(keys) <= 3:
        return "image_folder"                            # labelled pictures for an image classifier
    media = [k for k in ("image", "images", "audio", "video") if k in keys]
    if media:
        return "+".join(m.rstrip("s") for m in media) + " + text"
    if {"instruction", "output"} <= keys:
        return "alpaca"
    if {"instruction", "response"} <= keys:
        return "dolly"
    if {"prompt", "completion"} <= keys:
        return "prompt_completion"
    if {"question", "answer"} <= keys:
        return "qa"
    if "text" in keys:
        return "text"
    return None


def layout_of(root: Path) -> Optional[str]:
    """The layout of the first readable record in the folder or file; None when it cannot be told."""
    try:
        from .launcher import rows_io
        for _number, row, _raw in rows_io.iter_rows(root):
            if row is not None:
                return guess_layout(row)
    except Exception:
        return None
    return None


LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")


def check_label(label) -> str:
    if label in (None, ""):
        return ""
    if not isinstance(label, str) or not LABEL.match(label.strip()):
        raise DataError("a version name is letters, digits, _, - and . (at most 40), starting with a letter or digit")
    return label.strip()


def _check_name(name) -> str:
    if not isinstance(name, str) or not NAME.match(name):
        raise DataError("a dataset name is letters, digits, _, - and . (at most 64), starting with a letter or digit")
    return name


def _folder(path) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise DataError("the data folder is missing")
    p = Path(path.strip()).expanduser()
    if not p.is_absolute():
        raise DataError("the data folder must be a full path (starting with /)")
    if not p.exists():
        raise DataError(f"{p} does not exist on this machine")
    if not (p.is_dir() or p.is_file()):
        raise DataError(f"{p} is not a file or a folder")
    return p.resolve()


def add(name, path, note: str = "", source: Optional[dict] = None, progress: Optional[Callable[[int], None]] = None,
        stop: Optional[threading.Event] = None, label: str = "", parts: Optional[dict] = None) -> dict:
    """Register the data at ``path`` under ``name``. The same content again returns its version (``new`` False); changed content is the next number.

    ``label`` is an optional version name shown beside the number, such as march-2026. ``parts`` names the training, validation
    and test files or folders inside it ({"train", "val", "test", "rows"}); training reads parts["train"], never the test part."""
    name = _check_name(name)
    label = check_label(label)
    root = _folder(path)
    if root.is_dir() and (root / "submit.sh").is_file():
        raise DataError(f"{root} is a run folder (it has submit.sh, recipes and logs), not a dataset: register the data folder inside it, "
                        f"for example {root}/data/<name>")
    if not isinstance(note, str) or len(note) > 2000:
        raise DataError("the note is text of at most 2000 characters")
    parts = _clean_parts(parts)
    digest, nfiles, nbytes = fingerprint(root, progress, stop)
    meta = describe(Path(parts["train"]) if parts else root)
    with _lock:
        reg = _load()
        versions = reg.setdefault(name, {"versions": []})["versions"]
        for v in versions:
            if v["hash"] == digest:
                if label and v.get("label") != label:
                    v["label"] = label
                    _save(reg)
                if str(root) != v["path"]:
                    v["path"], v["quick"] = str(root), quick_signature(root)      # the same content, kept in another place now
                    _save(reg)
                if parts and v.get("parts") != parts:
                    v["parts"] = parts
                    _save(reg)
                return {**v, "name": name, "new": False}
        v = {"version": max((x["version"] for x in versions), default=0) + 1, "hash": digest, "path": str(root), "quick": quick_signature(root),
             "files": nfiles, "bytes": nbytes, "created": int(time.time()), "note": note.strip(), "source": source or {"type": "path", "path": str(root)},
             "user": os.environ.get("USER", ""), "label": label, **meta, **({"parts": parts} if parts else {})}
        versions.append(v)
        _save(reg)
    return {**v, "name": name, "new": True}


def _clean_parts(parts: Optional[dict]) -> Optional[dict]:
    """Parts worth keeping: a validation or test part beside the training part (one part alone is just the dataset)."""
    if not parts or not parts.get("train") or not (parts.get("val") or parts.get("test")):
        return None
    out = {k: str(Path(parts[k]).expanduser().resolve()) for k in ("train", "val", "test") if parts.get(k)}
    for k, p in out.items():
        if not Path(p).exists():
            raise DataError(f"the {k} part {p} does not exist")
    if parts.get("rows"):
        out["rows"] = {k: int(n) for k, n in parts["rows"].items()}
    return out


BIG_FILES = 2000                  # a version with more files than this is checked at most this often, so listing a huge raw dataset stays quick
BIG_MAX_AGE = 30.0
_seen: dict[tuple, tuple[float, str]] = {}


def status(v: dict, fresh: bool = False) -> str:
    """'ok' when the files look as registered (or Verify found the same contents), 'changed' when Verify found different contents,
    'unverified' when sizes or dates moved but nobody has compared the contents yet, 'missing' when the folder is gone (no file is read).

    Small versions are checked every time. A version of more than ``BIG_FILES`` files is remembered for ``BIG_MAX_AGE`` seconds
    unless ``fresh`` is set (the check before a training run always is)."""
    key = (v["path"], v.get("quick"))
    if not fresh and v.get("files", 0) > BIG_FILES:
        hit = _seen.get(key)
        if hit and time.monotonic() - hit[0] < BIG_MAX_AGE:
            return hit[1]
    root = Path(v["path"])
    if not root.exists():
        out = "missing"
    else:
        try:
            q = quick_signature(root)
            out = "ok" if q == v.get("quick") else "changed" if q == v.get("changed_quick") else "unverified"
        except OSError:
            out = "missing"
    _seen[key] = (time.monotonic(), out)
    return out


def listing() -> list[dict]:
    """Every dataset with its versions, newest first, each with its quick status."""
    out = []
    for name, entry in sorted(_load().items()):
        versions = sorted(entry.get("versions", []), key=lambda v: -v["version"])
        for v in versions:
            if v.get("kind") == "raw" and "layout" not in v and Path(v["path"]).exists():
                from .launcher import peek
                got = peek.describe(v["path"])                # registered before layouts were recorded
                v["layout"], v["rows"] = got.get("layout"), got.get("rows") if got.get("rows") is not None else v.get("rows")
                _remember_layout(name, v["version"], v["layout"], v["rows"])
        out.append({"name": name, "latest": versions[0]["version"] if versions else None,
                    "versions": [{**v, "status": status(v)} for v in versions]})
    return out


def _remember_layout(name, version, layout, rows) -> None:
    try:
        with _lock:
            reg = _load()
            for v in reg.get(name, {}).get("versions", []):
                if v["version"] == version:
                    v["layout"], v["rows"] = layout, rows
            _save(reg)
    except Exception:
        pass


def get(name, version=None) -> dict:
    entry = _load().get(name)
    if not entry or not entry.get("versions"):
        raise DataError(f"no dataset is registered as {name}")
    versions = entry["versions"]
    if version in (None, "", "latest"):
        v = max(versions, key=lambda x: x["version"])
    else:
        try:
            wanted = int(str(version).lstrip("v"))
        except ValueError:
            raise DataError("a version is a number, such as 2")
        found = [x for x in versions if x["version"] == wanted]
        if not found:
            raise DataError(f"{name} has no version {wanted}")
        v = found[0]
    return {**v, "name": name}


def verify(name, version=None, progress: Optional[Callable[[int], None]] = None, stop: Optional[threading.Event] = None) -> dict:
    """Read the files again and compare with the registered fingerprint. {'status': ok|changed|missing, ...}."""
    v = get(name, version)
    root = Path(v["path"])
    if not root.exists():
        return {"name": name, "version": v["version"], "status": "missing", "path": v["path"]}
    q = quick_signature(root)
    digest, _, _ = fingerprint(root, progress, stop)
    result = "ok" if digest == v["hash"] else "changed"
    with _lock:                                     # remember the answer, so the list shows it until the files move again
        reg = _load()
        for x in reg.get(name, {}).get("versions", []):
            if x["version"] == v["version"]:
                if result == "ok":
                    x["quick"] = q
                    x.pop("changed_quick", None)
                else:
                    x["changed_quick"] = q
        _save(reg)
    _seen.clear()
    return {"name": name, "version": v["version"], "status": result, "path": v["path"]}


def available(name, version=None) -> dict:
    """Whether the data of a version is still where it was registered: the folder, and how many files and bytes it holds now."""
    v = get(name, version)
    root = Path(v["path"])
    if not root.exists():
        return {"name": name, "version": v["version"], "path": v["path"], "available": False}
    try:
        files = _files(root)
        nbytes = sum(f.stat().st_size for f in files)
    except OSError as e:
        return {"name": name, "version": v["version"], "path": v["path"], "available": False, "problem": str(e)}
    return {"name": name, "version": v["version"], "path": v["path"], "available": bool(files), "files": len(files), "bytes": nbytes}


def remove(name, version) -> dict:
    """Forget one version (the files stay where they are)."""
    v = get(name, version)
    with _lock:
        reg = _load()
        reg[name]["versions"] = [x for x in reg[name]["versions"] if x["version"] != v["version"]]
        if not reg[name]["versions"]:
            del reg[name]
        _save(reg)
    return {"name": name, "version": v["version"], "removed": True}


def edit(name, version, new_name=None, note=None, label=None) -> dict:
    """Change the note of one version and/or rename the whole dataset (every version moves). Files are not touched."""
    v = get(_check_name(name), version)
    if note is not None and (not isinstance(note, str) or len(note) > 2000):
        raise DataError("the note is text of at most 2000 characters")
    target = name if new_name in (None, "", name) else _check_name(new_name)
    label = None if label is None else check_label(label)
    with _lock:
        reg = _load()
        if target != name and target in reg:
            raise DataError(f"a dataset called {target} already exists: choose another name")
        if note is not None:
            for x in reg[name]["versions"]:
                if x["version"] == v["version"]:
                    x["note"] = note.strip()
        if label is not None:
            for x in reg[name]["versions"]:
                if x["version"] == v["version"]:
                    x["label"] = label
        if target != name:
            reg[target] = reg.pop(name)
        _save(reg)
    return {"name": target, "version": v["version"], "renamed": target != name}


def for_path(path, fresh: bool = True) -> Optional[dict]:
    """The registered version of the data at ``path``: the one that matches the files now, else the newest that was registered at that place (status 'changed')."""
    try:
        target = str(Path(path).resolve())
    except (OSError, TypeError, ValueError):
        return None
    best = None
    for name, entry in _load().items():
        for v in entry.get("versions", []):
            if v.get("path") != target:
                continue
            st = status(v, fresh)
            cand = {**v, "name": name, "status": st}
            if st == "ok":
                if best is None or best["status"] != "ok" or v["version"] > best["version"]:
                    best = cand
            elif best is None or (best["status"] != "ok" and v["version"] > best["version"]):
                best = cand
    return best


def run_tags(cfg) -> dict:
    """Run tags for the data a training config reads (tokenised training data, and validation data when it is registered)."""
    tags: dict[str, str] = {}
    data = getattr(cfg, "data", None)
    mix = (getattr(data, "mix", None) or []) if data is not None else []
    if mix:
        from bhaskera import datamix
        found = [for_path(e["path"]) for e in mix]
        names = [f"{v['name']} v{v['version']}" if v else Path(e["path"]).name for v, e in zip(found, mix)]
        shares = [f" {s['share']:.0%}" for s in datamix.plan(mix)]
        tags["dataset.mix"] = ", ".join(n + s for n, s in zip(names, shares))
        if any(found):
            tags["dataset.name"] = " + ".join(v["name"] if v else Path(e["path"]).name for v, e in zip(found, mix))
            tags["dataset.version"] = " + ".join(str(v["version"]) if v else "?" for v in found)
            tags["dataset.hash"] = " + ".join(v["hash"][:12] if v else "?" for v in found)
            tags["dataset.status"] = next((v["status"] for v in found if v and v["status"] != "ok"), "ok")
    for field, prefix in (("tokenized_path", "dataset"), ("val_tokenized_path", "dataset_val")):
        p = getattr(data, field, None) if data is not None else None
        if not p:
            continue
        v = for_path(p)
        if v:
            tags[f"{prefix}.name"] = v["name"]
            tags[f"{prefix}.version"] = str(v["version"])
            tags[f"{prefix}.hash"] = v["hash"][:12]
            tags[f"{prefix}.status"] = v["status"]
    return tags


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bhaskera.dataversions", description="Dataset versions: a name, a number and a fingerprint for your data.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="register a data folder (or file) under a name")
    a.add_argument("--name", required=True, help="the dataset's name; adding changed data under the same name makes a new version")
    a.add_argument("--path", required=True, help="the data folder or file")
    a.add_argument("--note", default="", help="a short note kept with the version")
    sub.add_parser("list", help="every dataset and its versions")
    for c, h in (("show", "the files, size and fingerprint of a version"), ("verify", "check that the data still matches its fingerprint"),
                 ("remove", "forget a version (the data itself is not touched)")):
        s = sub.add_parser(c, help=h)
        s.add_argument("ref", help="name or name:version")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "add":
            v = add(args.name, args.path, args.note)
            print(f"{args.name} v{v['version']} {'registered' if v['new'] else 'already registered (same content)'}: {v['files']} files, {v['bytes']} bytes, sha256 {v['hash'][:12]}")
        elif args.cmd == "list":
            for d in listing():
                for v in d["versions"]:
                    print(f"{d['name']}:{v['version']}\t{v['kind']}\t{v.get('rows') or '-'} rows\t{v['status']}\t{v['path']}")
        else:
            name, _, ver = args.ref.partition(":")
            if args.cmd == "show":
                print(json.dumps(get(name, ver or None), indent=1))
            elif args.cmd == "verify":
                r = verify(name, ver or None)
                print(f"{name}:{r['version']} {r['status']}")
                return 0 if r["status"] == "ok" else 1
            else:
                r = remove(name, ver)
                print(f"{name}:{r['version']} forgotten (files untouched)")
    except DataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
