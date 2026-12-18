"""Files sent from the user's own computer through the ExaAI page: a dataset (one or more data files) or a model folder.

The page sends each file in pieces of at most CHUNK_MAX bytes. Every piece is written straight to disk as it is read,
so memory use stays small whatever the size of the file, and a piece that fails is simply sent again. Files are kept
in a staging folder under the run folder (``.uploads/<id>``) until every byte has arrived; only then are they moved
into ``data/<name>`` or ``models/<name>``. Cancelling, or leaving an upload for more than two days, removes the
staging folder and nothing else.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import BinaryIO, Optional

from .. import diskguard

CHUNK_MAX = 16 * 2**20                     # largest piece the page may send in one request
READ = 2**20                               # bytes read from the request at a time
MAX_FILES = 50000                          # a folder of pictures (EuroSAT has 27,000); one archive is quicker still
MAX_TOTAL = 200 * 2**30                    # far more than a browser upload is sensible for; the disk check comes first
STALE_S = 2 * 86400
DATA_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".parquet", ".txt", ".md", ".arrow", ".gz", ".zst",
                 ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".zip", ".tar", ".tgz", ".bz2", ".xz", ".wav", ".mp3", ".flac", ".mp4", ".webm")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.+()=,@-]{0,199}$")
ID = re.compile(r"^[a-f0-9]{24}$")


class UploadError(Exception):
    pass


class Behind(UploadError):
    """The piece does not start where the file on disk ends; ``size`` says where to go on from."""

    def __init__(self, size: int):
        super().__init__(f"the server has {size} bytes of this file")
        self.size = size


def _rel(path) -> str:
    """A file's place inside the upload: plain folder and file names only, never .. or an absolute path."""
    if not isinstance(path, str) or not path or len(path) > 1000 or "\\" in path or path.startswith("/"):
        raise UploadError("a file name is missing or not allowed")
    parts = path.split("/")
    if len(parts) > 8 or any(not PART.match(p) or p in (".", "..") for p in parts):
        raise UploadError(f"{path[:120]}: use plain file names (letters, digits, spaces and _ . - + ( ) = , @)")
    return "/".join(parts)


_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.(safetensors|bin)$")


def model_files_problem(names) -> str:
    """Why a set of file names is not a model folder ExaAI can use, or "" when it is. Names are paths inside the folder."""
    top = {n.split("/")[-1] for n in names if "/" not in n.strip("/")} or {n.split("/")[-1] for n in names}
    low = {n.lower() for n in top}
    weights = sorted(n for n in top if n.lower().endswith((".safetensors", ".bin")) and n.lower() != "training_args.bin")
    if "adapter_config.json" in low and "config.json" not in low:
        return ("this is a LoRA adapter (adapter_config.json), not a full model: merge it into its base model first "
                "(Models, More, Save as full model), or upload the base model folder")
    if "config.json" not in low:
        if any(n.endswith(".gguf") for n in low):
            return "GGUF files are for llama.cpp; ExaAI needs the Hugging Face folder with config.json and .safetensors files"
        return "a model folder needs its config.json; choose the folder that holds it, or select config.json together with the weight files"
    if not weights:
        return "a model folder needs its weight files (.safetensors or .bin) next to config.json"
    shards: dict = {}
    for n in weights:
        m = _SHARD.match(n)
        if m:
            shards.setdefault((m.group(1), m.group(3), m.group(4)), set()).add(int(m.group(2)))
    for (stem, total, ext), got in shards.items():
        missing = [i for i in range(1, int(total) + 1) if i not in got]
        if missing:
            return (f"{len(missing)} of {int(total)} weight files are missing, for example {stem}-{missing[0]:05d}-of-{total}.{ext}: "
                    "select every part")
    return ""


class Uploads:
    def __init__(self, root: Path):
        self.root = Path(root)                  # the run folder
        self._lock = threading.Lock()
        self._file_locks: dict[str, threading.Lock] = {}

    # ---- where things go -----------------------------------------------------------------------------------------
    @property
    def staging(self) -> Path:
        return self.root / ".uploads"

    def target(self, kind: str, name: str) -> Path:
        return self.root / ("models" if kind == "model" else "data") / name

    def _dir(self, uid) -> Path:
        if not isinstance(uid, str) or not ID.match(uid):
            raise UploadError("unknown upload")
        d = self.staging / uid
        if not (d / "upload.json").is_file():
            raise UploadError("this upload is no longer here; start it again")
        return d

    def _manifest(self, uid) -> dict:
        try:
            return json.loads((self._dir(uid) / "upload.json").read_text())
        except (OSError, ValueError):
            raise UploadError("this upload is no longer here; start it again")

    # ---- the steps -----------------------------------------------------------------------------------------------
    def begin(self, kind, name, files, note: str = "") -> dict:
        """Check what is about to be sent and make room for it. ``files`` is [{"path": "a/b.jsonl", "size": n}, ...]."""
        if kind not in ("data", "model"):
            raise UploadError("upload a dataset or a model")
        if not isinstance(name, str) or not NAME.match(name):
            raise UploadError("the name is letters, digits, _, - and . (at most 64), starting with a letter or digit")
        if not isinstance(note, str) or len(note) > 2000:
            raise UploadError("the note is text of at most 2000 characters")
        if not isinstance(files, list) or not files:
            raise UploadError("choose the files to upload")
        if len(files) > MAX_FILES:
            raise UploadError(f"at most {MAX_FILES} files in one upload; pack them into fewer files or copy them with rsync")
        clean, seen, total = [], set(), 0
        for f in files:
            if not isinstance(f, dict):
                raise UploadError("the list of files could not be read")
            rel, size = _rel(f.get("path")), f.get("size")
            if not isinstance(size, int) or size < 0:
                raise UploadError(f"{rel}: the size is missing")
            if rel in seen:
                raise UploadError(f"{rel} is in the list twice")
            seen.add(rel)
            clean.append({"path": rel, "size": size})
            total += size
        if total > MAX_TOTAL:
            raise UploadError(f"this is {diskguard.human(total)}; copy files this large with rsync instead")
        names = [c["path"].split("/")[-1].lower() for c in clean]
        if kind == "model":
            why = model_files_problem([c["path"] for c in clean])
            if why:
                raise UploadError(why)
        elif not any(n.endswith(DATA_SUFFIXES) for n in names):
            raise UploadError("no data files found: upload .jsonl, .json, .csv, .parquet or .txt files (images, audio and video can go with them)")
        dest = self.target(kind, name)
        if dest.exists():
            raise UploadError(f"{dest} already exists; choose another name")
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            diskguard.require(self.root, total, "this upload", margin=1.05)
        except diskguard.DiskError as e:
            raise UploadError(str(e))
        self.sweep()
        uid = secrets.token_hex(12)
        d = self.staging / uid
        d.mkdir(parents=True)
        man = {"id": uid, "kind": kind, "name": name, "note": note.strip(), "files": clean, "total": total, "started": int(time.time()), "target": str(dest)}
        (d / "upload.json").write_text(json.dumps(man))
        return {"id": uid, "target": str(dest), "total": total, "chunk": CHUNK_MAX, "have": [0] * len(clean)}

    def status(self, uid) -> dict:
        """How much of each file is already here: the page goes on from there after a lost connection."""
        man, d = self._manifest(uid), self._dir(uid)
        have = []
        for f in man["files"]:
            p = d / "files" / (f["path"] + ".part")
            done = d / "files" / f["path"]
            have.append(f["size"] if done.is_file() else (p.stat().st_size if p.is_file() else 0))
        return {"id": uid, "target": man["target"], "total": man["total"], "chunk": CHUNK_MAX, "have": have}

    def write(self, uid, index, offset, length: int, stream: BinaryIO) -> dict:
        """Write one piece of file ``index`` that starts at byte ``offset``, reading it from ``stream`` as it comes."""
        man, d = self._manifest(uid), self._dir(uid)
        try:
            index, offset = int(index), int(offset)
        except (TypeError, ValueError):
            raise UploadError("the piece could not be placed")
        if not 0 <= index < len(man["files"]):
            raise UploadError("the piece could not be placed")
        f = man["files"][index]
        if length < 0 or length > CHUNK_MAX:
            raise UploadError(f"a piece is at most {CHUNK_MAX // 2**20} MB")
        if offset < 0 or offset + length > f["size"]:
            raise UploadError(f"{f['path']}: the piece goes past the end of the file")
        part = d / "files" / (f["path"] + ".part")
        final = d / "files" / f["path"]
        key = uid + "/" + str(index)
        with self._lock:
            lock = self._file_locks.setdefault(key, threading.Lock())
        if not lock.acquire(timeout=30):
            raise UploadError("this file is still receiving an earlier piece; try again")
        try:
            if final.is_file():
                raise Behind(f["size"])
            part.parent.mkdir(parents=True, exist_ok=True)
            have = part.stat().st_size if part.is_file() else 0
            if offset != have:
                raise Behind(have)
            got = 0
            with open(part, "ab") as out:
                while got < length:
                    buf = stream.read(min(READ, length - got))
                    if not buf:
                        break
                    out.write(buf)
                    got += len(buf)
            if got < length:                                   # the connection broke inside the piece: keep only whole pieces
                with open(part, "r+b") as out:
                    out.truncate(have)
                raise UploadError("the connection broke while sending; the page sends that piece again")
            have += got
            try:
                os.utime(d)                                    # an upload in progress is never swept as stale
            except OSError:
                pass
            if have == f["size"]:
                os.replace(part, final)
            return {"have": have, "done": have == f["size"]}
        finally:
            lock.release()

    def finish(self, uid) -> dict:
        """Every file has arrived: move the files to data/<name> or models/<name>. Returns the manifest with the final path."""
        man, d = self._manifest(uid), self._dir(uid)
        self.touch_empty(uid)
        missing = [f["path"] for f in man["files"] if not (d / "files" / f["path"]).is_file()]
        if missing:
            raise UploadError(f"{len(missing)} file(s) have not arrived yet, for example {missing[0]}")
        dest = Path(man["target"])
        if dest.exists():
            raise UploadError(f"{dest} appeared while uploading; the files stay in {d / 'files'}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(d / "files", dest)
        self._drop(d)
        return {**man, "path": str(dest)}

    def touch_empty(self, uid) -> None:
        """Make the zero-byte files of an upload: they have no pieces to send."""
        man, d = self._manifest(uid), self._dir(uid)
        for f in man["files"]:
            if f["size"] == 0:
                p = d / "files" / f["path"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()

    def cancel(self, uid) -> dict:
        try:
            d = self._dir(uid)
        except UploadError:
            return {"cancelled": True}
        self._drop(d)
        return {"cancelled": True}

    def sweep(self) -> None:
        """Remove staging folders of uploads left for more than two days."""
        try:
            for d in self.staging.iterdir():
                if ID.match(d.name) and time.time() - d.stat().st_mtime > STALE_S:
                    self._drop(d)
        except OSError:
            pass

    def _drop(self, d: Path) -> None:
        d = Path(d)
        if d.parent != self.staging or not ID.match(d.name):     # only ever a staging folder of ours
            return
        with self._lock:
            for k in [k for k in self._file_locks if k.startswith(d.name + "/")]:
                self._file_locks.pop(k, None)
        shutil.rmtree(d, ignore_errors=True)
