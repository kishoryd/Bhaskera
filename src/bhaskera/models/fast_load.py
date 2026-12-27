"""Reading a model's safetensors files quickly from a parallel file system (Lustre, GPFS, NFS).

Loaders read a checkpoint through a memory map, one file after the other. On a parallel file system each file usually
sits on one storage server, and page faults on a map read it in small pieces: measured on one cluster, 0.7 GB/s for
transformers and vLLM, while one plain sequential stream per file reads 1.7 GB/s and eight files at once 7.6 GB/s. The
client there also keeps almost nothing in its page cache, so reading the files ahead of the loader (vLLM's prefetch)
does not help: the pages are gone before the loader looks at them.

CheckpointReader reads whole files into this process's memory, several at once, each with one sequential stream, in
the order the loader will ask for them, and keeps at most a memory budget of them ahead of the loader. A file is let go
once every tensor in it has been handed out. A tensor asked for after its file was let go is read on its own with a
plain read, so the result is always complete, only slower.

fast_from_pretrained() makes transformers' from_pretrained read through a CheckpointReader: it stands in for
safetensors.safe_open inside transformers while the model loads, so transformers' own key renaming, expert stacking,
quantization and placement all apply unchanged. Used when every weight goes to a GPU (DDP, QLoRA, serving).

BlockReader reads pieces of tensors (an FSDP rank's rows, an expert-parallel rank's experts) with plain reads in
background threads, spread over the files. distributed/fsdp.py and expert_parallel.py read through it.

BHASKERA_FAST_LOAD=0 turns all of this off (one plain read at a time for the pieces). BHASKERA_LOAD_STREAMS sets the
files read at once per process (8), BHASKERA_LOAD_BUDGET_GB the memory kept ahead of the loader.
"""
from __future__ import annotations

import collections
import contextlib
import json
import logging
import mmap
import os
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator, Optional

import torch

logger = logging.getLogger(__name__)

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
          "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
          "BOOL": torch.bool}
for _name, _attr in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2"), ("U16", "uint16"), ("U32", "uint32"),
                     ("U64", "uint64")):
    if hasattr(torch, _attr):
        DTYPES[_name] = getattr(torch, _attr)

CHUNK = 64 << 20          # one read call; large reads keep the file system's read-ahead busy


def enabled() -> bool:
    return os.environ.get("BHASKERA_FAST_LOAD", "1") != "0"


def read_header(path: str) -> tuple[int, dict]:
    """(byte offset where the tensor data starts, {name: {"dtype", "shape", "data_offsets"}}) of one safetensors file."""
    with open(path, "rb", buffering=0) as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        n = struct.unpack("<Q", raw)[0]
        meta = json.loads(f.read(n))
    return 8 + n, meta


def _natural_key(name: str) -> list:
    """Numbers compared as numbers (layers.2 before layers.10), as transformers orders checkpoint keys."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", name)]


def _load_order(names: list[str]) -> list[str]:
    try:
        from transformers.core_model_loading import dot_natural_key
        return sorted(names, key=dot_natural_key)
    except Exception:
        return sorted(names, key=_natural_key)


def checkpoint_files(folder: str) -> list[str]:
    """The safetensors files of a model folder (from its index when there is one), or [] when it has none."""
    index = os.path.join(folder, "model.safetensors.index.json")
    try:
        if os.path.exists(index):
            with open(index) as f:
                names = sorted(set(json.load(f)["weight_map"].values()))
            return [os.path.join(folder, n) for n in names]
        single = os.path.join(folder, "model.safetensors")
        return [single] if os.path.exists(single) else []
    except (OSError, ValueError, KeyError):
        return []


def _host_available() -> float:
    try:
        from .loader import _host_mem_available
        return _host_mem_available()
    except Exception:
        return float("inf")


def default_budget(files: list[str]) -> int:
    """Bytes of checkpoint files one loading process keeps in memory ahead of the loader: 40% of the memory it may still
    use, shared among the processes of this node, at most 64 GB, and never less than two of the largest file."""
    sizes = [os.path.getsize(f) for f in files] or [0]
    local = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1))
    avail = _host_available()
    budget = 64 << 30 if avail == float("inf") else int(0.4 * avail / local)
    budget = min(budget, 64 << 30)
    if "BHASKERA_LOAD_BUDGET_GB" in os.environ:
        budget = int(float(os.environ["BHASKERA_LOAD_BUDGET_GB"]) * (1 << 30))
    return max(budget, 2 * max(sizes))


def default_streams() -> int:
    """Files read at once by one loading process (BHASKERA_LOAD_STREAMS, default 8); one when fast load is off."""
    if not enabled():
        return 1
    return max(1, int(os.environ.get("BHASKERA_LOAD_STREAMS", "8")))


def new_buffer(n: int):
    """A writable buffer of n bytes for a whole file: anonymous memory that the read itself faults in. A bytearray is
    zero-filled by Python before the read starts, and MAP_POPULATE faults every page in while holding the process's
    memory lock, which stalls the other reading threads: 1.45 and 1.7 GB/s for eight files at once, against 4.1 GB/s
    here (measured on one cluster). Huge pages are asked for where the system allows them."""
    if n == 0:
        return bytearray(0)
    try:
        m = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | getattr(mmap, "MAP_ANONYMOUS", 0x20))
    except (OSError, ValueError, AttributeError):
        return bytearray(n)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        try:
            m.madvise(mmap.MADV_HUGEPAGE)
        except OSError:
            pass
    return m


class CheckpointReader:
    """Whole safetensors files read into memory by background threads, several at once, ahead of the loader."""

    def __init__(self, files: list[str], budget: Optional[int] = None, streams: Optional[int] = None,
                 order: Optional[list[str]] = None):
        self.files = [os.path.realpath(f) for f in files]
        self.headers = {f: read_header(f) for f in self.files}
        self.size = {f: os.path.getsize(f) for f in self.files}
        self.budget = default_budget(self.files) if budget is None else int(budget)
        self.streams = default_streams() if streams is None else max(1, int(streams))
        self._key_file = {k: f for f in self.files for k in self.headers[f][1] if k != "__metadata__"}
        names = order if order is not None else _load_order(list(self._key_file))
        seen: dict[str, None] = {}
        for k in names:
            f = self._key_file.get(k)
            if f is not None:
                seen.setdefault(f, None)
        for f in self.files:
            seen.setdefault(f, None)
        self._order = list(seen)                    # files in the order the loader will first need them
        self._rank = {f: i for i, f in enumerate(self._order)}
        self._left = {f: {k for k in self.headers[f][1] if k != "__metadata__"} for f in self.files}
        self._state = {f: "waiting" for f in self.files}     # waiting, reading, ready, released, failed
        self._buf: dict = {}
        self._urgent: list[str] = []
        self._used = 0
        self._cond = threading.Condition()
        self._closed = False
        self.read_bytes = 0
        self.read_seconds = 0.0
        self.fallback_reads = 0
        self.read_done: Optional[float] = None       # seconds from the start until every file was read
        self._t0 = time.time()
        self._threads = [threading.Thread(target=self._work, name=f"ckpt-read-{i}", daemon=True)
                         for i in range(min(self.streams, len(self.files)))]
        for t in self._threads:
            t.start()

    # -- background reading ---------------------------------------------------------------------------------------
    def _pick(self) -> Optional[str]:
        for f in self._urgent:
            if self._state[f] == "waiting":
                return f
        for f in self._order:
            if self._state[f] == "waiting":
                return f if self._used + self.size[f] <= self.budget or self._used == 0 else None
        return None

    def _work(self) -> None:
        while True:
            with self._cond:
                f = self._pick()
                while f is None and not self._closed:
                    self._cond.wait(0.5)
                    f = self._pick()
                if self._closed:
                    return
                self._state[f] = "reading"
                self._used += self.size[f]
            t = time.time()
            try:
                buf = self._read_file(f)
            except Exception as e:  # noqa: BLE001 — the tensor is then read on its own, which reports the real error
                logger.warning(f"fast load: reading {os.path.basename(f)} failed ({e}); its tensors are read one by one")
                with self._cond:
                    self._state[f] = "failed"
                    self._used -= self.size[f]
                    self._cond.notify_all()
                continue
            with self._cond:
                self.read_seconds += time.time() - t
                self.read_bytes += len(buf)
                if self._closed:
                    self._used -= self.size[f]
                    return
                self._buf[f] = buf
                self._state[f] = "ready"
                if not self._left[f]:
                    self._release(f)
                if self.read_done is None and not any(v in ("waiting", "reading") for v in self._state.values()):
                    self.read_done = time.time() - self._t0
                self._cond.notify_all()

    @staticmethod
    def _read_file(f: str):
        size = os.path.getsize(f)
        buf = new_buffer(size)
        view, got = memoryview(buf), 0
        with open(f, "rb", buffering=0) as fh:
            while got < size:
                k = fh.readinto(view[got:got + CHUNK])
                if not k:
                    raise EOFError(f"{f} ends early")
                got += k
        del view
        return buf

    def _release(self, f: str) -> None:
        if self._buf.pop(f, None) is not None:
            self._used -= self.size[f]
        self._state[f] = "released"

    # -- handing out tensors --------------------------------------------------------------------------------------
    def file_of(self, key: str) -> Optional[str]:
        return self._key_file.get(key)

    def info(self, f: str, key: str) -> tuple[torch.dtype, list[int], int, int]:
        start, meta = self.headers[f]
        m = meta[key]
        a, b = m["data_offsets"]
        return DTYPES[m["dtype"]], list(m["shape"]), start + a, b - a

    def tensor(self, f: str, key: str) -> torch.Tensor:
        """One tensor, as stored (CPU). A view of the file's buffer while the file is in memory, else read on its own."""
        f = os.path.realpath(f)
        dtype, shape, off, n = self.info(f, key)
        with self._cond:
            st = self._state[f]
            if st == "waiting":
                if f not in self._urgent:
                    self._urgent.append(f)
                self._make_room(f)
                self._cond.notify_all()
            while self._state[f] in ("waiting", "reading"):
                self._cond.wait()
            buf = self._buf.get(f)
            self._left[f].discard(key)
        if buf is None:                          # let go of already, or could not be read whole
            out = read_range(f, off, n, dtype, shape)
            with self._cond:
                self.fallback_reads += 1
            return out
        t = _view(buf, off, n, dtype, shape)
        with self._cond:
            if not self._left[f] and self._state[f] == "ready":
                self._release(f)                 # the views handed out keep the bytes alive as long as they need them
                self._cond.notify_all()
        return t

    def _make_room(self, f: str) -> None:
        """The loader needs f now and memory is full: let go of files the loader has already moved past."""
        if self._used + self.size[f] <= self.budget:
            return
        r = self._rank[f]
        for g in self._order:
            if self._rank[g] >= r - 1:
                break
            if self._state[g] == "ready":
                self._release(g)
                if self._used + self.size[f] <= self.budget:
                    return

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._buf.clear()
            self._used = 0
            self._cond.notify_all()

    def summary(self) -> str:
        wall = time.time() - self._t0
        gb = self.read_bytes / 1e9
        done = f", files read in {self.read_done:.1f} s" if self.read_done is not None else ""
        return (f"{gb:.1f} GB in {wall:.1f} s ({gb / wall if wall else 0:.2f} GB/s){done}, {self.streams} files at a time, "
                f"{self.budget / 2**30:.0f} GiB ahead at most" + (f", {self.fallback_reads} tensors read on their own"
                                                                  if self.fallback_reads else ""))


def _view(buf, off: int, n: int, dtype: torch.dtype, shape: list[int]) -> torch.Tensor:
    if n == 0:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(buf, dtype=torch.uint8, count=n, offset=off).view(dtype).view(shape)


def read_range(f: str, off: int, n: int, dtype: torch.dtype, shape: list[int]) -> torch.Tensor:
    """n bytes at off, read with plain reads (no memory map) into a new tensor of the given dtype and shape."""
    out = torch.empty(n, dtype=torch.uint8)
    if n:
        view, got = memoryview(out.numpy()), 0
        with open(f, "rb", buffering=0) as fh:
            fh.seek(off)
            while got < n:
                k = fh.readinto(view[got:got + CHUNK])
                if not k:
                    raise EOFError(f"{f} ends early")
                got += k
    return out.view(dtype).view(shape)


def read_rows(f: str, key: str, lo: int, hi: int, header: Optional[tuple[int, dict]] = None) -> torch.Tensor:
    """Rows lo:hi (dim 0) of one tensor, as stored, read with one plain read of their byte range."""
    start, meta = header or read_header(f)
    m = meta[key]
    dtype, shape = DTYPES[m["dtype"]], list(m["shape"])
    row = dtype.itemsize
    for s in shape[1:]:
        row *= s
    return read_range(f, start + m["data_offsets"][0] + lo * row, (hi - lo) * row, dtype, [hi - lo, *shape[1:]])


def read_tensor(f: str, key: str, header: Optional[tuple[int, dict]] = None) -> torch.Tensor:
    """One whole tensor, as stored, read with one plain read."""
    start, meta = header or read_header(f)
    m = meta[key]
    a, b = m["data_offsets"]
    return read_range(f, start + a, b - a, DTYPES[m["dtype"]], list(m["shape"]))


class BlockReader:
    """Pieces of checkpoint tensors read by background threads, at most `window` bytes ahead of the consumer.

    jobs: (tag, file, byte offset, bytes, read function). They run spread over the files (one from each file in turn,
    each file front to back), so that several storage servers work at once, and come back as (tag, result) in that
    same order. Reading starts when the reader is made, so it runs alongside whatever the caller does before it
    iterates. A failed read raises in the consumer."""

    def __init__(self, jobs: list[tuple], streams: Optional[int] = None, window: Optional[int] = None):
        by_file: dict[str, list] = {}
        for job in jobs:
            by_file.setdefault(job[1], []).append(job)
        queues = [collections.deque(sorted(q, key=lambda j: j[2])) for q in by_file.values()]
        self._order: list[tuple] = []
        while queues:
            for q in list(queues):
                self._order.append(q.popleft())
                if not q:
                    queues.remove(q)
        self.streams = default_streams() if streams is None else max(1, int(streams))
        self.window = min(8 << 30, default_budget([])) if window is None else int(window)
        self.bytes = sum(j[3] for j in self._order)
        self._pool = ThreadPoolExecutor(self.streams, thread_name_prefix="ckpt-block")
        self._pending: collections.deque = collections.deque()
        self._next = 0
        self._inflight = 0
        self._t0 = time.time()
        self._fill()

    def _fill(self) -> None:
        while self._next < len(self._order) and (not self._pending or self._inflight < self.window):
            tag, _f, _off, n, fn = self._order[self._next]
            self._next += 1
            self._pending.append((tag, n, self._pool.submit(fn)))
            self._inflight += n

    def __iter__(self) -> Iterator[tuple]:
        try:
            while self._pending:
                tag, n, fut = self._pending.popleft()
                out = fut.result()
                self._inflight -= n
                self._fill()
                yield tag, out
        finally:
            self.close()

    def close(self) -> None:
        for _, _, fut in self._pending:
            fut.cancel()
        self._pending.clear()
        self._next = len(self._order)
        self._pool.shutdown(wait=True)

    def summary(self) -> str:
        wall = time.time() - self._t0
        gb = self.bytes / 1e9
        return f"{gb:.1f} GB in {wall:.1f} s ({gb / wall if wall else 0:.2f} GB/s, {self.streams} reads at a time)"


class _Slice:
    """What safe_open(...).get_slice(key) returns, served from a CheckpointReader."""

    def __init__(self, reader: CheckpointReader, f: str, key: str):
        self._r, self._f, self._k = reader, f, key
        m = reader.headers[f][1][key]
        self._dtype, self._shape = m["dtype"], list(m["shape"])

    def get_shape(self) -> list[int]:
        return list(self._shape)

    def get_dtype(self) -> str:
        return self._dtype

    def __getitem__(self, idx):
        return self._r.tensor(self._f, self._k)[idx]


class _File:
    """What safetensors.safe_open returns, for one file of a CheckpointReader."""

    def __init__(self, reader: CheckpointReader, f: str):
        self._r, self._f = reader, f
        self._meta = reader.headers[f][1]

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def keys(self) -> list[str]:
        return sorted(k for k in self._meta if k != "__metadata__")

    def offset_keys(self) -> list[str]:
        return sorted((k for k in self._meta if k != "__metadata__"), key=lambda k: self._meta[k]["data_offsets"][0])

    def metadata(self) -> Optional[dict]:
        return self._meta.get("__metadata__")

    def get_slice(self, key: str) -> _Slice:
        return _Slice(self._r, self._f, key)

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._r.tensor(self._f, key)


_AUTO_MAPS = ("auto", "balanced", "balanced_low_0", "sequential")


def _onto_gpu(device_map, files: list[str]) -> bool:
    """Whether from_pretrained places every weight on a GPU (the case this reader is for). On the CPU a memory-mapped
    load keeps the weights in the page cache instead of in this process's memory, which CPU loaders rely on; and a
    weight left on the CPU would keep its whole file in memory. device_map="auto" counts when the files fit in the
    GPUs with room to spare."""
    if isinstance(device_map, (int, torch.device)) or (isinstance(device_map, str) and device_map not in _AUTO_MAPS):
        device_map = {"": device_map}
    if isinstance(device_map, str):
        try:
            if not torch.cuda.is_available():
                return False
            total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count()))
            return sum(os.path.getsize(f) for f in files) <= 0.85 * total
        except Exception:  # noqa: BLE001
            return False
    if not isinstance(device_map, dict) or not device_map:
        return False
    for d in device_map.values():
        if isinstance(d, int):
            continue
        name = str(d.type if isinstance(d, torch.device) else d)
        if not name.startswith("cuda"):
            return False
    return True


def local_folder(name: str) -> Optional[str]:
    """The folder holding a model's files: the name itself when it is a folder, else its copy in the Hugging Face cache
    (never downloads). None when neither exists."""
    if not name:
        return None
    if os.path.isdir(name):
        return name
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(name, local_files_only=True)
        return path if os.path.isdir(path) else None
    except Exception:  # noqa: BLE001
        return None


@contextlib.contextmanager
def fast_from_pretrained(name: str, device_map=None, force: bool = False) -> Iterator[Optional[CheckpointReader]]:
    """Inside this block, transformers' from_pretrained reads this model's safetensors files through a
    CheckpointReader. Does nothing (yields None) when turned off, when the model has no local safetensors files, or
    when the weights do not all go to GPUs (force=True skips that last check, for tests)."""
    folder = local_folder(name) if enabled() else None
    files = checkpoint_files(folder) if folder else []
    if not files or not (force or _onto_gpu(device_map, files)):
        yield None
        return
    try:
        import transformers.modeling_utils as mu
        original = mu.safe_open
        reader = CheckpointReader(files)
    except Exception as e:  # noqa: BLE001 — never block a load over the faster path
        logger.warning(f"fast load not used ({e})")
        yield None
        return
    known = set(reader.files)

    def safe_open(filename, framework="pt", device="cpu", **kw):
        path = os.path.realpath(os.fspath(filename))
        if framework in ("pt", "torch") and str(device) == "cpu" and path in known:
            return _File(reader, path)
        return original(filename, framework=framework, device=device, **kw)

    mu.safe_open = safe_open
    try:
        yield reader
        logger.info(f"fast load of {os.path.basename(os.path.normpath(folder))}: {reader.summary()}")
    finally:
        mu.safe_open = original
        reader.close()
