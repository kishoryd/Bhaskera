"""Read a model's safetensors files with plain whole-file reads, several files at once.

vLLM reads checkpoints through a memory map, one file after the other. On a parallel file system (Lustre, GPFS)
page faults on a map read each file in small pieces: measured on one cluster, Qwen4-35B-A3B (106 GB) took 155 to 210 s
to load that way, while eight plain reads at once read the same files in 17 s. vLLM's own "eager", "prefetch" and
multi-thread modes did not help there (they still read one file at a time, or read through a map).

This module has no vLLM import, so it can be tested without a GPU. Settings, from the environment:
    BHASKERA_FAST_LOAD=0          use vLLM's own reader
    BHASKERA_LOAD_STREAMS=8       files read at once by one loading process
    BHASKERA_LOAD_BUDGET_GB=24    memory one loading process keeps for files read ahead (at least one file)
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import torch

CHUNK = 64 << 20                 # bytes per read call; large reads keep the file system's read-ahead busy
DEFAULT_STREAMS = 8
DEFAULT_BUDGET_GB = 24.0

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
          "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
          "BOOL": torch.bool}
for _name, _attr in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2"), ("U16", "uint16"),
                     ("U32", "uint32"), ("U64", "uint64")):
    if hasattr(torch, _attr):
        DTYPES[_name] = getattr(torch, _attr)


def enabled() -> bool:
    """False when BHASKERA_FAST_LOAD=0 asks for vLLM's own reader."""
    return os.environ.get("BHASKERA_FAST_LOAD", "1") != "0"


def streams() -> int:
    """How many files one loading process reads at once."""
    return max(1, int(os.environ.get("BHASKERA_LOAD_STREAMS", DEFAULT_STREAMS)))


def budget_bytes() -> int:
    """Memory one loading process may hold in files read ahead of vLLM."""
    return int(float(os.environ.get("BHASKERA_LOAD_BUDGET_GB", DEFAULT_BUDGET_GB)) * (1 << 30))


def read_header(path: str) -> tuple[int, dict]:
    """(byte offset where the tensor data starts, the file's JSON header) of one safetensors file."""
    with open(path, "rb", buffering=0) as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file (shorter than 8 bytes)")
        size = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(size))
    return 8 + size, header


def new_buffer(size: int):
    """A writable buffer for a whole file. Anonymous memory is not zero-filled first, unlike a bytearray."""
    if size == 0:
        return bytearray(0)
    try:
        return mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | getattr(mmap, "MAP_ANONYMOUS", 0x20))
    except (OSError, ValueError, AttributeError):
        return bytearray(size)


def read_whole_file(path: str):
    """The whole file in memory, read with large plain reads (no memory map of the file)."""
    size = os.path.getsize(path)
    buf = new_buffer(size)
    view, got = memoryview(buf), 0
    with open(path, "rb", buffering=0) as f:
        while got < size:
            count = f.readinto(view[got:got + CHUNK])
            if not count:
                raise EOFError(f"{path} ends after {got} of {size} bytes; is the file complete?")
            got += count
    del view
    return buf


def tensors_of(path: str, buf) -> Iterator[tuple[str, torch.Tensor]]:
    """(name, tensor) for every tensor of one file already in memory. The tensors are views of buf."""
    start, header = read_header(path)
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype, shape = DTYPES[info["dtype"]], list(info["shape"])
        first, last = info["data_offsets"]
        if last == first:
            yield name, torch.empty(shape, dtype=dtype)
            continue
        raw = torch.frombuffer(buf, dtype=torch.uint8, count=last - first, offset=start + first)
        yield name, raw.view(dtype).view(shape)


def files_ahead(files: list[str], budget: int, at_once: int) -> int:
    """How many files to keep read ahead: as many as the budget holds, at least one, at most at_once."""
    largest = max((os.path.getsize(f) for f in files), default=1) or 1
    return max(1, min(at_once, budget // largest))


def iterate(files: list[str], at_once: int | None = None, budget: int | None = None,
            report=print) -> Iterator[tuple[str, torch.Tensor]]:
    """Every (name, tensor) of the files, file by file in the given order, read several files ahead in threads."""
    at_once = streams() if at_once is None else at_once
    budget = budget_bytes() if budget is None else budget
    ahead = files_ahead(files, budget, at_once)
    started, total = time.time(), 0
    with ThreadPoolExecutor(max_workers=ahead, thread_name_prefix="fast-load") as pool:
        pending: deque = deque()
        queue = list(files)
        while queue or pending:
            while queue and len(pending) < ahead:
                path = queue.pop(0)
                pending.append((path, pool.submit(read_whole_file, path)))
            path, future = pending.popleft()
            buf = future.result()
            total += len(buf)
            yield from tensors_of(path, buf)
            del buf, future
    seconds = time.time() - started
    report(f"fast load: {total / 1e9:.1f} GB in {seconds:.1f} s ({total / 1e9 / max(seconds, 1e-6):.2f} GB/s), "
           f"{ahead} files at a time")
