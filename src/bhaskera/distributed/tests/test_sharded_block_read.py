"""Every rank's slices, read with plain reads in background threads (fsdp._block_reader), must equal the same slices
of the full checkpoint tensors: plain, transposed and per-expert entries, any number of ranks. CPU only."""
from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from bhaskera.distributed import fsdp


@pytest.fixture()
def ckpt(tmp_path):
    torch.manual_seed(0)
    a = {"w": torch.randn(10, 6), "b": torch.randn(7), "s": torch.tensor(3.5),
         "x.experts.gate_up_proj": torch.randn(4, 5, 8)}            # stored [E, in, out]
    b = {f"e.{i}.w": torch.randn(6, 3).to(torch.bfloat16) for i in range(4)}
    b.update({f"e.{i}.g": torch.randn(2, 3) for i in range(4)})
    save_file(a, str(tmp_path / "a.safetensors"))
    save_file(b, str(tmp_path / "b.safetensors"))
    return str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors"), a, b


def _rows(n, ranks, r):
    k = -(-n // ranks)
    return slice(min(n, r * k), min(n, (r + 1) * k))


@pytest.mark.parametrize("ranks", [1, 3, 4])
def test_each_rank_reads_its_own_rows(ckpt, ranks):
    fa, fb, a, b = ckpt
    stacked = torch.stack([torch.cat([b[f"e.{i}.w"].float(), b[f"e.{i}.g"]], 0) for i in range(4)])
    per_expert = torch.stack([b[f"e.{i}.w"] for i in range(4)])
    want, items = [], []
    for r in range(ranks):
        for shape, entry, full in [
            ((10, 6), (fa, "w"), a["w"]),
            ((7,), (fa, "b"), a["b"]),
            ((4, 8, 5), (fa, "x.experts.gate_up_proj", True), a["x.experts.gate_up_proj"].transpose(1, 2)),
            ((4, 6, 3), [(fb, f"e.{i}.w") for i in range(4)], per_expert),
            ((4, 8, 3), [((fb, f"e.{i}.w"), (fb, f"e.{i}.g")) for i in range(4)], stacked),
        ]:
            slices = (_rows(shape[0], ranks, r),) + tuple(slice(None) for _ in shape[1:])
            part = full[slices]
            dst = torch.zeros(part.shape, dtype=torch.float32)
            items.append((dst, shape, entry, slices))
            want.append((dst, part.float()))
    for dst, block in fsdp._block_reader(items, {}):
        fsdp._copy_block(dst, block)
    for dst, part in want:
        assert torch.equal(dst, part)


def test_scalar_and_column_slices(ckpt):
    fa, _, a, _ = ckpt
    assert torch.equal(fsdp._checkpoint_block((), (fa, "s"), (), {}), a["s"])
    got = fsdp._checkpoint_block((10, 6), (fa, "w"), (slice(2, 5), slice(1, 4)), {})
    assert torch.equal(got, a["w"][2:5, 1:4])


def test_read_shard_from_checkpoint_still_works_for_a_whole_tensor(ckpt):
    fa, _, a, _ = ckpt
    dst = torch.zeros(10, 6, dtype=torch.bfloat16)
    fsdp._read_shard_from_checkpoint(dst, {}, fa, "w", torch.device("cpu"))
    assert torch.equal(dst, a["w"].to(torch.bfloat16))


def test_a_read_error_reaches_the_caller(ckpt):
    fa, _, _, _ = ckpt
    import os
    items = [(torch.zeros(10, 6), (10, 6), (fa, "w"), (slice(None), slice(None)))]
    headers: dict = {}
    fsdp._header(fa, headers)
    os.remove(fa)                                    # the header is known; reading the data fails
    reader = fsdp._block_reader(items, headers)
    with pytest.raises(OSError):
        for dst, block in reader:
            fsdp._copy_block(dst, block)


def test_reads_are_spread_over_files(tmp_path):
    from bhaskera.models.fast_load import BlockReader
    jobs = [(f"{f}{i}", f, i, 1, (lambda t=f"{f}{i}": t)) for f in "abc" for i in range(3)]
    order = [tag for tag, _ in BlockReader(jobs, streams=1, window=1)]
    assert order == ["a0", "b0", "c0", "a1", "b1", "c1", "a2", "b2", "c2"]
