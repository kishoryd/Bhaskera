"""A checkpoint records the run's shape; resuming on another number of ranks skips the same samples."""
import json

import pytest

pytest.importorskip("torch")
from bhaskera.trainer import checkpointing as ck


def test_same_shape_keeps_cursor():
    meta = {"epoch_batches": 40, "world_size": 4, "micro_batch": 2, "grad_accum": 1, "gpu": "H100"}
    assert ck.resume_plan(meta, 4, 2, 1, "H100") == (40, [])


def test_fewer_ranks_skip_more_batches_and_warn():
    meta = {"epoch_batches": 40, "world_size": 4, "micro_batch": 2, "grad_accum": 1, "gpu": "NVIDIA H100"}
    skip, warn = ck.resume_plan(meta, 2, 2, 1, "NVIDIA A100")
    assert skip == 80                                   # 320 samples already read, 2 ranks x 2 per batch
    assert any("global batch" in w for w in warn) and any("A100" in w for w in warn)


def test_old_checkpoint_without_shape():
    assert ck.resume_plan({"epoch_batches": 7}, 8, 1, 4) == (7, [])


def test_meta_written_with_hardware(tmp_path):
    ck.RUN_SHAPE.clear(); ck.RUN_SHAPE.update(world_size=2, micro_batch=1, grad_accum=8)
    m = ck.hardware_meta()
    assert m["world_size"] == 2 and m["grad_accum"] == 8 and "torch" in m and "gpu" in m
    d = tmp_path / "step_0000010"; d.mkdir()
    (d / "meta.json").write_text(json.dumps({"step": 10, **m}))
    assert ck.read_meta(str(tmp_path), 10)["micro_batch"] == 1
    assert ck.read_meta(str(tmp_path), 11) == {}
