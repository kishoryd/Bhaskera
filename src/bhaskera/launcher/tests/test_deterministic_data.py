"""data.deterministic: Ray keeps the block order and stops assigning blocks by locality, so every run sees the same batches."""
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")
from bhaskera.config import _data_config as parse_data  # noqa: E402
from bhaskera.launcher.train import _data_config  # noqa: E402


def _opts(dc, name="train"):
    """Ray keeps the execution options per dataset (a defaultdict), or as one object in older releases."""
    o = dc._execution_options
    return o[name] if hasattr(o, "__getitem__") else o


def test_off_by_default():
    assert parse_data({}).deterministic is False
    dc = _data_config(SimpleNamespace(data=SimpleNamespace()), ["train"])
    assert dc._execution_options is None or not _opts(dc).preserve_order


def test_on_keeps_order_and_drops_locality():
    assert parse_data({"deterministic": True}).deterministic is True
    dc = _data_config(SimpleNamespace(data=SimpleNamespace(deterministic=True)), ["train"])
    assert _opts(dc).preserve_order is True
    assert _opts(dc, "val").preserve_order is True
    assert dc._enable_shard_locality is False
