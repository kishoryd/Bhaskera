"""mm_token_type_ids (transformers 5 multimodal RoPE) is filled in from the media token ids when a batch lacks it."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from bhaskera.models.multimodal import add_mm_token_type_ids


class _VL(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_token_id=7, video_token_id=8)
        self.seen = None

    def forward(self, input_ids=None, image_grid_thw=None, video_grid_thw=None, mm_token_type_ids=None, **kw):
        self.seen = mm_token_type_ids
        return input_ids


class _Text(nn.Module):
    def forward(self, input_ids=None, **kw):
        return input_ids


def test_filled_in_for_media_batches_only():
    m = _VL()
    assert add_mm_token_type_ids(m) and add_mm_token_type_ids(m)          # second call does not wrap again
    ids = torch.tensor([[1, 7, 7, 2, 8, 3]])
    m(input_ids=ids, image_grid_thw=torch.ones(1, 3))
    assert m.seen.tolist() == [[0, 1, 1, 0, 2, 0]] and m.seen.dtype == torch.int32
    m(input_ids=ids)                                                       # text-only batch: left alone
    assert m.seen is None
    given = torch.zeros_like(ids)
    m(input_ids=ids, image_grid_thw=torch.ones(1, 3), mm_token_type_ids=given)
    assert m.seen is given


def test_models_without_the_argument_are_untouched():
    m = _Text()
    assert not add_mm_token_type_ids(m)
    assert "forward" not in m.__dict__
