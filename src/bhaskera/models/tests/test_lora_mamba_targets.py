"""Auto LoRA targets on a model with Mamba layers leave out the parts PEFT refuses there."""
from __future__ import annotations

import torch.nn as nn

from bhaskera.models.lora import _without_mamba_parts


class MambaMixer(nn.Module):
    """Stands in for a Mamba layer: only its class name matters."""

    def __init__(self):
        super().__init__()
        self.in_proj, self.out_proj = nn.Linear(4, 4), nn.Linear(4, 4)


def test_mamba_parts_are_left_out_only_when_the_model_has_mamba_layers():
    targets = ["q_proj", "o_proj", "in_proj", "out_proj", "conv1d"]
    assert _without_mamba_parts(nn.Sequential(MambaMixer()), targets) == ["q_proj", "o_proj", "in_proj"]
    assert _without_mamba_parts(nn.Sequential(nn.Linear(4, 4)), targets) == targets
    assert _without_mamba_parts(nn.Sequential(MambaMixer()), None) is None
