"""Pipeline stages load transformers 5 stacked expert tensors from checkpoints that store one expert at a time."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file
from torch import nn

from bhaskera.distributed.pipeline import _load_stage_weights, _stacked_expert_keys

E, I, H = 3, 4, 5


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(E, 2 * I, H))
        self.down_proj = nn.Parameter(torch.zeros(E, H, I))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = _Experts()
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(torch.zeros(H))


class _Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer()])


def test_keys_follow_transformers_order():
    assert _stacked_expert_keys("model.layers.2.mlp.experts.gate_up_proj", 2) == [
        ["model.layers.2.mlp.experts.0.gate_proj.weight", "model.layers.2.mlp.experts.0.up_proj.weight"],
        ["model.layers.2.mlp.experts.1.gate_proj.weight", "model.layers.2.mlp.experts.1.up_proj.weight"]]
    assert _stacked_expert_keys("model.layers.2.mlp.experts.down_proj", 1) == [["model.layers.2.mlp.experts.0.down_proj.weight"]]
    assert _stacked_expert_keys("model.layers.2.mlp.gate.weight", 4) == []


def test_per_expert_checkpoint_fills_stacked_parameters(tmp_path):
    torch.manual_seed(0)
    t, p = {}, "model.layers.5."
    for e in range(E):
        t[f"{p}mlp.experts.{e}.gate_proj.weight"] = torch.randn(I, H)
        t[f"{p}mlp.experts.{e}.up_proj.weight"] = torch.randn(I, H)
        t[f"{p}mlp.experts.{e}.down_proj.weight"] = torch.randn(H, I)
    t[f"{p}post_attention_layernorm.weight"] = torch.randn(H)
    save_file(t, str(tmp_path / "model.safetensors"))
    stage = _Stage()
    _load_stage_weights(stage, str(tmp_path), [5], tie=False)
    ex = stage.layers[0].mlp.experts
    for e in range(E):
        want = torch.cat([t[f"{p}mlp.experts.{e}.gate_proj.weight"], t[f"{p}mlp.experts.{e}.up_proj.weight"]], dim=0)
        assert torch.equal(ex.gate_up_proj[e], want)
        assert torch.equal(ex.down_proj[e], t[f"{p}mlp.experts.{e}.down_proj.weight"])
    assert torch.equal(stage.layers[0].post_attention_layernorm.weight, t[f"{p}post_attention_layernorm.weight"])


def test_missing_expert_still_names_the_key(tmp_path):
    save_file({"model.layers.0.post_attention_layernorm.weight": torch.zeros(H)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(KeyError, match="gate_up_proj"):
        _load_stage_weights(_Stage(), str(tmp_path), [0], tie=False)


def test_rotary_built_with_or_without_device_argument():
    from bhaskera.distributed.pipeline import build_rotary

    class New(nn.Module):               # transformers 5
        def __init__(self, config):
            super().__init__()
            self.register_buffer("inv_freq", torch.ones(2), persistent=False)

    class Old(New):                     # transformers 4
        def __init__(self, config, device=None):
            super().__init__(config)
            self.device_arg = device

    assert build_rotary(New, object(), "cpu").inv_freq.device.type == "cpu"
    assert build_rotary(Old, object(), "cpu").device_arg == "cpu"
