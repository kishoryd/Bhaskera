"""model.quantization accepts qlora and its spellings, and refuses anything else instead of training in bf16."""
import pytest

from bhaskera.config import _model_config


@pytest.mark.parametrize("raw,want", [(None, "none"), (False, "none"), ("none", "none"), ("qlora", "qlora"),
                                      ("QLoRA", "qlora"), ("4bit", "qlora"), ("nf4", "qlora")])
def test_known_values(raw, want):
    assert _model_config({"quantization": raw}).quantization == want


def test_missing_is_none():
    assert _model_config({}).quantization == "none"


@pytest.mark.parametrize("raw", ["8bit", "int4", "qlroa"])
def test_unknown_value_refused(raw):
    with pytest.raises(ValueError, match="model.quantization"):
        _model_config({"quantization": raw})
