"""Image classifiers (trainer/vision_loop.py): settings, model building, and one real training run on a GPU."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from bhaskera.config import Config
from bhaskera.models.multimodal import normalize_kind
from bhaskera.trainer import vision_loop as vl


def _tiny_vit(tmp_path, classes=3):
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    c = ViTConfig(image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64, num_labels=classes)
    d = tmp_path / "vit"
    ViTForImageClassification(c).save_pretrained(d)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(d)
    return str(d)


def _cfg(model, strategy="ddp", lora=False, **data):
    return Config.from_dict({"model": {"name": model, "kind": "vit"}, "lora": {"enabled": lora, "r": 4, "alpha": 8},
                             "data": {"train_path": "/x.jsonl", "class_names": ["a", "b"], **data},
                             "training": {"max_steps": 3, "batch_size": 4, "lr": 1e-3, "warmup_steps": 1, "distributed": {"strategy": strategy}},
                             "checkpoint": {"enabled": False}})


def test_vit_is_a_model_kind_of_its_own():
    assert normalize_kind("vit") == normalize_kind("image_classification") == "image_classifier"
    assert _cfg("m").data.class_names == ["a", "b"]


def test_settings_an_image_classifier_cannot_use():
    assert vl.check_settings(_cfg("m")) == []
    bad = Config.from_dict({"model": {"name": "m", "kind": "vit", "quantization": "qlora"},
                            "training": {"distributed": {"strategy": "pipeline", "context_parallel": 2}}})
    text = " ".join(vl.check_settings(bad))
    assert "pipeline" in text and "QLoRA" in text and "context" in text and "train_path" in text


def test_classifier_gets_a_new_head_and_lora_finds_the_attention(tmp_path):
    path = _tiny_vit(tmp_path, classes=7)
    m = vl.build_classifier(_cfg(path), ["a", "b"])
    assert m.config.num_labels == 2 and m.config.id2label == {0: "a", 1: "b"}
    assert len(vl.blocks(m)) == 3 and vl.tokens_per_image(m) == 17
    lm = vl.build_classifier(_cfg(path, lora=True), ["a", "b"])
    trained = [n for n, p in lm.named_parameters() if p.requires_grad]
    assert any("lora_A" in n and ("q_proj" in n or "query" in n) for n in trained) and any("classifier" in n for n in trained)
    assert sum(p.numel() for p in lm.parameters() if p.requires_grad) < sum(p.numel() for p in lm.parameters()) / 2


class _Rows:
    """Stands in for a Ray dataset shard: iter_batches over a list of rows."""
    def __init__(self, rows):
        self.rows = rows

    def iter_batches(self, batch_size, batch_format="numpy", drop_last=False, **_):
        import numpy as np
        for i in range(0, len(self.rows), batch_size):
            chunk = self.rows[i:i + batch_size]
            if drop_last and len(chunk) < batch_size:
                return
            yield {"image": np.array([r["image"] for r in chunk]), "label": np.array([r["label"] for r in chunk])}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_real_training_run_learns_two_colours(tmp_path):
    from PIL import Image
    path = _tiny_vit(tmp_path)
    rows = []
    for i in range(24):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (40, 40), (255, 0, 0) if i % 2 else (0, 0, 255)).save(p)
        rows.append({"image": str(p), "label": i % 2})
    cfg = _cfg(path)
    cfg.training.max_steps = 30
    cfg.training.eval_steps = 0
    cfg.checkpoint.enabled = True
    cfg.checkpoint.save_dir = str(tmp_path / "out")
    logged = []
    tracker = SimpleNamespace(log=lambda m, s: logged.append((s, m)))
    last = vl.train_vision(cfg=cfg, dataset=_Rows(rows), val_dataset=_Rows(rows[:8]), rank=0, local_rank=0, world_size=1, tracker=tracker)
    assert last["eval_accuracy"] == 1.0, last
    assert last["throughput/images_per_s"] > 0 and logged[-1][0] == 30
    assert (tmp_path / "out" / "final" / "classes.txt").read_text().split() == ["a", "b"]


def test_parameters_a_classifier_never_uses_are_frozen(tmp_path):
    """DINOv2's mask_token gets no gradient in classification; left trainable it stops DDP at the second step."""
    from transformers import Dinov2Config, Dinov2ForImageClassification, BitImageProcessor
    d = tmp_path / "dino"
    Dinov2ForImageClassification(Dinov2Config(image_size=28, patch_size=14, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                              intermediate_size=64)).save_pretrained(d)
    m = vl.build_classifier(_cfg(str(d)), ["a", "b"])
    frozen = [n for n, p in m.named_parameters() if not p.requires_grad]
    assert any(n.endswith("mask_token") for n in frozen) and all(n.endswith("mask_token") for n in frozen)
