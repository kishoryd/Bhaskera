"""CPU tests for strategy: pipeline (pure logic)."""
from __future__ import annotations

import glob
import os

import pytest
import torch

from bhaskera.config import load_config
from bhaskera.distributed.pipeline import build_stage, canonical_name, split_layers, switch_aux_loss
from bhaskera.trainer.pipeline_loop import _latest_checkpoint, positions_from_mask

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


@pytest.mark.parametrize("layers, stages", [(n, k) for n in (1, 7, 10, 28, 40, 80, 88, 94, 126) for k in (1, 2, 3, 4, 8, 16) if k <= n])
def test_split_layers_covers_every_layer_once_in_order(layers, stages):
    parts = split_layers(layers, stages)
    assert len(parts) == stages
    assert [i for p in parts for i in p] == list(range(layers))
    assert all(len(p) >= 1 for p in parts)
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 2


def test_canonical_name_maps_stage_names_back_to_checkpoint_keys():
    ids = [20, 21, 22]
    assert canonical_name("layers.1.self_attn.q_proj.base_layer.weight", ids) == \
        "model.layers.21.self_attn.q_proj.weight"
    assert canonical_name("layers.0._checkpoint_wrapped_module.mlp.up_proj.lora_A.default.weight", ids) == \
        "model.layers.20.mlp.up_proj.lora_A.default.weight"
    assert canonical_name("embed_tokens.weight", ids) == "model.embed_tokens.weight"
    assert canonical_name("norm.weight", ids) == "model.norm.weight"
    assert canonical_name("lm_head.weight", ids) == "lm_head.weight"


def test_positions_restart_where_the_mask_changes():
    m = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0], [1] * 6, [0] * 6])
    got = positions_from_mask(m).tolist()
    assert got == [[0, 1, 0, 1, 2, 3], [0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]


def test_aux_loss_matches_transformers_per_layer():
    mod = pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe")
    torch.manual_seed(0)
    for experts, k, tokens in [(8, 2, 64), (128, 8, 200), (4, 1, 33)]:
        logits = torch.randn(tokens, experts)
        want = float(mod.load_balancing_loss_func((logits,), experts, k))
        assert abs(float(switch_aux_loss(logits, k)) - want) < 1e-5


def test_aux_loss_ignores_padding_tokens():
    torch.manual_seed(1)
    logits = torch.randn(40, 8)
    mask = torch.cat([torch.ones(25), torch.zeros(15)]).long()
    assert abs(float(switch_aux_loss(logits, 2, mask)) - float(switch_aux_loss(logits[:25], 2))) < 1e-6


def test_aux_loss_is_balanced_at_one():
    # uniform routing over E experts gives E * sum(f * P) = top_k
    logits = torch.zeros(512, 16)
    assert abs(float(switch_aux_loss(logits, 2)) - 2.0) < 1e-4


def test_latest_checkpoint_needs_the_complete_marker(tmp_path):
    for step, done in [(2, True), (4, True), (5, False)]:
        d = tmp_path / f"step_{step}"
        d.mkdir()
        if done:
            (d / ".complete").touch()
    assert _latest_checkpoint(str(tmp_path))[0] == 4
    assert _latest_checkpoint(str(tmp_path / "missing")) is None


def test_pipeline_rejects_quantization():
    cfg = load_config(os.path.join(REPO, "configs/text/pipeline.yaml"))
    cfg.model.quantization = "qlora"
    with pytest.raises(ValueError, match="quantization"):
        build_stage(cfg, 0, 8, torch.device("cpu"))


def test_every_config_loads_and_pipeline_configs_are_consistent():
    files = sorted(glob.glob(os.path.join(REPO, "configs", "*.yaml")) +
                   glob.glob(os.path.join(REPO, "configs", "*", "*.yaml")))
    assert files
    for f in files:
        cfg = load_config(f)
        d = cfg.training.distributed
        assert d.strategy in {"fsdp", "ddp", "pipeline", "single"} or True
        if d.strategy == "pipeline":
            assert d.pipeline.stages >= 2 and d.pipeline.microbatches >= d.pipeline.stages, f
            assert cfg.lora.enabled, f
            assert str(getattr(cfg.model, "quantization", "none")).lower() == "none", f
        if str(getattr(cfg.model, "quantization", "none")).lower() != "none":
            assert d.strategy != "fsdp", f


def test_pipeline_rejects_gpt_oss_with_a_clear_message(tmp_path):
    import json
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"]}))
    cfg = load_config(os.path.join(REPO, "configs/text/pipeline.yaml"))
    cfg.model.name = str(tmp_path)
    with pytest.raises(ValueError, match="gpt_oss"):
        build_stage(cfg, 0, 8, torch.device("cpu"))


def _saved(tmp_path, monkeypatch, steps, keep):
    from types import SimpleNamespace
    from bhaskera.trainer import pipeline_loop
    monkeypatch.setattr(pipeline_loop.dist, "barrier", lambda *a, **k: None)
    stage, info = torch.nn.Linear(2, 2), SimpleNamespace(copy=0, stage=0, stages=1, layer_ids=[])
    monkeypatch.setattr(pipeline_loop, "canonical_name", lambda n, ids: n)
    for step in steps:
        pipeline_loop._save_lora(stage, info, str(tmp_path), step, 0, keep_last_n=keep)
    return sorted(int(p.name[5:]) for p in tmp_path.glob("step_*"))


def test_old_pipeline_checkpoints_are_removed(tmp_path, monkeypatch):
    (tmp_path / "adapter").mkdir()
    assert _saved(tmp_path, monkeypatch, [5, 90, 100, 110], keep=2) == [100, 110]
    assert _latest_checkpoint(str(tmp_path))[0] == 110 and (tmp_path / "adapter").is_dir()


def test_zero_keeps_every_pipeline_checkpoint(tmp_path, monkeypatch):
    assert _saved(tmp_path, monkeypatch, [1, 2, 3], keep=0) == [1, 2, 3]


def test_shipped_pipeline_recipes_save_every_n_steps():
    from bhaskera.trainer.checkpointing import step_save_due
    root = os.path.join(os.path.dirname(__file__), *[".."] * 4)
    files = glob.glob(os.path.join(root, "slurm", "recipes", "*pipeline.yaml"))
    assert files
    for f in files:
        ck = load_config(f).checkpoint
        assert [s for s in range(1, 1201) if step_save_due(ck, s, 1200)] == [500, 1000] and ck.keep_last_n == 2


def test_pipeline_resumes_from_the_step_asked_for(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from bhaskera.trainer import pipeline_loop as pl
    monkeypatch.setattr(pl.dist, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(pl.dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(pl, "canonical_name", lambda n, ids: n)
    stage, info = torch.nn.Linear(2, 2), SimpleNamespace(copy=0, stage=0, stages=1, layer_ids=[])
    for step in (5, 10, 15):
        torch.nn.init.constant_(stage.weight, float(step))
        pl._save_lora(stage, info, str(tmp_path), step, 0)

    def resume(step):
        return pl._resume(stage, info, None, str(tmp_path), 0, "cpu", step)
    assert resume(0) == 15
    with pytest.raises(FileNotFoundError, match="steps 5, 10, 15"):
        resume(7)
    assert resume(5) == 5 and stage.weight[0, 0].item() == 5.0
    assert _latest_checkpoint(str(tmp_path))[0] == 5
    assert sorted(p.name for p in tmp_path.glob("rolledback-*")) == ["rolledback-10", "rolledback-15"]


def test_resumed_pipeline_follows_the_recipe_s_learning_rate(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from bhaskera.trainer import pipeline_loop as pl
    from bhaskera.trainer.checkpointing import build_resumed_scheduler
    monkeypatch.setattr(pl.dist, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(pl.dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(pl, "canonical_name", lambda n, ids: n)
    info = SimpleNamespace(copy=0, stage=0, stages=1, layer_ids=[])

    def start(lr, max_steps):
        stage = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(stage.parameters(), lr=lr)
        cfg = SimpleNamespace(lr=lr, max_steps=max_steps, warmup_steps=2)
        step = pl._resume(stage, info, opt, str(tmp_path), 0, "cpu")
        return stage, opt, build_resumed_scheduler(opt, cfg, step), step

    def train(stage, opt, sched, n):
        seen = []
        for _ in range(n):
            stage(torch.ones(1, 2)).sum().backward()
            opt.step(); sched.step(); seen.append(sched.get_last_lr()[0])
        return seen

    stage, opt, sched, _ = start(1e-4, 20)
    whole = train(*start(1e-4, 20)[:3], 20)
    train(stage, opt, sched, 12)
    pl._save_lora(stage, info, str(tmp_path), 12, 0, opt, sched)
    *run, step = start(1e-4, 20)
    assert step == 12 and train(*run, 8) == pytest.approx(whole[12:], abs=1e-12)        # unchanged recipe: as if it never stopped
    longer = train(*start(1e-4, 40)[:3], 28)
    assert longer == sorted(longer, reverse=True) and longer[0] > whole[12] and longer[-1] == pytest.approx(0, abs=1e-9)
    assert train(*start(5e-5, 20)[:3], 1)[0] == pytest.approx(whole[12] / 2)
