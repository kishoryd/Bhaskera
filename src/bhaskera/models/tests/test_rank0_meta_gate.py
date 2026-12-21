"""When FSDP rank 0 builds on meta instead of loading the whole model (models/loader.py, rank0_builds_on_meta)."""
from types import SimpleNamespace

import pytest

from bhaskera.models import loader


def _cfg(path, strategy="fsdp", lora=True, experts=False, remote=False, sharded=True):
    return SimpleNamespace(
        model=SimpleNamespace(name=str(path), trust_remote_code=remote),
        lora=SimpleNamespace(enabled=lora, include_experts=experts),
        training=SimpleNamespace(distributed=SimpleNamespace(strategy=strategy,
                                                             fsdp=SimpleNamespace(sharded_load=sharded))))


@pytest.fixture
def ckpt(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 1000)
    return tmp_path


def test_big_checkpoint_goes_meta(ckpt, monkeypatch):
    monkeypatch.delenv("BHASKERA_RANK0_META", raising=False)
    monkeypatch.setattr(loader, "_host_mem_available", lambda: 1000.0)
    assert loader.rank0_builds_on_meta(_cfg(ckpt))


def test_small_checkpoint_loads_real(ckpt, monkeypatch):
    monkeypatch.delenv("BHASKERA_RANK0_META", raising=False)
    monkeypatch.setattr(loader, "_host_mem_available", lambda: 10_000.0)
    assert not loader.rank0_builds_on_meta(_cfg(ckpt))


@pytest.mark.parametrize("kw", [dict(strategy="ddp"), dict(experts=True), dict(remote=True), dict(sharded=False)])
def test_never_outside_plain_fsdp(ckpt, monkeypatch, kw):
    monkeypatch.setenv("BHASKERA_RANK0_META", "1")
    assert not loader.rank0_builds_on_meta(_cfg(ckpt, **kw))


def test_env_forces(ckpt, monkeypatch):
    monkeypatch.setattr(loader, "_host_mem_available", lambda: 10_000.0)
    monkeypatch.setenv("BHASKERA_RANK0_META", "1")
    assert loader.rank0_builds_on_meta(_cfg(ckpt))
    monkeypatch.setattr(loader, "_host_mem_available", lambda: 1.0)
    monkeypatch.setenv("BHASKERA_RANK0_META", "0")
    assert not loader.rank0_builds_on_meta(_cfg(ckpt))


def test_lora_materialized_like_peft():
    import torch
    from accelerate import init_empty_weights
    from peft import LoraConfig, get_peft_model

    with init_empty_weights():
        m = get_peft_model(torch.nn.Sequential(torch.nn.Linear(8, 8)), LoraConfig(r=2, target_modules=["0"]))
    loader._materialize_lora_on_cpu(m)
    a = [p for n, p in m.named_parameters() if "lora_A" in n][0]
    b = [p for n, p in m.named_parameters() if "lora_B" in n][0]
    assert not a.is_meta and a.abs().sum() > 0
    assert not b.is_meta and b.abs().sum() == 0


def test_cgroup_v2_limit_caps_memory(tmp_path):
    cg = tmp_path / "cgroup"
    (cg / "job_1" / "step_0").mkdir(parents=True)
    (cg / "job_1" / "memory.max").write_text(str(180 * 2**30))
    (cg / "job_1" / "memory.current").write_text(str(30 * 2**30))
    (cg / "job_1" / "step_0" / "memory.max").write_text("max")
    (cg / "job_1" / "step_0" / "memory.current").write_text("0")
    f = tmp_path / "self_cgroup"
    f.write_text("0::/job_1/step_0\n")
    assert loader._cgroup_headroom(str(f), str(cg)) == 150 * 2**30


def test_cgroup_v1_limit_caps_memory(tmp_path):
    cg = tmp_path / "cgroup"
    (cg / "memory" / "slurm" / "job_2").mkdir(parents=True)
    (cg / "memory" / "slurm" / "job_2" / "memory.limit_in_bytes").write_text(str(100))
    (cg / "memory" / "slurm" / "job_2" / "memory.usage_in_bytes").write_text(str(40))
    f = tmp_path / "self_cgroup"
    f.write_text("5:memory:/slurm/job_2\n3:cpu,cpuacct:/slurm/job_2\n")
    assert loader._cgroup_headroom(str(f), str(cg)) == 60


def test_no_cgroup_means_no_cap(tmp_path):
    assert loader._cgroup_headroom(str(tmp_path / "missing"), str(tmp_path)) == float("inf")
