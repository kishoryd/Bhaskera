"""Clusters with more than one kind of GPU: the profile's gpu_types, the type a job asks for, and what submit.sh gets."""
from __future__ import annotations

import pytest

from bhaskera.launcher import cluster_profile as cp
from bhaskera.launcher.tests.conftest import PARAM_RUDRA

MIXED = """
name: Mixed
cpus_per_node: 16
mem_per_node: 256G
net_interface: ib0
partitions: [{max_nodes: 8, name: gpu, max_hours: 24}]
default_gpu: h100
gpu_types:
  h100:
    gpu_name: H100 80GB
    gpus_per_node: 4
    peak_tflops: 989
    constraint: h100
    partitions: [{max_nodes: 4, name: hopper, max_hours: 72}]
  gh200:
    gpu_name: GH200 96GB
    gpus_per_node: 1
    gpu_mem_gb: 96
    cpu_arch: aarch64
    venv: /opt/exaai/venv-aarch64
    gres_type: gh200
  a100:
    gpu_name: A100 80GB
    gpus_per_node: 2
"""


@pytest.fixture
def mixed(tmp_path, use_profile):
    f = tmp_path / "mixed.yaml"
    f.write_text(MIXED)
    use_profile(f)
    return f


def test_the_default_type_applies_its_values_over_the_top_level(mixed):
    p = cp.current()
    assert (p.gpu, p.gpu_name, p.gpus_per_node, p.peak_tflops, p.constraint) == ("h100", "H100 80GB", 4, 989.0, "h100")
    assert (p.cpus_per_node, p.mem_per_node, p.net_interface) == (16, "256G", "ib0")       # from the top level
    assert [r.name for r in p.partitions] == ["hopper"]
    assert cp.plan(2) == "hopper 72 4 16 ib0 256G gpu:4 h100 -"


def test_the_job_picks_another_type(mixed, monkeypatch):
    monkeypatch.setenv("BHASKERA_GPU", "gh200")
    cp.reset()
    p = cp.current()
    assert (p.gpu, p.gpus_per_node, p.gpu_mem_gb, p.cpu_arch, p.venv) == ("gh200", 1, 96.0, "aarch64", "/opt/exaai/venv-aarch64")
    assert [r.name for r in p.partitions] == ["gpu"]                 # no partitions of its own: the top-level ones
    assert cp.plan(1) == "gpu 24 1 16 ib0 256G gpu:gh200:1 - /opt/exaai/venv-aarch64"


def test_an_unknown_type_is_refused_with_the_known_ones(mixed, monkeypatch, capsys):
    monkeypatch.setenv("BHASKERA_GPU", "b200")
    cp.reset()
    with pytest.raises(SystemExit):
        cp.plan(1)
    assert "b200" in capsys.readouterr().err
    with pytest.raises(ValueError, match="known: a100, gh200, h100"):
        cp.load(mixed).with_gpu("b200")


def test_a_type_too_small_for_the_job(mixed):
    with pytest.raises(ValueError, match="at most 4 nodes"):
        cp.current().partition_for(5)


def test_gpus_table_marks_the_chosen_type(mixed, capsys):
    assert cp.main(["gpus"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("* h100") and any(l.startswith("  gh200") and "aarch64" in l for l in out)


def test_profiles_without_types_are_unchanged(use_profile):
    use_profile(PARAM_RUDRA)
    p = cp.current()
    assert (p.gpu, p.gpu_types, p.gpus_per_node) == ("", {}, 2)
    assert cp.plan(2) == "gpu-debug 1 2 48 ib0 170G gpu:2 - -"


def test_the_grace_testbed_profile_loads():
    p = cp.load(PARAM_RUDRA.replace("param-rudra", "grace-testbed"))
    h, g = p.with_gpu("h100"), p.with_gpu("gh200")
    assert (h.gpus_per_node, h.constraint, h.partitions[0].name) == (4, "h100", "hopper")
    assert (g.gpus_per_node, g.cpu_arch, g.partitions[0].name) == (1, "aarch64", "grace")


# The node check refuses software that cannot run on the node's GPU, and jobs that landed on the wrong type.

def test_torch_without_kernels_for_the_gpu_is_refused():
    from bhaskera.launcher.nodecheck import software_problem
    msg = software_problem(["sm_80", "sm_86"], (10, 0), "NVIDIA B200", expected_name="")
    assert "no kernels" in msg and "sm_100" in msg


def test_torch_with_kernels_or_ptx_passes():
    from bhaskera.launcher.nodecheck import software_problem
    assert software_problem(["sm_80", "sm_90"], (9, 0), "NVIDIA H100 80GB HBM3", expected_name="") == ""
    assert software_problem(["sm_80", "compute_80"], (9, 0), "NVIDIA H100", expected_name="") == ""
    assert software_problem(["sm_80"], (8, 6), "NVIDIA A40", expected_name="") == ""


def test_wrong_gpu_type_is_refused():
    from bhaskera.launcher.nodecheck import software_problem
    msg = software_problem(["sm_80", "sm_90"], (8, 0), "NVIDIA A100 80GB PCIe", expected_name="H100 80GB")
    assert "submitted for H100" in msg


def test_mixed_gpu_types_need_a_change():
    from bhaskera.launcher.nodecheck import summarize, compile_problems
    rs = [{"host": "a", "ok": True, "problems": [], "gpu": "NVIDIA H100"}, {"host": "b", "ok": True, "problems": [], "gpu": "NVIDIA A100"}]
    text, bad = summarize(rs, 2, remember=False)
    assert "different GPUs" in text and not bad and compile_problems(rs)
