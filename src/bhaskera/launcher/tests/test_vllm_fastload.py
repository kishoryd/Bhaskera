"""The vLLM fast-load plugin (slurm/vllm-plugins/fastload): same tensors as safetensors, and vLLM's reader where needed."""
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")            # the launcher-only test job has no torch; the full one runs these
safetensors_torch = pytest.importorskip("safetensors.torch")
load_file, save_file = safetensors_torch.load_file, safetensors_torch.save_file

PLUGIN = Path(__file__).resolve().parents[4] / "slurm" / "vllm-plugins" / "fastload"
sys.path.insert(0, str(PLUGIN))
import fastload_vllm  # noqa: E402
from fastload_vllm import reader  # noqa: E402


@pytest.fixture
def checkpoint(tmp_path):
    """Five small safetensors files with bf16, int64, fp32 and empty tensors."""
    files = []
    for i in range(5):
        tensors = {f"layers.{i}.weight": torch.randn(64, 32).bfloat16(), f"layers.{i}.ids": torch.arange(7),
                   f"layers.{i}.scale": torch.rand(3), f"layers.{i}.empty": torch.empty(0, 4)}
        path = tmp_path / f"model-{i:05d}.safetensors"
        save_file(tensors, str(path), metadata={"format": "pt"})
        files.append(str(path))
    return files


def expected(files):
    return {name: t for f in files for name, t in load_file(f).items()}


@pytest.mark.parametrize("at_once,budget", [(1, 1), (3, 10**9), (8, 10**9)])
def test_same_tensors_as_safetensors(checkpoint, at_once, budget):
    got = dict(reader.iterate(checkpoint, at_once=at_once, budget=budget, report=lambda _: None))
    want = expected(checkpoint)
    assert got.keys() == want.keys()
    for name, tensor in want.items():
        assert got[name].dtype == tensor.dtype and torch.equal(got[name], tensor), name


def test_files_come_in_the_given_order(checkpoint):
    names = [name for name, _ in reader.iterate(checkpoint, at_once=4, budget=10**9, report=lambda _: None)]
    layers = [int(name.split(".")[1]) for name in names]
    assert layers == sorted(layers)


def test_files_ahead_follows_the_budget(checkpoint):
    size = max(Path(f).stat().st_size for f in checkpoint)
    assert reader.files_ahead(checkpoint, budget=1, at_once=8) == 1
    assert reader.files_ahead(checkpoint, budget=3 * size, at_once=8) == 3
    assert reader.files_ahead(checkpoint, budget=100 * size, at_once=4) == 4


def test_short_file_says_what_to_check(tmp_path):
    path = tmp_path / "cut.safetensors"
    path.write_bytes(b"abc")
    with pytest.raises(ValueError, match="not a safetensors file"):
        reader.read_header(str(path))


def test_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("BHASKERA_LOAD_STREAMS", "3")
    monkeypatch.setenv("BHASKERA_LOAD_BUDGET_GB", "2")
    assert reader.streams() == 3 and reader.budget_bytes() == 2 << 30
    monkeypatch.setenv("BHASKERA_FAST_LOAD", "0")
    assert not reader.enabled()


@pytest.mark.parametrize("strategy,experts,shuffle,own", [
    (None, None, False, False), ("lazy", None, False, False), ("eager", None, False, False),
    ("prefetch", None, False, True), ("torchao", None, False, True), (None, {0, 1}, False, True), (None, None, True, True)])
def test_when_vllm_keeps_its_own_reader(strategy, experts, shuffle, own):
    assert fastload_vllm.uses_own_reader(strategy, experts, shuffle) is own


def test_switched_off_uses_vllm_reader(monkeypatch):
    monkeypatch.setenv("BHASKERA_FAST_LOAD", "0")
    assert fastload_vllm.uses_own_reader(None, None)


def test_iterator_hands_over_to_vllm_reader(checkpoint):
    calls = []

    def vllm_reader(files, use_tqdm, strategy, experts, **options):
        calls.append((strategy, options))
        yield "from-vllm", torch.zeros(1)

    iterator = fastload_vllm.make_iterator(vllm_reader)
    assert [n for n, _ in iterator(checkpoint, False, "prefetch", None, safetensors_prefetch_num_threads=2)] == ["from-vllm"]
    assert calls == [("prefetch", {"safetensors_prefetch_num_threads": 2})]
    names = {n for n, _ in iterator(checkpoint, False, None, None)}
    assert names == set(expected(checkpoint)) and len(calls) == 1


def test_register_swaps_the_reader_once(monkeypatch):
    def vllm_reader(*args, **options):
        yield from ()

    loader = types.SimpleNamespace(safetensors_weights_iterator=vllm_reader)
    package = types.ModuleType("vllm.model_executor.model_loader")
    package.default_loader = loader
    for name in ("vllm", "vllm.model_executor"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", package)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.default_loader", loader)
    fastload_vllm.register()
    fastload_vllm.register()
    assert loader.safetensors_weights_iterator.original is vllm_reader
