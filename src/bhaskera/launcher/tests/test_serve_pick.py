"""The serving engine choice (Ray Serve / vLLM) and the multi-node arguments."""
from __future__ import annotations

import json
import shlex

import pytest

from bhaskera.launcher import recommend, serve_pick, serve_vllm

ALL = {"ray": True, "transformers": True, "vllm": True}


def m(params, layers=40, kv=8, hd=128, **kw):
    return {"name": "m", "params_b": params, "layers": layers, "kv_heads": kv, "head_dim": hd, **kw}


def test_default_is_vllm_for_a_text_model_that_fits_one_node_even_for_one_person():
    r = serve_pick.pick(m(14), 4096, 1, have=ALL)
    assert r["engine"] == "vllm" and r["nodes"] == 1 and "even for one person" in " ".join(r["why"])
    no_vllm = serve_pick.pick(m(14), 4096, 1, have={"ray": True, "transformers": True, "vllm": False})
    assert no_vllm["engine"] == "ray" and no_vllm["fallback_from"] == "vllm"


def test_multimodal_always_ray():
    r = serve_pick.pick(m(30, multimodal=True), 200_000, 100, have=ALL)
    assert r["engine"] == "ray" and "Ray Serve is the default" in r["why"][0]


def test_long_conversation_or_many_users_go_to_vllm():
    long = serve_pick.pick(m(14), 64_000, 1, have=ALL)
    assert long["engine"] == "vllm" and "key/value cache" in " ".join(long["why"])
    many = serve_pick.pick(m(14), 2048, 40, have=ALL)
    assert many["engine"] == "vllm" and "continuous batching" in " ".join(many["why"])


def test_a_model_too_big_for_one_node_is_split_over_nodes_by_vllm():
    r = serve_pick.pick(m(235, layers=94, kv=4), 8192, 1, gpus_per_node=2, gpu_mem_gb=80, have=ALL)
    assert r["engine"] == "vllm" and r["nodes"] >= 4 and r["tensor_parallel"] == 2 and r["pipeline_parallel"] == r["nodes"]
    one_node = serve_pick.pick(m(70), 4096, 1, gpus_per_node=2, gpu_mem_gb=80, have=ALL)           # 140 GB over 2 x 70 GB usable
    assert one_node["nodes"] == 2 and one_node["engine"] == "vllm"
    capped = serve_pick.pick(m(700), 4096, 1, max_nodes=4, have=ALL)
    assert capped["nodes"] == 4 and any("only 4 are allowed" in w for w in capped["warnings"])


def test_gpus_of_one_node_for_a_model_that_needs_a_few():
    r = serve_pick.pick(m(30), 4096, 1, gpus_per_node=8, gpu_mem_gb=40, have=ALL)
    assert r["nodes"] == 1 and r["tensor_parallel"] == 2 and "need 2 GPUs of one node" in " ".join(r["why"])


def test_falls_back_to_what_is_installed_and_says_so():
    r = serve_pick.pick(m(14), 64_000, 1, have={"ray": True, "transformers": True, "vllm": False})
    assert r["engine"] == "ray" and r["fallback_from"] == "vllm" and any("install-vllm.sh" in w for w in r["warnings"])
    big = serve_pick.pick(m(235), 4096, 1, have={"ray": True, "transformers": True, "vllm": False})
    assert big["fallback_from"] == "vllm" and any("no engine here can serve this" in w for w in big["warnings"])


def test_kv_size_from_the_models_own_layers():
    assert abs(serve_pick.kv_gb_per_1k(m(14, layers=40, kv=8, hd=128)) - 0.164) < 0.002
    assert serve_pick.kv_gb_per_1k({"params_b": 14}) > 0


def test_cli_and_recommend_serve(tmp_path, capsys):
    model = tmp_path / "Qwen3-14B"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 40, "num_key_value_heads": 8, "num_attention_heads": 40,
                                                   "hidden_size": 5120, "torch_dtype": "bfloat16"}))
    (model / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 29_600_000_000}}))
    assert serve_pick.main([str(model), "--context", "100000", "--gpus-per-node", "2", "--gpu-mem", "80"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("serve with") and "key/value cache" in out
    assert recommend.main([str(model), "--serve", "--context", "2048", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["engine"] in ("ray", "vllm")
    assert serve_pick.main(["my-model"]) == 1


def test_the_engines_are_ray_vllm_and_transformers(capsys):
    from bhaskera.launcher import serve
    assert set(serve_pick.installed()) == {"ray", "transformers", "vllm"}
    with pytest.raises(SystemExit):
        serve.main(["--model", "/m", "--engine", "other"])
    assert "invalid choice" in capsys.readouterr().err


def test_resolve_replaces_engine_auto_for_submit_sh(tmp_path, monkeypatch):
    model = tmp_path / "big"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 94, "num_key_value_heads": 4, "num_attention_heads": 64, "hidden_size": 4096}))
    (model / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 470_000_000_000}}))
    monkeypatch.setattr(serve_pick, "installed", lambda env=None: ALL)
    out = shlex.split(" ".join(shlex.quote(x) for x in serve_pick.resolve_args(["--model", str(model), "--engine", "auto", "--context-len", "8192"])))
    assert out[out.index("--engine") + 1] == "vllm" and int(out[out.index("--nodes") + 1]) >= 4 and "--tensor-parallel" in out
    same = ["--model", "/m", "--engine", "ray"]
    assert serve_pick.resolve_args(same) == same                                    # not auto: unchanged
    with pytest.raises(recommend.RecommendError):
        serve_pick.resolve_args(["--engine", "auto"])
    assert serve_pick.main(["resolve", "--model", str(model), "--engine", "auto"]) == 0


def test_vllm_pipeline_parallel_uses_the_ray_backend():
    cmd = serve_vllm.build_command("py", "/m", None, 9001, tensor_parallel=2, pipeline_parallel=4)
    assert cmd[cmd.index("--pipeline-parallel-size") + 1] == "4" and cmd[cmd.index("--distributed-executor-backend") + 1] == "ray"
    assert "--pipeline-parallel-size" not in serve_vllm.build_command("py", "/m", None, 9001)


def test_heads_must_divide_the_gpus_they_are_split_over():
    assert serve_pick.split_problem(16, 8) is None
    msg = serve_pick.split_problem(16, 10)
    assert "16" in msg and "--tensor-parallel 8" in msg and "vLLM" in msg
    assert serve_pick.split_problem(0, 10) is None                           # unknown heads: the engine decides


def test_a_model_that_cannot_be_split_runs_on_one_gpu():
    assert serve_pick.one_gpu_problem("sarvam_moe", 1) is None and serve_pick.one_gpu_problem("qwen3_moe", 2) is None
    assert "--tensor-parallel 1" in serve_pick.one_gpu_problem("sarvam_moe", 2)


def test_the_server_refuses_to_split_such_a_model(tmp_path):
    from bhaskera.launcher import serve
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "sarvam_moe", "num_attention_heads": 64}))
    serve._check_gpu_split(str(tmp_path), 1, 1)
    with pytest.raises(serve._UsageError, match="one GPU only"):
        serve._check_gpu_split(str(tmp_path), 2, 1)


def test_thresholds_match_the_documented_32000_tokens():
    assert serve_pick.LONG_TOKENS == 32000
    assert serve_pick.pick(m(1), 32_000, 1, have=ALL)["engine"] == "vllm"


def test_resolve_refuses_when_the_needed_engine_is_missing(tmp_path, monkeypatch, capsys):
    model = tmp_path / "big"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 94, "num_key_value_heads": 4, "num_attention_heads": 64, "hidden_size": 4096}))
    (model / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 470_000_000_000}}))
    monkeypatch.setattr(serve_pick, "installed", lambda env=None: {"ray": True, "transformers": True, "vllm": False})
    with pytest.raises(recommend.RecommendError, match="not installed"):
        serve_pick.resolve_args(["--model", str(model), "--engine", "auto"])
    assert "not installed" in capsys.readouterr().err


def test_vllm_takes_4bit_replicas_and_a_context_limit():
    v = serve_vllm.build_command("py", "/m", None, 9001, four_bit=True, replicas=2, max_model_len=8192)
    assert v[v.index("--quantization") + 1] == "bitsandbytes" and v[v.index("--data-parallel-size") + 1] == "2" and "--max-model-len" in v
    plain = serve_vllm.build_command("py", "/m", None, 9001)
    assert "--quantization" not in plain and "--data-parallel-size" not in plain


def test_the_context_limit_keeps_the_newest_part_of_the_prompt():
    from bhaskera.launcher.serve import fit_context
    assert fit_context(5000, 1024, 0) == (5000, 1024)              # no limit
    assert fit_context(100, 1024, 4096) == (100, 1024)             # fits
    assert fit_context(5000, 1024, 4096) == (3072, 1024)           # too long: the oldest 1928 tokens are left out
    assert fit_context(10, 9000, 4096) == (10, 4086)               # the answer is shortened to fit


# ---- the suggestion in the Start inference form ----
def _model(folder, arch, size_gb, code="", **config):
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"architectures": [arch], "num_hidden_layers": 32, "num_attention_heads": 64, "num_key_value_heads": 8, "hidden_size": 4096,
                                                    "torch_dtype": "bfloat16", **config}))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": int(size_gb * 1e9)}}))
    if code:
        (folder / "modeling_own.py").write_text(code)
    return str(folder)


@pytest.fixture
def vllm_env(tmp_path, monkeypatch):
    """An installed vLLM that lists two models of its own and whose transformers knows one more."""
    home = tmp_path / "vllm"
    packages = home / "lib" / "python3.11" / "site-packages"
    (packages / "vllm/model_executor/models").mkdir(parents=True)
    (packages / "transformers/models/auto").mkdir(parents=True)
    (packages / "vllm/model_executor/models/registry.py").write_text('{"ListedForCausalLM": 1, "ListedMoeForCausalLM": 2}')
    (packages / "transformers/models/auto/modeling_auto.py").write_text('("known", "KnownForCausalLM")')
    (home / "bin").mkdir()
    (home / "bin" / "python").write_text("#!/bin/sh\n")
    (home / "bin" / "python").chmod(0o755)
    monkeypatch.setenv("BHASKERA_VLLM_PYTHON", str(home / "bin" / "python"))
    return home


def _profile(gpus=2, mem=80):
    from bhaskera.launcher.cluster_profile import ClusterProfile
    return ClusterProfile(gpus_per_node=gpus, gpu_mem_gb=mem)


def test_which_models_the_installed_vllm_can_run(tmp_path, vllm_env, monkeypatch):
    own = {"auto_map": {"AutoModel": "modeling_own.OwnModel"}}
    closed = "class Base(PreTrainedModel):\n    x = 1\nclass OwnModel(Base):\n    pass\n"
    opened = "class Base(PreTrainedModel):\n    _supports_attention_backend = True\nclass OwnModel(Base):\n    pass\n"
    elsewhere = "class OwnModel(LlamaModel):\n    pass\n"
    problem = serve_vllm.model_problem
    assert problem(_model(tmp_path / "a", "ListedForCausalLM", 10)) is None
    assert problem(_model(tmp_path / "b", "KnownForCausalLM", 10)) is None                   # through transformers
    assert "NewForCausalLM" in problem(_model(tmp_path / "c", "NewForCausalLM", 10))
    assert "does not support" in problem(_model(tmp_path / "d", "OwnForCausalLM", 10, closed, **own))
    assert problem(_model(tmp_path / "e", "OwnForCausalLM", 10, opened, **own)) is None
    assert problem(_model(tmp_path / "f", "OwnForCausalLM", 10, elsewhere, **own)) is None   # cannot tell: no claim
    assert problem(str(tmp_path / "nothing")) is None
    monkeypatch.delenv("BHASKERA_VLLM_PYTHON")
    assert problem(str(tmp_path / "c"), {}) is None


def test_an_omni_model_is_found_under_the_name_of_its_thinker(tmp_path, vllm_env):
    registry = next(vllm_env.glob("lib/python3*/site-packages/vllm/model_executor/models/registry.py"))
    thinker = {"thinker_config": {"architectures": ["Qwen2OmniNaViTThinkerForConditionalGeneration"]}}       # as in Qwen2.5-Omni's own config.json
    folder = _model(tmp_path / "omni", "Qwen2_5OmniModel", 10, **thinker)
    assert "does not support" in serve_vllm.model_problem(folder)
    for listed in ("Qwen2_5OmniModel", "Qwen2_5OmniThinkerForConditionalGeneration"):                        # vLLM 0.11, vLLM 0.35
        registry.write_text(f'{{"{listed}": 1}}')
        assert serve_vllm.model_problem(folder) is None


def test_the_suggestion_for_small_large_and_impossible_models(tmp_path, vllm_env):
    small = serve_pick.advise(_model(tmp_path / "s", "ListedForCausalLM", 30), prof=_profile())
    assert small["use"] == {"engine": "vllm", "four_bit": False, "nodes": 1, "gpus": 1} and small["ray"] == {"nodes": 1, "gpus": 1}
    assert serve_pick.advise(str(tmp_path / "s"), share=True, prof=_profile())["use"]["engine"] == "vllm"
    two = serve_pick.advise(_model(tmp_path / "t", "ListedForCausalLM", 100), prof=_profile())
    assert two["use"]["gpus"] == 2 and two["use"]["nodes"] == 1
    large = serve_pick.advise(_model(tmp_path / "l", "ListedForCausalLM", 212), prof=_profile())
    assert large["ray"] is None and large["use"] == {"engine": "vllm", "four_bit": False, "nodes": 2, "gpus": 2}
    assert large["ray_4bit"] == {"nodes": 1, "gpus": 1}
    assert serve_pick.advise(str(tmp_path / "l"), prof=_profile(gpus=4))["use"]["nodes"] == 1
    # too large for a node and unknown to vLLM: 4-bit when the experts can be quantised, else nothing
    dense = serve_pick.advise(_model(tmp_path / "n", "NewForCausalLM", 212), prof=_profile())
    assert dense["use"]["four_bit"] and dense["use"]["engine"] == "ray" and "NewForCausalLM" in dense["vllm_problem"]
    moe = serve_pick.advise(_model(tmp_path / "m", "NewMoeForCausalLM", 212, num_experts=128), prof=_profile())
    assert moe["use"] is None and moe["vllm"] is None
    assert serve_pick.advise(str(tmp_path / "n"), share=True, prof=_profile())["use"] is None


def test_a_tokenizer_with_its_own_code_asks_for_trust(tmp_path, vllm_env):
    folder = _model(tmp_path / "q", "ListedMoeForCausalLM", 114)
    assert serve_pick.advise(folder, prof=_profile())["own_code"] is False
    (tmp_path / "q" / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_own.OwnTokenizer", None]}}))
    assert serve_pick.advise(folder, prof=_profile())["own_code"] is True


def test_auto_does_not_choose_vllm_for_a_model_it_cannot_run(tmp_path, vllm_env):
    model = _model(tmp_path / "m", "NewForCausalLM", 30)
    r = serve_pick.pick_for(model, None, 64_000, 1)
    assert r["engine"] == "ray" and any("does not support this model" in w for w in r["warnings"])
    with pytest.raises(recommend.RecommendError, match="does not support this model"):
        serve_pick.resolve_args(["--model", _model(tmp_path / "big", "NewForCausalLM", 400), "--engine", "auto"])


def test_vllm_fits_the_context_to_memory_when_it_can_and_no_length_is_chosen(vllm_env):
    args = vllm_env / "lib" / "python3.11" / "site-packages" / "vllm" / "engine" / "arg_utils.py"
    assert not serve_vllm.fits_context_itself()                       # an older vLLM: the model's own length, as before
    args.parent.mkdir(parents=True)
    args.write_text("kwargs[name]['type'] = human_readable_int_or_auto")
    assert serve_vllm.fits_context_itself()
    cmd = serve_vllm.build_command("py", "/m", None, 1, max_model_len=serve_vllm.AUTO_LEN)
    assert cmd[cmd.index("--max-model-len") + 1] == "auto"
    cmd = serve_vllm.build_command("py", "/m", None, 1, max_model_len=8192)
    assert cmd[cmd.index("--max-model-len") + 1] == "8192"


def _fake_transformers(tmp_path, monkeypatch, known=("llama",)):
    """A stand-in transformers install that knows only ``known`` model types, so the test does not depend on the machine."""
    import importlib.util
    import types
    root = tmp_path / "fake_tf" / "transformers"
    (root / "models" / "auto").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "models" / "auto" / "configuration_auto.py").write_text("\n".join(f'("{k}", "X")' for k in known))
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        return types.SimpleNamespace(origin=str(root / "__init__.py")) if name == "transformers" else real(name, *args, **kwargs)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_a_model_type_transformers_does_not_know_gets_no_ray_suggestion(tmp_path, vllm_env, monkeypatch):
    _fake_transformers(tmp_path, monkeypatch)
    new = serve_pick.advise(_model(tmp_path / "n", "NewArchForCausalLM", 14, model_type="newarch"), prof=_profile())
    assert new["ray"] is None and new["ray_4bit"] is None and "newarch" in new["ray_problem"] and new["use"] is None
    known = serve_pick.advise(_model(tmp_path / "k", "LlamaForCausalLM", 14, model_type="llama"), prof=_profile())
    assert known["ray_problem"] is None and known["ray"] is not None


def test_the_suggestion_gives_the_8_bit_setup_and_whether_the_model_can_guess_ahead(tmp_path, vllm_env):
    large = serve_pick.advise(_model(tmp_path / "l", "ListedForCausalLM", 140), prof=_profile())
    assert large["vllm"]["nodes"] == 2 and large["vllm_fp8"] == {"nodes": 1, "gpus": 2}       # a 72B model: one node in 8 bits
    mid = serve_pick.advise(_model(tmp_path / "m", "ListedForCausalLM", 100), prof=_profile())
    assert mid["vllm"]["gpus"] == 2 and mid["vllm_fp8"] == {"nodes": 1, "gpus": 1}
    assert not large["mtp"]
    mtp = serve_pick.advise(_model(tmp_path / "t", "ListedForCausalLM", 54, text_config={"mtp_num_hidden_layers": 1}), prof=_profile())
    assert mtp["mtp"]
