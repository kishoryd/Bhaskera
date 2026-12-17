"""The serving engine choice (Ray Serve / vLLM / SGLang), the SGLang command and the multi-node arguments."""
from __future__ import annotations

import json
import shlex

import pytest

from bhaskera.launcher import recommend, serve_pick, serve_sglang, serve_vllm

ALL = {"ray": True, "transformers": True, "vllm": True, "sglang": True}


def m(params, layers=40, kv=8, hd=128, **kw):
    return {"name": "m", "params_b": params, "layers": layers, "kv_heads": kv, "head_dim": hd, **kw}


def test_default_is_ray_for_a_model_that_fits_with_a_short_conversation_and_few_users():
    r = serve_pick.pick(m(14), 4096, 1, have=ALL)
    assert r["engine"] == "ray" and r["nodes"] == 1 and "keeps every feature" in " ".join(r["why"])


def test_multimodal_always_ray():
    r = serve_pick.pick(m(30, multimodal=True), 200_000, 100, have=ALL)
    assert r["engine"] == "ray" and "Ray Serve is the default" in r["why"][0]


def test_long_conversation_or_many_users_go_to_vllm_and_sglang_for_shared_prefixes():
    long = serve_pick.pick(m(14), 64_000, 1, have=ALL)
    assert long["engine"] == "vllm" and "key/value cache" in " ".join(long["why"])
    many = serve_pick.pick(m(14), 2048, 40, have=ALL)
    assert many["engine"] == "vllm" and "continuous batching" in " ".join(many["why"])
    assert serve_pick.pick(m(14), 64_000, 1, shared_prefix=True, have=ALL)["engine"] == "sglang"
    assert serve_pick.pick(m(14), 64_000, 1, have={**ALL, "vllm": False})["engine"] == "sglang"


def test_a_model_too_big_for_one_node_is_split_over_nodes_by_vllm_or_sglang():
    r = serve_pick.pick(m(235, layers=94, kv=4), 8192, 1, gpus_per_node=2, gpu_mem_gb=80, have=ALL)
    assert r["engine"] == "vllm" and r["nodes"] >= 4 and r["tensor_parallel"] == 2 and r["pipeline_parallel"] == r["nodes"]
    assert serve_pick.pick(m(235), 8192, 1, shared_prefix=True, have=ALL)["engine"] == "sglang"
    one_node = serve_pick.pick(m(70), 4096, 1, gpus_per_node=2, gpu_mem_gb=80, have=ALL)           # 140 GB over 2 x 70 GB usable
    assert one_node["nodes"] == 2 and one_node["engine"] == "vllm"
    capped = serve_pick.pick(m(700), 4096, 1, max_nodes=4, have=ALL)
    assert capped["nodes"] == 4 and any("only 4 are allowed" in w for w in capped["warnings"])


def test_gpus_of_one_node_for_a_model_that_needs_a_few():
    r = serve_pick.pick(m(30), 4096, 1, gpus_per_node=8, gpu_mem_gb=40, have=ALL)
    assert r["nodes"] == 1 and r["tensor_parallel"] == 2 and "need 2 GPUs of one node" in " ".join(r["why"])


def test_falls_back_to_what_is_installed_and_says_so():
    r = serve_pick.pick(m(14), 64_000, 1, have={"ray": True, "transformers": True, "vllm": False, "sglang": False})
    assert r["engine"] == "ray" and r["fallback_from"] == "vllm" and any("install-vllm.sh" in w for w in r["warnings"])
    big = serve_pick.pick(m(235), 4096, 1, have={"ray": True, "transformers": True, "vllm": False, "sglang": False})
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
    assert json.loads(capsys.readouterr().out)["engine"] in ("ray", "vllm", "sglang")
    assert serve_pick.main(["my-model"]) == 1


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


# ---- SGLang -------------------------------------------------------------------------------------------------------------

def test_sglang_command_single_and_multi_node(tmp_path):
    a = tmp_path / "ad"
    a.mkdir()
    (a / "adapter_config.json").write_text(json.dumps({"r": 16}))
    cmd = serve_sglang.build_command("py", "/m/Q", str(a), 9100, tensor_parallel=2, max_model_len=8192)
    assert cmd[:4] == ["py", "-m", "sglang.launch_server", "--model-path"] and cmd[cmd.index("--tp-size") + 1] == "2"
    assert cmd[cmd.index("--lora-paths") + 1] == f"tuned={a}" and cmd[cmd.index("--context-length") + 1] == "8192" and "--nnodes" not in cmd
    multi = serve_sglang.build_command("py", "/m/Q", None, 9100, tensor_parallel=8, nodes=4, node_rank=2, dist_addr="n1:5000")
    assert multi[multi.index("--nnodes") + 1] == "4" and multi[multi.index("--node-rank") + 1] == "2" and multi[multi.index("--dist-init-addr") + 1] == "n1:5000"
    with pytest.raises(serve_vllm.VllmError, match="address of the first node"):
        serve_sglang.build_command("py", "/m", None, 1, nodes=2)


def test_finding_sglang_and_the_install_hint(tmp_path):
    py = tmp_path / "sglang" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    assert serve_sglang.sglang_python({"BHASKERA_HOME": str(tmp_path)}) == str(py) and serve_sglang.available({"BHASKERA_SGLANG_PYTHON": str(py)})
    assert not serve_sglang.available({}) and "install-sglang.sh" in serve_sglang.install_hint()
    assert serve_sglang.run("/m", None, 8000, env={}) == 1


def test_vllm_pipeline_parallel_uses_the_ray_backend():
    cmd = serve_vllm.build_command("py", "/m", None, 9001, tensor_parallel=2, pipeline_parallel=4)
    assert cmd[cmd.index("--pipeline-parallel-size") + 1] == "4" and cmd[cmd.index("--distributed-executor-backend") + 1] == "ray"
    assert "--pipeline-parallel-size" not in serve_vllm.build_command("py", "/m", None, 9001)


def test_host_uses_the_tuned_model_name_it_is_given():
    host = serve_vllm.VllmHost("http://x", True, tuned_model="base:tuned")
    body = host.body({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "temperature": 0.0, "top_p": 1.0, "use_adapter": True})
    assert body["model"] == "base:tuned"
    assert host.body({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "temperature": 0.0, "top_p": 1.0, "use_adapter": False})["model"] == "base"


def test_heads_must_divide_the_gpus_they_are_split_over():
    assert serve_pick.split_problem(16, 8, "sglang") is None
    msg = serve_pick.split_problem(16, 10, "sglang")
    assert "16" in msg and "--tensor-parallel 8" in msg and "vllm" in msg
    assert serve_pick.split_problem(0, 10, "vllm") is None                           # unknown heads: the engine decides
    # SGLang over nodes: 40 heads over 2 GPUs a node; 3 nodes (6 GPUs) does not divide 40, 4 nodes (8) does
    r = serve_pick.pick({**m(235), "heads": 40}, 8192, 1, gpus_per_node=2, gpu_mem_gb=80, shared_prefix=True, have=ALL)
    assert r["engine"] == "vllm" or 40 % (2 * r["nodes"]) == 0


def test_thresholds_match_the_documented_32000_tokens():
    assert serve_pick.LONG_TOKENS == 32000
    assert serve_pick.pick(m(1), 32_000, 1, have=ALL)["engine"] == "vllm"


def test_resolve_refuses_when_the_needed_engine_is_missing(tmp_path, monkeypatch, capsys):
    model = tmp_path / "big"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 94, "num_key_value_heads": 4, "num_attention_heads": 64, "hidden_size": 4096}))
    (model / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 470_000_000_000}}))
    monkeypatch.setattr(serve_pick, "installed", lambda env=None: {"ray": True, "transformers": True, "vllm": False, "sglang": False})
    with pytest.raises(recommend.RecommendError, match="not installed"):
        serve_pick.resolve_args(["--model", str(model), "--engine", "auto"])
    assert "not installed" in capsys.readouterr().err


def test_every_engine_takes_4bit_replicas_and_a_context_limit():
    from bhaskera.launcher import serve_vllm, serve_sglang
    v = serve_vllm.build_command("py", "/m", None, 9001, four_bit=True, replicas=2, max_model_len=8192)
    assert v[v.index("--quantization") + 1] == "bitsandbytes" and v[v.index("--data-parallel-size") + 1] == "2" and "--max-model-len" in v
    g = serve_sglang.build_command("py", "/m", None, 9100, four_bit=True, replicas=3, max_model_len=8192)
    assert g[g.index("--quantization") + 1] == "bitsandbytes" and g[g.index("--dp-size") + 1] == "3" and "--context-length" in g
    plain = serve_vllm.build_command("py", "/m", None, 9001)
    assert "--quantization" not in plain and "--data-parallel-size" not in plain


def test_the_context_limit_keeps_the_newest_part_of_the_prompt():
    from bhaskera.launcher.serve import fit_context
    assert fit_context(5000, 1024, 0) == (5000, 1024)              # no limit
    assert fit_context(100, 1024, 4096) == (100, 1024)             # fits
    assert fit_context(5000, 1024, 4096) == (3072, 1024)           # too long: the oldest 1928 tokens are left out
    assert fit_context(10, 9000, 4096) == (10, 4086)               # the answer is shortened to fit
