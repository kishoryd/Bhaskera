"""vLLM serving: the command, the translation to the chat API, and the dashboard form. A fake vLLM answers; no GPU needed."""
from __future__ import annotations

import http.client
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from bhaskera.launcher import launch, serve, serve_vllm


class FakeVllm:
    def __init__(self, status=200):
        self.bodies = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(status)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                word = "tuned" if body["model"] == "tuned" else "base"
                for piece in (f"I am {word}", " and fine"):
                    self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n").encode())
                self.wfile.write(b'data: {"choices":[{"delta":{}}]}\n\ndata: [DONE]\n\n')

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def fake():
    f = FakeVllm()
    yield f
    f.close()


def test_finding_the_vllm_python(tmp_path):
    py = tmp_path / "vllm" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    assert serve_vllm.vllm_python({"BHASKERA_HOME": str(tmp_path)}) == str(py)
    assert serve_vllm.vllm_python({"BHASKERA_VLLM_HOME": str(tmp_path / "vllm")}) == str(py)
    assert serve_vllm.vllm_python({"BHASKERA_VLLM_PYTHON": str(py), "BHASKERA_HOME": "/nowhere"}) == str(py)
    assert serve_vllm.vllm_python({}) is None and not serve_vllm.available({"BHASKERA_HOME": "/nowhere"})
    assert "install-vllm.sh" in serve_vllm.install_hint()


def test_command_with_and_without_an_adapter(tmp_path):
    a = tmp_path / "ad"
    a.mkdir()
    (a / "adapter_config.json").write_text(json.dumps({"r": 32}))
    cmd = serve_vllm.build_command("py", "/m/Qwen3-14B", str(a), 9001, tensor_parallel=2, max_model_len=8192)
    assert cmd[:4] == ["py", "-m", "vllm.entrypoints.openai.api_server", "--model"] and "--enable-lora" in cmd
    assert cmd[cmd.index("--lora-modules") + 1] == f"tuned={a}" and cmd[cmd.index("--max-lora-rank") + 1] == "32"
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2" and cmd[cmd.index("--max-model-len") + 1] == "8192"
    assert cmd[cmd.index("--served-model-name") + 1] == "base" and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    plain = serve_vllm.build_command("py", "/m/merged", None, 9001)
    assert "--enable-lora" not in plain and "--max-model-len" not in plain
    with pytest.raises(serve_vllm.VllmError):
        serve_vllm.build_command("py", "/m", None, 1, tensor_parallel=0)


def test_host_picks_the_tuned_or_base_name_and_streams(fake):
    host = serve_vllm.VllmHost(fake.url, has_adapter=True)
    req = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "max_tokens": 5, "temperature": 0.0, "top_p": 1.0, "use_adapter": True, "thinking": False}
    assert "".join(host.generate(req)) == "I am tuned and fine"
    assert "".join(host.generate({**req, "use_adapter": False})) == "I am base and fine"
    assert [b["model"] for b in fake.bodies] == ["tuned", "base"]
    assert fake.bodies[0]["messages"] == [{"role": "user", "content": "hi"}] and fake.bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    no_adapter = serve_vllm.VllmHost(fake.url, has_adapter=False)
    "".join(no_adapter.generate(req))
    assert fake.bodies[-1]["model"] == "base"                           # no adapter: always the base name


def test_the_chat_server_in_front_of_vllm_keeps_its_api(fake):
    host = serve_vllm.VllmHost(fake.url, has_adapter=True)
    info = {"model": "Qwen3-14B", "adapter": "abc", "modalities": ["text"], "engine": "vllm"}
    srv = serve.serve(host, info, 0, peer_check=lambda c, s: True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("GET", "/health", headers={"Host": "localhost"})
        health = json.loads(c.getresponse().read())
        assert health["status"] == "ready" and health["engine"] == "vllm" and health["modalities"] == ["text"]
        def ask(**kw):
            c = http.client.HTTPConnection("127.0.0.1", port)
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hi"}], **kw}), {"Host": "localhost", "Content-Type": "application/json"})
            return json.loads(c.getresponse().read())["choices"][0]["message"]["content"]
        assert ask(use_adapter=True) == "I am tuned and fine" and ask(use_adapter=False) == "I am base and fine"
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": [{"type": "image", "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}]}]}), {"Host": "localhost", "Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400 and b"cannot read image" in r.read()      # text only
    finally:
        srv.shutdown()


def test_wait_ready_succeeds_fails_and_gives_up():
    class Proc:
        returncode = None
        def poll(self):
            return self.returncode

    calls = {"n": 0}
    class Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def opener(url, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("not yet")
        return Resp()
    serve_vllm.wait_ready("http://x", Proc(), sleep=lambda s: None, opener=opener)
    assert calls["n"] == 3
    dead = Proc(); dead.returncode = 1
    with pytest.raises(serve_vllm.VllmError, match="stopped while loading"):
        serve_vllm.wait_ready("http://x", dead, sleep=lambda s: None, opener=opener)
    t = iter(range(0, 10000, 100))
    with pytest.raises(serve_vllm.VllmError, match="did not become ready"):
        serve_vllm.wait_ready("http://x", Proc(), timeout=300, sleep=lambda s: None, clock=lambda: next(t), opener=lambda u, timeout: (_ for _ in ()).throw(OSError("no")))


def test_run_without_vllm_says_how_to_install(capsys):
    assert serve_vllm.run("/m", None, 8000, env={}) == 1
    assert "install-vllm.sh" in capsys.readouterr().out
    assert serve.main(["--model", "/m", "--engine", "transformers", "--replicas", "2"]) == 1
    assert "one replica" in capsys.readouterr().out


def test_dashboard_form_adds_the_engine(tmp_path):
    (tmp_path / "submit.sh").write_text("")
    (tmp_path / "recipes").mkdir()
    py = tmp_path / "vllm-py"
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        import subprocess
        return subprocess.CompletedProcess(argv, 0, "submitted job 5: x", "")
    run_id = "a" * 32
    env = {"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a", "BHASKERA_VLLM_PYTHON": str(py)}
    m = launch.Launcher(tmp_path, runs=lambda: [{"run_id": run_id, "name": "r", "status": "FINISHED", "has_adapter": True}], env=env, run=run)
    assert m.options()["vllm"] is True
    m.launch({"action": "start", "kind": "serve", "run": run_id, "hours": 2, "engine": "vllm", "tensor_parallel": 2})
    assert calls[0][2:] == ["serve", "--run", run_id, "--engine", "vllm", "--tensor-parallel", "2"]
    launch.Launcher(tmp_path, runs=lambda: [{"run_id": run_id, "name": "r", "status": "FINISHED", "has_adapter": True}], env=env, run=run,
                    clock=lambda: 5000.0).launch({"action": "start", "kind": "serve", "run": run_id, "engine": "vllm", "four_bit": True, "replicas": 2})
    assert calls[1][2:] == ["serve", "--run", run_id, "--4bit", "--engine", "vllm", "--replicas", "2"]       # vLLM takes 4-bit and replicas too
    plain = launch.Launcher(tmp_path, runs=lambda: [{"run_id": run_id, "name": "r", "status": "FINISHED", "has_adapter": True}],
                            env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=run, clock=lambda: 9000.0)
    assert plain.options()["vllm"] is False
    with pytest.raises(launch.LaunchError, match="install-vllm"):
        plain.launch({"action": "start", "kind": "serve", "run": run_id, "engine": "vllm"})


def test_dashboard_form_can_choose_ray_serve(tmp_path):
    import subprocess
    (tmp_path / "submit.sh").write_text("")
    (tmp_path / "recipes").mkdir()
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "submitted job 6: x", "")
    run_id = "b" * 32
    m = launch.Launcher(tmp_path, runs=lambda: [{"run_id": run_id, "name": "r", "status": "FINISHED", "has_adapter": True}],
                        env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=run)
    m.launch({"action": "start", "kind": "serve", "run": run_id, "engine": "ray", "replicas": 2, "four_bit": True})
    assert calls[0][2:] == ["serve", "--run", run_id, "--4bit", "--engine", "ray", "--replicas", "2"]
    with pytest.raises(launch.LaunchError, match="copies"):
        launch.Launcher(tmp_path, runs=lambda: [{"run_id": run_id, "name": "r", "status": "FINISHED", "has_adapter": True}],
                        env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"}, run=run, clock=lambda: 7000.0).launch(
            {"action": "start", "kind": "serve", "run": run_id, "engine": "ray", "replicas": 999})


def test_node_without_c_headers_gets_the_saved_copy_on_cpath(tmp_path):
    py = tmp_path / "vllm" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    (tmp_path / "vllm" / "c-include").mkdir()
    assert serve_vllm.compiler_env(str(py), {"A": "1"}, system_headers=False)["CPATH"] == str(tmp_path / "vllm" / "c-include")
    assert serve_vllm.compiler_env(str(py), {"CPATH": "/x"}, system_headers=False)["CPATH"].endswith(":/x")
    assert "CPATH" not in serve_vllm.compiler_env(str(py), {}, system_headers=True)          # a node with its own headers is left alone
    other = tmp_path / "p2" / "bin" / "python"
    other.parent.mkdir(parents=True)
    other.write_text("")
    assert "CPATH" not in serve_vllm.compiler_env(str(other), {}, system_headers=False)      # no saved copy: nothing to add


def _adapter(tmp_path, width):
    import json, struct
    d = tmp_path / f"ad{width}"; d.mkdir()
    head = json.dumps({"base.layers.0.q_proj.lora_A.weight": {"dtype": "F32", "shape": [8, width], "data_offsets": [0, 0]}}).encode()
    (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head)
    return str(d)


def test_adapter_mismatch_names_both_widths(tmp_path):
    import json
    from bhaskera.launcher import serve_vllm
    m = tmp_path / "m"; m.mkdir()
    (m / "config.json").write_text(json.dumps({"hidden_size": 1024}))
    assert serve_vllm.adapter_mismatch(str(m), _adapter(tmp_path, 1024)) is None
    msg = serve_vllm.adapter_mismatch(str(m), _adapter(tmp_path, 64))
    assert "64" in msg and "1024" in msg
    assert serve_vllm.adapter_mismatch(str(m), None) is None
    assert serve_vllm.adapter_mismatch(str(m), str(tmp_path / "nothing")) is None      # unknown layout: the engine decides


def test_cxx_env_moves_headers_off_cpath(tmp_path, monkeypatch):
    from bhaskera.launcher import serve_sglang
    root = tmp_path / "sg"; (root / "bin").mkdir(parents=True)
    (root / "c-include" / "c++" / "11").mkdir(parents=True)
    monkeypatch.setattr(serve_sglang.Path, "exists", lambda self: False if str(self) == "/usr/include/c++" else True)
    env = serve_sglang.cxx_env(str(root / "bin" / "python"), {"CPATH": str(root / "c-include")})
    assert str(root / "c-include") in env["C_INCLUDE_PATH"]
    assert str(root / "c-include") not in env.get("CPATH", "")
    assert str(root / "c-include" / "c++" / "11") in env["CPLUS_INCLUDE_PATH"]


def test_sglang_gets_the_clusters_cuda_toolkit_when_it_has_no_nvcc(tmp_path):
    from bhaskera.launcher import serve_sglang
    cuda = tmp_path / "cuda"; (cuda / "bin").mkdir(parents=True); (cuda / "bin" / "nvcc").write_text("")
    py = tmp_path / "sg" / "bin" / "python"
    env = serve_sglang.cxx_env(str(py), {"PATH": "/usr/bin", "BHASKERA_CUDA_HOME": str(cuda)})
    assert env["CUDA_HOME"] == str(cuda) and env["PATH"].startswith(str(cuda / "bin"))
    own = tmp_path / "own"; (own / "bin").mkdir(parents=True); (own / "bin" / "nvcc").write_text("")
    kept = serve_sglang.cxx_env(str(py), {"PATH": "/usr/bin", "CUDA_HOME": str(own), "BHASKERA_CUDA_HOME": str(cuda)})
    assert kept["CUDA_HOME"] == str(own)                                          # a working toolkit the user chose is kept


def test_generation_stops_at_the_end_of_the_turn_not_only_end_of_text():
    class Tok:
        eos_token_id = 151643
        unk_token_id = None

        def get_vocab(self):
            return {"<|endoftext|>": 151643, "<|im_end|>": 151645, "hello": 5}

    class Gen:
        eos_token_id = [151643]

    assert serve.stop_token_ids(Tok(), Gen()) == [151643, 151645]
    assert serve.stop_token_ids(Tok(), None) == [151643, 151645]


def test_sglang_head_is_the_first_node_of_the_step_not_of_the_job(tmp_path, monkeypatch):
    """srun may put a 2-node step on nodes 3 and 4 of a 5-node job: the workers must connect to the node that runs rank 0."""
    from bhaskera.launcher import serve_sglang
    py = tmp_path / "sg" / "bin" / "python"
    (py.parent).mkdir(parents=True)
    py.write_text("")
    py.chmod(0o755)
    asked = []

    def fake_run(argv, **kw):
        asked.append(argv[-1])
        return type("R", (), {"stdout": argv[-1].split(",")[0] + "\n", "returncode": 0})()

    started = []

    class Proc:
        pid = 1
        def wait(self, timeout=None): return 0
        def terminate(self): pass

    monkeypatch.setattr(serve_sglang.subprocess, "run", fake_run)
    env = {"BHASKERA_SGLANG_PYTHON": str(py), "SLURM_PROCID": "1", "SLURM_JOB_ID": "7", "SLURM_JOB_NODELIST": "n1,n2,n3,n4,n5", "SLURM_STEP_NODELIST": "n4,n5"}
    serve_sglang.run("/m/Q", None, 8000, tensor_parallel=4, nodes=2, env=env, spawn=lambda cmd, **kw: started.append(cmd) or Proc())
    assert asked == ["n4,n5"]                                              # the step's nodes, not the job's
    assert any("n4:" in part for part in started[0])


def test_pictures_video_and_audio_go_to_vllm_as_data_urls():
    host = serve_vllm.VllmHost("http://x", has_adapter=True, media=["image", "video", "audio"])
    req = {"messages": [{"role": "user", "content": [{"type": "image", "bytes": b"\x89PNG", "ext": ".png"},
                                                     {"type": "audio", "bytes": b"RIFF", "ext": ".wav"},
                                                     {"type": "text", "text": "what is this?"}]}],
           "max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "use_adapter": True}
    parts = host.body(req)["messages"][0]["content"]
    assert parts[0] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw=="}}
    assert parts[1]["type"] == "audio_url" and parts[1]["audio_url"]["url"].startswith("data:audio/wav;base64,")
    assert parts[2] == {"type": "text", "text": "what is this?"}
    text_only = serve_vllm.VllmHost("http://x", has_adapter=False)
    assert text_only.body(req)["messages"][0]["content"] == "what is this?"


def test_a_model_that_reads_files_gets_a_file_limit():
    cmd = serve_vllm.build_command("py", "/m", None, 9000, media=["image", "video"])
    i = cmd.index("--limit-mm-per-prompt")
    assert json.loads(cmd[i + 1]) == {"image": 4, "video": 1}
    assert "--limit-mm-per-prompt" not in serve_vllm.build_command("py", "/m", None, 9000)


def test_an_answer_cut_off_by_the_engine_is_an_error_not_an_empty_answer():
    import io
    class _Cut(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
    host = serve_vllm.VllmHost("http://x", has_adapter=False, opener=lambda req, timeout: _Cut(b'data: {"choices": [{"delta": {"content": "par"}}]}\n'))
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "use_adapter": False}
    gen = host.generate(req)
    assert next(gen) == "par"
    import pytest
    with pytest.raises(RuntimeError, match="stopped before finishing"):
        next(gen)
