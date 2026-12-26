"""vLLM serving: the command, the translation to the chat API, and the dashboard form. A fake vLLM answers; no GPU needed."""
from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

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
    assert cmd[:4] == ["py", "-m", "vllm.entrypoints.cli.main", "serve"] and "--enable-lora" in cmd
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


@pytest.mark.parametrize("answer", [{"error": {"message": "too long", "code": 400}}, {"object": "error", "message": "too long"}])
def test_the_reason_vllm_gives_for_refusing_a_question_is_shown(answer):
    import io
    import urllib.error

    def refuse(*_a, **_k):
        raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(json.dumps(answer).encode()))
    host = serve_vllm.VllmHost("http://127.0.0.1:1", has_adapter=False, opener=refuse)
    with pytest.raises(RuntimeError, match="vLLM answered 400: too long"):
        list(host.generate({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "temperature": 0.0, "top_p": 1.0, "use_adapter": False}))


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


class ThinkingVllm:
    """Stands in for the connection to vLLM: thinking first, then the answer, one word each."""
    def __init__(self, name="reasoning", thoughts=("let ", "me see"), words=("four", " it is", " indeed")):
        self.chunks, self.sent = [{name: t} for t in thoughts] + [{"content": w} for w in words], None
        self.usage = f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': 11}})}\n".encode()

    def __call__(self, request, timeout=None):
        import contextlib
        self.sent = json.loads(request.data)
        lines = [f"data: {json.dumps({'choices': [{'delta': d}]})}\n".encode() for d in self.chunks]
        return contextlib.nullcontext(iter(lines + [self.usage, b"data: [DONE]\n"]))


def _question(**kw):
    return {"messages": [{"role": "user", "content": "2+2"}], "max_tokens": 50, "temperature": 0.0, "top_p": 1.0, "use_adapter": False, **kw}


@pytest.mark.parametrize("name", ["reasoning", "reasoning_content"])
def test_thinking_comes_apart_from_the_answer(name):
    host = serve_vllm.VllmHost("http://x:1", False, opener=ThinkingVllm(name))
    pieces = list(host.generate(_question(thinking=True)))
    assert [p for p in pieces if isinstance(p, serve_vllm.Thought)] == ["let ", "me see"]
    assert [p for p in pieces if not isinstance(p, serve_vllm.Thought)] == ["four", " it is", " indeed"]


def test_thinking_has_its_own_room_and_the_answer_keeps_its_limit():
    fake = ThinkingVllm()
    host = serve_vllm.VllmHost("http://x:1", False, opener=fake)
    host.room = 1000
    assert "".join(host.generate(_question(thinking=True, max_tokens=2))) == "let me seefour it is"
    assert fake.sent["max_tokens"] == 1002
    list(host.generate(_question(thinking=False, max_tokens=2)))
    assert fake.sent["max_tokens"] == 2 and fake.sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_chat_server_sends_thinking_in_its_own_field():
    host = serve_vllm.VllmHost("http://x:1", False, opener=ThinkingVllm())
    srv = serve.serve(host, {"model": "m", "modalities": ["text"]}, 0, peer_check=lambda *a: True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        def ask(stream):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=20)
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "2+2"}], "thinking": True, "stream": stream}), {"Host": "localhost"})
            return c.getresponse().read().decode()
        whole = json.loads(ask(False))
        assert whole["bhaskera"]["tokens"] == 11                      # vLLM's count, not the number of pieces
        message = whole["choices"][0]["message"]
        assert message == {"role": "assistant", "content": "four it is indeed", "reasoning": "let me see"}
        deltas = [json.loads(x[6:])["choices"][0]["delta"] for x in ask(True).splitlines() if x.startswith("data: {")]
        assert deltas[:3] == [{"reasoning": "let "}, {"reasoning": "me see"}, {"content": "four"}]
    finally:
        srv.shutdown()


def test_many_callers_at_the_same_moment_are_all_let_in():
    from bhaskera.launcher.serve_ray import _EchoHost
    srv = serve.serve(_EchoHost(), {"model": "m", "modalities": ["text"]}, 0, peer_check=lambda *a: True)
    port, codes = srv.server_address[1], []

    def ask():
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("GET", "/health", headers={"Host": "localhost"})
        codes.append(c.getresponse().status)
    callers = [threading.Thread(target=ask) for _ in range(60)]
    for t in callers:
        t.start()
    threading.Event().wait(1)                         # all of them knock before the server looks up
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for t in callers:
        t.join(40)
    srv.shutdown()
    assert codes == [200] * 60


def test_vllm_switches_in_the_command():
    cmd = serve_vllm.build_command("py", "/m", None, 1, reasoning_parser="qwen3", speculative=True, cpu_cache=40)
    assert cmd[cmd.index("--reasoning-parser") + 1] == "qwen3" and cmd[cmd.index("--kv-offloading-size") + 1] == "40"
    assert json.loads(cmd[cmd.index("--speculative-config") + 1])["method"] == "ngram"
    plain = serve_vllm.build_command("py", "/m", None, 1)
    assert not {"--reasoning-parser", "--speculative-config", "--kv-offloading-size"} & set(plain)
    for switch in ({"speculative": True}, {"cpu_cache": 4}):
        with pytest.raises(serve_vllm.VllmError, match="one node"):
            serve_vllm.build_command("py", "/m", None, 1, pipeline_parallel=2, **switch)


def test_cpu_cache_size(tmp_path, monkeypatch):
    monkeypatch.setattr(serve_vllm.shutil, "disk_usage", lambda p: type("D", (), {"free": 100 << 30}))
    info = tmp_path / "meminfo"
    info.write_text("MemTotal:       196608000 kB\n")
    assert serve_vllm.cpu_cache_gib(None) == 0 and serve_vllm.cpu_cache_gib(12, 2) == 12
    assert serve_vllm.cpu_cache_gib(0, 0, str(info)) == 46 and serve_vllm.cpu_cache_gib(0, 2, str(info)) == 23
    with pytest.raises(serve_vllm.VllmError):
        serve_vllm.cpu_cache_gib(-1)


def test_a_thinking_parser_the_installed_vllm_lacks(tmp_path):
    python = tmp_path / "bin" / "python"
    parsers = tmp_path / "lib/python3.11/site-packages/vllm/reasoning"
    python.parent.mkdir()
    parsers.mkdir(parents=True)
    python.write_text("")
    python.chmod(0o755)
    (parsers / "__init__.py").write_text('{"qwen3": 1}')
    env, model = {"BHASKERA_VLLM_PYTHON": str(python)}, tmp_path / "m"
    model.mkdir()
    (model / "chat_template.jinja").write_text("<|channel>")
    assert serve_vllm.pick_reasoning_parser(str(model), "auto", env) is None             # gemma4: left out
    assert serve_vllm.pick_reasoning_parser(str(model), "qwen3", env) == "qwen3"
    assert serve_vllm.pick_reasoning_parser(str(model), "none", env) is None
    with pytest.raises(serve_vllm.VllmError, match="gemma4"):
        serve_vllm.pick_reasoning_parser(str(model), "gemma4", env)


def test_media_of_a_model_type_transformers_does_not_know_come_from_its_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "not_a_known_type_yet", "vision_config": {"depth": 2}, "text_config": {}}))
    assert serve_vllm.model_media(str(tmp_path)) == ["image", "video"]
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "not_a_known_type_yet", "text_config": {}}))
    assert serve_vllm.model_media(str(tmp_path)) == []
