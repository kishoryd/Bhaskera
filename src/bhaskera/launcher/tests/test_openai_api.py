"""The OpenAI API of a shared vLLM model: gateway -> chat server -> a stand-in for vLLM that records what it was asked."""
from __future__ import annotations

import http.server
import json
import threading

import pytest

from bhaskera.launcher import openai_api, serve, serve_vllm, share
from bhaskera.launcher.tests.test_gateway import call, code, folder, setup, user, wait  # noqa: F401

TOOL = {"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}


class FakeVllm(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"data": [{"id": "base", "max_model_len": 32768}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.asked.append(body)
        if self.server.error:
            return self._send(400, {"error": {"message": "the question is longer than the model's context", "type": "BadRequestError", "param": None, "code": 400}})
        usage = {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}
        message = {"role": "assistant", "content": None, "tool_calls": [CALL]} if body.get("tools") else {"role": "assistant", "content": "hello there"}
        if not body.get("stream"):
            return self._send(200, {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": body["model"],
                                    "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if body.get("tools") else "stop"}], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()
        deltas = [{"role": "assistant", "content": ""}] + ([{"tool_calls": [{"index": 0, **CALL}]}] if body.get("tools") else [{"content": "hello "}, {"content": "there"}])
        base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": body["model"]}
        chunks = [{**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
        if (body.get("stream_options") or {}).get("include_usage"):
            chunks.append({**base, "choices": [], "usage": usage})
        for c in chunks:
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def vllm(setup, monkeypatch):  # noqa: F811
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    srv.asked, srv.error = [], False
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host = serve_vllm.VllmHost(f"http://127.0.0.1:{srv.server_port}", True)
    host.openai = host.tools = True
    srv.chat, srv.host = setup.chat(host=host, peer_ok=True), host
    srv.gate = setup.gate()
    _, srv.key = user()
    yield srv
    srv.shutdown()
    srv.server_close()


def ask(vllm, **body):
    status, headers, data = call(vllm.gate, vllm.key, body)
    return status, (json.loads(data) if not body.get("stream") else [json.loads(x[6:]) for x in data.decode().split("\n\n") if x.startswith("data: {")])


def test_tools_reach_the_model_and_its_calls_come_back(vllm):
    status, d = ask(vllm, tools=[TOOL], tool_choice="auto", messages=[
        {"role": "developer", "content": "You are a coding assistant."}, {"role": "user", "content": [{"type": "text", "text": "open a.py"}]},
        {"role": "assistant", "content": None, "tool_calls": [CALL]}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}])
    assert status == 200 and d["choices"][0]["message"]["tool_calls"] == [CALL] and d["choices"][0]["finish_reason"] == "tool_calls"
    assert d["model"] == "helpdesk" and d["usage"]["prompt_tokens"] == 40
    sent = vllm.asked[-1]
    assert sent["model"] == "tuned" and sent["tools"] == [TOOL] and [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool"]


def test_streamed_tool_calls(vllm):
    status, chunks = ask(vllm, stream=True, tools=[TOOL])
    assert status == 200 and chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "read_file"
    assert {c["model"] for c in chunks} == {"helpdesk"}


@pytest.mark.parametrize("wanted", [True, False])
def test_token_counts_are_kept_and_shown_only_when_asked_for(vllm, wanted):
    options = {"stream_options": {"include_usage": True}} if wanted else {}
    _, chunks = ask(vllm, stream=True, **options)
    assert any(c.get("usage") for c in chunks) is wanted and all(c["choices"] for c in chunks) is not wanted
    wait(lambda: share.usage().get("asha", {}).get("tokens") == 47)
    assert (share.usage()["asha"]["in"], share.usage()["asha"]["out"]) == (40, 7)


def test_unknown_fields_are_not_passed_on(vllm):
    ask(vllm, chat_template="{{ x }}", prompt_embeds="AAAA", mm_processor_kwargs={"a": 1}, kv_transfer_params={}, priority=-5, guided_regex="(a+)+", store=True, max_completion_tokens=99999)
    sent = vllm.asked[-1]
    assert set(sent) == {"messages", "max_tokens", "chat_template_kwargs", "model"} and sent["max_tokens"] == 64      # the server's limit in these tests
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_answer_length_is_left_to_the_server_when_not_given(vllm):
    for extra in ({}, {"max_tokens": None}):
        assert ask(vllm, **extra)[0] == 200 and "max_tokens" not in vllm.asked[-1]


@pytest.mark.parametrize("url", ["http://169.254.169.254/latest", "file:///etc/passwd", "https://example.org/a.png"])
def test_the_server_never_fetches_an_address(vllm, url):
    vllm.chat.RequestHandlerClass.info["modalities"] = ["text", "image"]
    status, d = ask(vllm, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])
    assert status == 400 and "data: URL" in d["error"]["message"] and not vllm.asked
    assert ask(vllm, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])[0] == 200


@pytest.mark.parametrize("body, word", [({"messages": []}, "non-empty"), ({"messages": [{"role": "root", "content": "x"}]}, "role"), ({"n": 5}, "n must be 1"),
                                        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}]}, "cannot read image"),
                                        ({"messages": [{"role": "user", "content": [{"type": "image_embeds"}]}]}, "not supported"), ({"tools": "x"}, "list")])
def test_bad_requests_say_what_is_wrong(vllm, body, word):
    status, d = ask(vllm, **body)
    assert status == 400 and word in d["error"]["message"] and not vllm.asked


def test_a_model_that_cannot_call_tools_says_so(vllm):
    vllm.host.tools = False
    status, d = ask(vllm, tools=[TOOL])
    assert status == 400 and "cannot call tools" in d["error"]["message"]
    assert ask(vllm, tools=[])[0] == 200


def test_errors_of_the_engine_keep_their_message(vllm):
    vllm.error = True
    status, d = ask(vllm)
    assert status == 400 and "longer than the model's context" in d["error"]["message"]
    wait(lambda: share.usage().get("asha", {}).get("requests") == 1)
    assert share.usage()["asha"]["tokens"] == 0


def test_an_engine_that_stopped_is_a_server_error(vllm):
    vllm.host.backend = "http://127.0.0.1:9"
    assert code(call(vllm.gate, vllm.key)) == (502, "server_stopped")


def test_the_dashboard_chat_still_goes_the_old_way(vllm):
    status, _, data = call(vllm.chat, body={"stream": True, "use_adapter": False})
    assert status == 200 and b'"content": "hello "' in data and b"usage" not in data
    assert vllm.asked[-1]["model"] == "base" and vllm.asked[-1]["top_p"] == 0.9
    assert json.loads(call(vllm.chat, path="/health", method="GET")[2])["metrics"]["requests"] == 1


def test_other_engines_refuse_tools_instead_of_ignoring_them(setup):  # noqa: F811
    setup.chat()
    g = setup.gate()
    _, key = user()
    status, _, data = call(g, key, {"tools": [TOOL]})
    assert status == 400 and b"--engine vllm" in data


def test_model_details(vllm):
    assert vllm.host.context() == 32768
    assert json.loads(call(vllm.gate, vllm.key, path="/v1/models/helpdesk", method="GET")[2])["id"] == "helpdesk"
    assert call(vllm.gate, vllm.key, path="/v1/models/other", method="GET")[0] == 404


@pytest.mark.parametrize("template, parser", [("<tool_call>\n{\"name\": ...", "hermes"), ("<tool_call><function=x>", "qwen3_coder"), ("[TOOL_CALLS]", "mistral"),
                                              ("<|python_tag|>", "llama3_json"), ("{{ messages }}", None)])
def test_tool_parser_is_read_from_the_model(tmp_path, template, parser):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    assert openai_api.tool_parser(str(tmp_path)) == parser
    (tmp_path / "chat_template.jinja").write_text("<|channel|>")
    assert openai_api.tool_parser(str(tmp_path)) == "openai"


def test_models_without_a_chat_template_get_their_parsers_by_type(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {"1": {"content": "<tool_call>"}}}))
    assert openai_api.tool_parser(str(tmp_path)) == "qwen4"
    assert openai_api.reasoning_parser(str(tmp_path)) == "qwen4"
    assert openai_api.thinking_switch(str(tmp_path)) == "on-off"


@pytest.mark.parametrize("name", ["", "helpdesk"])
def test_vllm_gets_the_api_options_only_when_shared(monkeypatch, tmp_path, name):
    seen = {}

    class Stop(Exception):
        pass

    def spawn(cmd, **kw):
        seen["cmd"] = cmd
        raise Stop
    (tmp_path / "chat_template.jinja").write_text("<tool_call>")
    monkeypatch.setattr(serve, "SHARE_AS", name)
    with pytest.raises(Stop):
        serve_vllm.run(str(tmp_path), None, 0, env={"BHASKERA_VLLM_PYTHON": "/bin/true"}, spawn=spawn, cap=serve.MAX_NEW_TOKENS_CAP)
    assert ("--tool-call-parser" in seen["cmd"]) is bool(name) and ("--override-generation-config" in seen["cmd"]) is bool(name)


@pytest.mark.parametrize("template,config,parser,switch", [
    ("{% if enable_thinking %}<think>{% endif %}", {"model_type": "qwen3"}, "qwen3", "on-off"),
    ("{% if enable_thinking %}<think>{% endif %}", {"model_type": "nemotron_h"}, "nemotron_v3", "on-off"),
    ("<arg_key> <think> enable_thinking", {}, "glm45", "on-off"),
    ("assistant<think>", {}, "deepseek_r1", "on-off"),
    ("<|channel>thought enable_thinking", {}, "gemma4", "on-off"),
    ("assistant to=self {{ reasoning_effort }}", {}, "muse_glimmer", "effort"),
    ("<|im_start|>{{ message.content }}", {"model_type": "qwen2"}, None, "on-off"),
    ("<think>{% if enable_thinking is false %}", {"model_type": "param2moe"}, "qwen3", "always"),
    ("<think>{% if enable_thinking is false %}", {"model_type": "sarvam_moe"}, "qwen3", "always"),
])
def test_how_a_model_thinks_is_read_from_its_template(tmp_path, template, config, parser, switch):
    (tmp_path / "chat_template.jinja").write_text(template)
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert openai_api.reasoning_parser(str(tmp_path)) == parser
    assert openai_api.thinking_switch(str(tmp_path)) == switch


def test_a_model_that_always_thinks_is_told_to_think_briefly():
    ask = {"messages": [{"role": "user", "content": "hi"}]}
    assert openai_api.clean(ask, 10, switch="effort")["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert openai_api.clean({**ask, "chat_template_kwargs": {"enable_thinking": True}}, 10, switch="effort")["chat_template_kwargs"] == {}
    assert openai_api.clean(ask, 10, switch="always")["chat_template_kwargs"] == {"enable_thinking": True}
