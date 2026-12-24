"""OpenAI chat requests for a model served by vLLM and shared through the gateway (gateway.py).

vLLM already speaks the OpenAI API: tools, structured answers, pictures as data URLs, token counts. A request from the gateway is
checked here and handed to it. Only the fields below are passed on: vLLM has more, and some of them can load files or fetch addresses.
The dashboard's own chat does not come this way.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

PASSED = ("messages", "temperature", "top_p", "stop", "seed", "presence_penalty", "frequency_penalty", "logit_bias", "logprobs", "top_logprobs", "tools",
          "tool_choice", "parallel_tool_calls", "response_format", "stream", "stream_options", "top_k", "min_p", "repetition_penalty")
ROLES = ("system", "developer", "user", "assistant", "tool")
MEDIA = {"image_url": ("image", "url"), "video_url": ("video", "url"), "audio_url": ("audio", "url"), "input_audio": ("audio", "data")}
MAX_MESSAGES = 2000
MAX_TOOLS = 256
MAX_ANSWER = 16384              # longest answer when --max-new-tokens-cap is not given
MEDIA_TOKENS = 1000             # rough size of one file, until the server has counted it


class BadRequest(ValueError):
    def __init__(self, message: str, param: Optional[str] = None):
        super().__init__(message)
        self.param = param

    def body(self) -> dict:
        return {"error": {"message": str(self), "type": "invalid_request_error", "param": self.param, "code": "bad_request"}}


def _parts(content: list, modalities) -> None:
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("text", "refusal"):
            continue
        if kind not in MEDIA:
            raise BadRequest(f"a content part of type {kind!r} is not supported", "messages")
        name, field = MEDIA[kind]
        if name not in modalities:
            raise BadRequest(f"this model cannot read {name} files", "messages")
        value = part.get(kind)
        value = value.get(field) if isinstance(value, dict) else None
        if not isinstance(value, str) or (field == "url" and not value.startswith("data:")):       # the server never fetches an address for a caller
            raise BadRequest(f"send the {name} inside the request, as a data: URL", "messages")


def clean(body: dict, cap: int, modalities=("text",), tools: bool = True, by_effort: bool = False) -> dict:
    """The request for vLLM, without ``model``. Raises BadRequest."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list", "messages")
    if len(messages) > MAX_MESSAGES:
        raise BadRequest(f"at most {MAX_MESSAGES} messages", "messages")
    out = {k: body[k] for k in PASSED if body.get(k) is not None}
    out["messages"] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise BadRequest(f"each message needs a role: {', '.join(ROLES)}", "messages")
        if isinstance(m.get("content"), list):
            _parts(m["content"], modalities)
        elif m.get("content") is not None and not isinstance(m["content"], str):
            raise BadRequest("a message's content is text or a list of parts", "messages")
        out["messages"].append({**m, "role": "system"} if m["role"] == "developer" else m)
    if out.get("tools"):
        if not tools:
            raise BadRequest("this model cannot call tools", "tools")
        if not isinstance(out["tools"], list) or len(out["tools"]) > MAX_TOOLS:
            raise BadRequest(f"tools must be a list of at most {MAX_TOOLS}", "tools")
    else:
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            out.pop(k, None)
    if body.get("n") not in (None, 1):
        raise BadRequest("one answer per request: n must be 1", "n")
    asked = body.get("max_completion_tokens") or body.get("max_tokens")
    if asked is not None:                                      # without it vLLM answers up to the end of the context or the server's limit
        if isinstance(asked, bool) or not isinstance(asked, int) or asked < 1:
            raise BadRequest("max_tokens must be a whole number above 0", "max_tokens")
        out["max_tokens"] = min(asked, cap)
    extra = body.get("chat_template_kwargs")
    out["chat_template_kwargs"] = thinking_options(isinstance(extra, dict) and extra.get("enable_thinking") is True, by_effort)      # off unless asked, as in the dashboard
    return out


def estimate(body: dict) -> int:
    """Roughly how many tokens the question has, before the server has counted it: four characters are about one token."""
    chars = media = 0
    for m in body.get("messages") or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for p in content:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    chars += len(p["text"])
                else:
                    media += 1
        if isinstance(m, dict) and m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"]))
    if body.get("tools"):
        chars += len(json.dumps(body["tools"]))
    return chars // 4 + media * MEDIA_TOKENS + 1


def chat_template(model: str) -> str:
    """The model's chat template, or an empty string."""
    folder = Path(model)
    try:
        return (folder / "chat_template.jinja").read_text()
    except (OSError, UnicodeDecodeError):
        try:
            template = json.loads((folder / "tokenizer_config.json").read_text()).get("chat_template") or ""
            return template if isinstance(template, str) else json.dumps(template)
        except (OSError, ValueError, AttributeError):
            return ""


def reasoning_parser(model: str) -> Optional[str]:
    """How this model marks its thinking, as the name of vLLM's parser, read from its chat template. None: it does not think before it answers."""
    text = chat_template(model)
    for mark, name in (("to=self", "muse_glimmer"), ("<|channel>", "gemma4"), ("<|channel|>", "openai_gptoss"), ("[THINK]", "mistral"), ("<arg_key>", "glm45")):
        if mark in text:
            return name
    if "<think>" not in text:
        return None
    try:
        kind = json.loads((Path(model) / "config.json").read_text()).get("model_type")
    except (OSError, ValueError, AttributeError):
        kind = None
    if kind == "nemotron_h":
        return "nemotron_v3"
    return "qwen3" if "enable_thinking" in text else "deepseek_r1"      # without a switch in the template the model always thinks


def thinks_by_effort(model: str) -> bool:
    """True for a model whose thinking cannot be turned off, only made shorter."""
    text = chat_template(model)
    return "reasoning_effort" in text and "enable_thinking" not in text


def thinking_options(on: bool, by_effort: bool = False) -> dict:
    """What the chat template is told about thinking."""
    if by_effort:
        return {} if on else {"reasoning_effort": "low"}
    return {"enable_thinking": on}


def tool_parser(model: str) -> Optional[str]:
    """How this model writes a tool call, as the name of vLLM's parser, read from its chat template. None: it was not trained to call tools."""
    text = chat_template(model)
    for mark, name in (("<arg_key>", "glm45"), ("<function=", "qwen3_coder"), ("<tool_call>", "hermes"), ("[TOOL_CALLS]", "mistral"),
                       ("<|python_tag|>", "llama3_json"), ("<|channel|>", "openai")):
        if mark in text:
            return name
    return None


def server_options(cap: int, parser: Optional[str]) -> list[str]:
    """vLLM options for shared use: the longest answer, and tool calls when the model can make them."""
    out = ["--override-generation-config", json.dumps({"max_new_tokens": cap})]
    return out + (["--enable-auto-tool-choice", "--tool-call-parser", parser] if parser else [])
