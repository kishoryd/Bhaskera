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
IN_MESSAGE = ("role", "content", "name", "tool_calls", "tool_call_id", "reasoning", "reasoning_content")
IN_MEDIA = {"image_url": ("url", "detail"), "video_url": ("url",), "audio_url": ("url",), "input_audio": ("data", "format")}
MAX_SCHEMA = 64 * 1024          # characters of a schema for the answer
MAX_TOOL_TEXT = 512 * 1024      # of all tools together
ROLES = ("system", "developer", "user", "assistant", "tool")
MEDIA = {"image_url": ("image", "url"), "video_url": ("video", "url"), "audio_url": ("audio", "url"), "input_audio": ("audio", "data")}
ALWAYS_THINK = ("param2moe", "sarvam_moe")      # model types that think even when their template says not to
# Models that build their prompts in Python instead of a chat template, so the template tells nothing.
# Model type -> vLLM's (tool call parser, thinking parser) for them.
CODE_FORMAT_PARSERS = {"qwen4_moe": ("qwen4", "qwen4")}
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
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


def _parts(content: list, modalities) -> list:
    """The parts again, each with nothing but its type and that type's own field: vLLM also acts on fields of other types."""
    out = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("text", "refusal"):
            if not isinstance(part.get(kind), str):
                raise BadRequest(f"a content part of type {kind!r} needs its text", "messages")
            out.append({"type": kind, kind: part[kind]})
            continue
        if not isinstance(kind, str) or kind not in MEDIA:
            raise BadRequest(f"a content part of type {kind!r} is not supported", "messages")
        name, field = MEDIA[kind]
        if name not in modalities:
            raise BadRequest(f"this model cannot read {name} files", "messages")
        given = part.get(kind) if isinstance(part.get(kind), dict) else {}
        value = given.get(field)
        if not isinstance(value, str) or (field == "url" and not value.startswith("data:")):       # the server never fetches an address for a caller
            raise BadRequest(f"send the {name} inside the request, as a data: URL", "messages")
        out.append({"type": kind, kind: {k: given[k] for k in IN_MEDIA[kind] if isinstance(given.get(k), str)}})
    return out


def _has_pattern(schema) -> bool:
    if isinstance(schema, dict):
        return isinstance(schema.get("pattern"), str) or isinstance(schema.get("patternProperties"), dict) or any(_has_pattern(v) for v in schema.values())
    return isinstance(schema, list) and any(_has_pattern(v) for v in schema)


def _without_patterns(schema):
    if isinstance(schema, dict):
        return {k: _without_patterns(v) for k, v in schema.items() if not (k == "pattern" and isinstance(v, str) or k == "patternProperties" and isinstance(v, dict))}
    return [_without_patterns(v) for v in schema] if isinstance(schema, list) else schema


def _answer_format(given) -> dict:
    """vLLM turns a schema into a grammar while everybody else waits. A regular expression of a few characters can keep it busy for minutes."""
    kind = given.get("type") if isinstance(given, dict) else None
    if kind in ("text", "json_object"):
        return {"type": kind}
    if kind != "json_schema" or not isinstance(given.get("json_schema"), dict):
        raise BadRequest("response_format is text, json_object, or json_schema with its schema", "response_format")
    if len(json.dumps(given["json_schema"])) > MAX_SCHEMA:
        raise BadRequest(f"the schema is longer than {MAX_SCHEMA} characters", "response_format")
    if _has_pattern(given["json_schema"]):
        raise BadRequest("a schema cannot use pattern or patternProperties here", "response_format")
    return {"type": kind, kind: given["json_schema"]}


def clean(body: dict, cap: int, modalities=("text",), tools: bool = True, switch: str = "on-off") -> dict:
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
        m = {k: m[k] for k in IN_MESSAGE if k in m}
        if isinstance(m.get("content"), list):
            m["content"] = _parts(m["content"], modalities)
        elif m.get("content") is not None and not isinstance(m["content"], str):
            raise BadRequest("a message's content is text or a list of parts", "messages")
        out["messages"].append({**m, "role": "system"} if m["role"] == "developer" else m)
    if out.get("tools"):
        if not tools:
            raise BadRequest("this model cannot call tools", "tools")
        if not isinstance(out["tools"], list) or len(out["tools"]) > MAX_TOOLS:
            raise BadRequest(f"tools must be a list of at most {MAX_TOOLS}", "tools")
        if len(json.dumps(out["tools"])) > MAX_TOOL_TEXT:
            raise BadRequest(f"the tools are longer than {MAX_TOOL_TEXT} characters", "tools")
        out["tools"] = _without_patterns(out["tools"])         # editors send them as a hint; the tool checks its input itself
    else:
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            out.pop(k, None)
    if out.get("response_format") is not None:
        out["response_format"] = _answer_format(out["response_format"])
    if body.get("functions"):
        raise BadRequest("functions is the old form; send tools", "functions")
    if body.get("n") not in (None, 1):
        raise BadRequest("one answer per request: n must be 1", "n")
    asked = body.get("max_completion_tokens") or body.get("max_tokens")
    if asked is not None:                                      # without it vLLM answers up to the end of the context or the server's limit
        if isinstance(asked, bool) or not isinstance(asked, int) or asked < 1:
            raise BadRequest("max_tokens must be a whole number above 0", "max_tokens")
        out["max_tokens"] = min(asked, cap)
    extra = body.get("chat_template_kwargs")
    on = extra.get("enable_thinking") if isinstance(extra, dict) else None
    effort = body.get("reasoning_effort")
    if effort is not None and effort not in EFFORTS:
        raise BadRequest(f"reasoning_effort is one of {', '.join(EFFORTS)}", "reasoning_effort")
    if on is None and effort is not None:                      # OpenAI's own field for the same thing
        on = effort not in ("none", "minimal")
    out["chat_template_kwargs"] = thinking_options(on is True, switch)      # off unless asked, as in the dashboard
    if switch == "effort" and on and effort in ("low", "medium", "high"):
        out["chat_template_kwargs"] = {"reasoning_effort": effort}
    return out


def estimate(body: dict) -> int:
    """Roughly how many tokens the question has, before the server has counted it: four characters are about one token."""
    chars = media = 0
    messages = body.get("messages")
    for m in messages if isinstance(messages, list) else []:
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


def _model_type(model: str) -> Optional[str]:
    try:
        return json.loads((Path(model) / "config.json").read_text()).get("model_type")
    except (OSError, ValueError, AttributeError):
        return None


def reasoning_parser(model: str) -> Optional[str]:
    """How this model marks its thinking, as the name of vLLM's parser, read from its chat template. None: it does not think before it answers."""
    if _model_type(model) in CODE_FORMAT_PARSERS:
        return CODE_FORMAT_PARSERS[_model_type(model)][1]
    text = chat_template(model)
    for mark, name in (("to=self", "muse_glimmer"), ("<|channel>", "gemma4"), ("<|channel|>", "openai_gptoss"), ("[THINK]", "mistral"), ("<arg_key>", "glm45")):
        if mark in text:
            return name
    if "<think>" not in text:
        return None
    if _model_type(model) == "nemotron_h":
        return "nemotron_v3"
    return "qwen3" if "enable_thinking" in text else "deepseek_r1"      # without a switch in the template the model always thinks


def thinking_switch(model: str) -> str:
    """How this model's thinking is controlled: ``on-off``, ``effort`` (it can only be made shorter) or ``always`` (it thinks whatever it is told)."""
    text = chat_template(model)
    if _model_type(model) in ALWAYS_THINK:
        return "always"
    return "effort" if "reasoning_effort" in text and "enable_thinking" not in text else "on-off"


def thinking_options(on: bool, switch: str = "on-off") -> dict:
    """What the chat template is told about thinking."""
    if switch == "effort":
        return {} if on else {"reasoning_effort": "low"}
    return {"enable_thinking": on or switch == "always"}


def tool_parser(model: str) -> Optional[str]:
    """How this model writes a tool call, as the name of vLLM's parser, read from its chat template. None: it was not trained to call tools."""
    if _model_type(model) in CODE_FORMAT_PARSERS:
        return CODE_FORMAT_PARSERS[_model_type(model)][0]
    text = chat_template(model)
    for mark, name in (("<arg_key>", "glm45"), ("<function=", "qwen3_coder"), ("<tool_call>", "hermes"), ("[TOOL_CALLS]", "mistral"),
                       ("<|python_tag|>", "llama3_json"), ("<|channel|>", "openai")):
        if mark in text:
            return name
    return None


def server_options(cap: int, parser: Optional[str]) -> list[str]:
    """vLLM options for shared use: the longest answer, and tool calls when the model can make them."""
    out = ["--override-generation-config", json.dumps({"max_new_tokens": cap}), "--allowed-media-domains", "none.invalid"]      # nothing is fetched
    return out + (["--enable-auto-tool-choice", "--tool-call-parser", parser] if parser else [])
