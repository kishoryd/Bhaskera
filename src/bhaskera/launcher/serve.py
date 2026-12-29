"""Try a fine-tuned model: a small chat server for one model and its adapter, run on a GPU node.

    ./submit.sh serve --run <mlflow run id>                     # on the cluster: the base model and adapter come from the run
    ./submit.sh serve --model <base folder> --adapter <adapter folder>
    python -m bhaskera.launcher.serve --model <base> --adapter <adapter> --port 8000      # directly, on a node with a GPU

The dashboard (``bhaskera-dashboard ray``) links the running server and shows a chat window for it. The same question can
be sent to the tuned model, to the base model, or to both side by side: the base answer comes from the same weights with the
adapter switched off, so no second copy is loaded.

The server speaks a small part of the OpenAI chat API:

    GET  /health                  {"status": "ready", "model": ..., "adapter": ...}
    GET  /v1/models
    POST /v1/chat/completions     {"messages": [...], "max_tokens": 256, "temperature": 0.7, "top_p": 0.9,
                                   "stream": true, "use_adapter": true}

A message's ``content`` is text, or for a model that reads images, video or audio a list of parts:
``[{"type": "text", "text": "What is in this?"}, {"type": "image", "data": "<base64 or data: URL>"}]`` (also ``video`` and ``audio``).
/health lists what the model accepts under ``modalities``. Each file is checked against its own type and size before it is decoded.

It listens on 127.0.0.1 only and serves only connections from the user who started it (see hub_guard.py); the dashboard
reaches it through an SSH link. One answer is generated at a time; others wait their turn.
"""
from __future__ import annotations

import os

from bhaskera import paths

# Keep the model's own layers, not kernels downloaded from the Hugging Face Hub (see bhaskera.models.compat). Set here and not
# imported from there: importing bhaskera.models loads torch and transformers, about 500 MB in every dashboard that only needs
# port_for_job from this file.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import argparse
import hmac
import http.client
import http.server
import json
import secrets
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Iterator, Optional

from . import asker, hub_guard, openai_api, share

MAX_BODY = 96 * 1024 * 1024                  # room for the media of a conversation, as base64
MAX_MESSAGES = 50
MAX_MEDIA_ITEMS = 8
MAX_MEDIA_BYTES = {"image": 12 << 20, "audio": 25 << 20, "video": 48 << 20}      # decoded size of one file
MAX_MEDIA_TOTAL = 56 << 20
MAX_CONTENT_CHARS = 20000                   # text of one message when the model's context length is not known
CHARS_PER_TOKEN = 4                         # about this many characters of text per token, for a limit set before tokenizing
MAX_DOC_CHARS = 4_000_000                   # text of one conversation at most, about 1M tokens (well under MAX_BODY)
MAX_NEW_TOKENS_CAP = 1024


def adapter_label(path: Optional[str]) -> Optional[str]:
    """A short name for the adapter: its folder name, or the training run's folder when it is the stored 'adapter'."""
    if not path:
        return None
    path = path.rstrip("/")
    name = os.path.basename(path)
    if name != "adapter":
        return name
    run = os.path.basename(os.path.dirname(os.path.dirname(path))) or name
    return run[:8] if len(run) == 32 and all(c in "0123456789abcdef" for c in run) else run          # an MLflow run id: its first 8 characters


def port_for_job(job_id: str | int, base: int = 8000) -> int:
    """The port a serve job listens on, so the dashboard can find it from the job id alone."""
    try:
        return base + int(job_id) % 1000
    except (TypeError, ValueError):
        return base


class RequestError(Exception):
    """A bad request: the message is returned to the caller with status 400."""


def _sniff(kind: str, raw: bytes) -> Optional[str]:
    """The file extension for media of this kind when its first bytes say what it claims to be, else None."""
    h = raw[:16]
    if kind == "image":
        if h.startswith(b"\x89PNG\r\n\x1a\n"):
            return ".png"
        if h.startswith(b"\xff\xd8\xff"):
            return ".jpg"
        if h[:4] == b"RIFF" and h[8:12] == b"WEBP":
            return ".webp"
        return {b"GIF8": ".gif", b"BM": ".bmp"}.get(h[:4]) or (".bmp" if h[:2] == b"BM" else None)
    if kind == "audio":
        if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
            return ".wav"
        if h[:4] == b"fLaC":
            return ".flac"
        if h[:4] == b"OggS":
            return ".ogg"
        if h[:3] == b"ID3" or h[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
            return ".mp3"
        return None
    if kind == "video":
        if h[4:8] == b"ftyp":
            return ".mp4"
        if h[:4] == b"\x1aE\xdf\xa3":
            return ".webm"
        if h[:4] == b"RIFF" and h[8:12] == b"AVI ":
            return ".avi"
    return None


def decode_media(kind: str, data) -> tuple[bytes, str]:
    """(bytes, extension) of one attached file given as base64 or a data: URL, or a RequestError."""
    import base64
    import binascii
    if not isinstance(data, str) or not data:
        raise RequestError(f"a {kind} part needs its file as base64 in 'data'")
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    if len(data) > MAX_MEDIA_BYTES[kind] * 4 // 3 + 16:
        raise RequestError(f"a {kind} file is larger than {MAX_MEDIA_BYTES[kind] >> 20} MB")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise RequestError(f"the {kind} file is not valid base64")
    ext = _sniff(kind, raw)
    if ext is None:
        raise RequestError(f"the attached file does not look like a supported {kind} file")
    return raw, ext


# OpenAI options this server does not carry out, with the test for a value that asks for something. Silently ignoring
# them gives wrong results with no warning (n=3 returns one answer; stop never stops), so such a request is refused.
UNSUPPORTED = {"n": lambda v: v not in (None, 1), "stop": bool, "logprobs": bool, "top_logprobs": bool, "seed": lambda v: v is not None,
               "response_format": lambda v: isinstance(v, dict) and v.get("type") not in (None, "text"), "tools": bool,
               "tool_choice": lambda v: v not in (None, "none", "auto"), "presence_penalty": bool, "frequency_penalty": bool, "logit_bias": bool,
               "top_k": lambda v: v not in (None, -1, 0), "min_p": bool, "repetition_penalty": lambda v: v not in (None, 1, 1.0)}


def unsupported(body: dict) -> list[str]:
    return [k for k, asks in UNSUPPORTED.items() if k in body and asks(body[k])]


def text_limit(context: Optional[int]) -> Optional[int]:
    """Characters of text one conversation may hold, from the model's context length; None when it is not known."""
    if not context:
        return None
    return max(MAX_CONTENT_CHARS, min(MAX_DOC_CHARS, int(context) * CHARS_PER_TOKEN))


def check_text(text: str, so_far: int, max_chars: Optional[int]) -> int:
    """The conversation's text length with this text added; refuses text longer than the model reads."""
    if max_chars is None:
        if len(text) > MAX_CONTENT_CHARS:
            raise RequestError(f"a message is longer than {MAX_CONTENT_CHARS} characters")
        return so_far + len(text)
    if so_far + len(text) > max_chars:
        raise RequestError(too_long(max_chars))
    return so_far + len(text)


def too_long(max_chars: int) -> str:
    """What to tell someone whose text is longer than the model reads."""
    return (f"the text is longer than this model reads (about {max_chars // CHARS_PER_TOKEN:,} tokens, {max_chars:,} characters): "
            "send a shorter part, or serve the model with a longer context length")


def parse_request(body: dict, cap: Optional[int] = None, max_chars: Optional[int] = None) -> dict:
    """Check a chat request and fill in defaults. ``max_chars``: the text the whole conversation may hold (text_limit);
    None keeps the older rule of MAX_CONTENT_CHARS per message."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    if len(messages) > MAX_MESSAGES:
        raise RequestError(f"at most {MAX_MESSAGES} messages")
    clean, kinds, total, text_total = [], set(), 0, 0
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            raise RequestError("each message needs a role (system, user or assistant) and a content")
        content = m.get("content")
        if isinstance(content, str):
            text_total = check_text(content, text_total, max_chars)
            clean.append({"role": m["role"], "content": content})
            continue
        if not isinstance(content, list) or not content:
            raise RequestError("each message needs a role (system, user or assistant) and a text content")
        parts = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise RequestError("a text part needs its text")
                text_total = check_text(text, text_total, max_chars)
                parts.append({"type": "text", "text": text})
            elif kind in MAX_MEDIA_BYTES:
                if m["role"] != "user":
                    raise RequestError("only the user's messages can carry files")
                raw, ext = decode_media(kind, part.get("data"))
                total += len(raw)
                if total > MAX_MEDIA_TOTAL:
                    raise RequestError(f"the attached files add up to more than {MAX_MEDIA_TOTAL >> 20} MB")
                kinds.add(kind)
                parts.append({"type": kind, "bytes": raw, "ext": ext})
            else:
                raise RequestError("a content part is text, image, video or audio")
        clean.append({"role": m["role"], "content": parts})
    if sum(1 for m in clean if isinstance(m["content"], list) for p in m["content"] if p["type"] != "text") > MAX_MEDIA_ITEMS:
        raise RequestError(f"at most {MAX_MEDIA_ITEMS} files per conversation")

    def number(name, default, lo, hi):
        v = body.get(name, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RequestError(f"{name} must be a number")
        return min(max(v, lo), hi)

    return {"messages": clean, "media": sorted(kinds), "max_tokens": int(number("max_tokens", 256, 1, cap or MAX_NEW_TOKENS_CAP)),
            "temperature": float(number("temperature", 0.7, 0.0, 2.0)), "top_p": float(number("top_p", 0.9, 0.05, 1.0)),
            "stream": bool(body.get("stream", False)), "use_adapter": bool(body.get("use_adapter", True)),
            "thinking": bool(body.get("thinking", False))}


END_OF_TURN = ("<|im_end|>", "<|eot_id|>", "<|end_of_turn|>", "<end_of_turn>", "<|end|>", "<|endoftext|>", "</s>", "<|eom_id|>")


def stop_token_ids(tokenizer, generation_config=None) -> list[int]:
    """Every token id that ends the assistant's turn: the generation config's and the tokenizer's end of text, plus the end-of-turn markers of
    the common chat templates that this tokenizer has as single tokens. Some models (Qwen2.5-Omni's thinker) list only <|endoftext|>, so
    generation ran on past <|im_end|> into a made-up next turn."""
    ids: list[int] = []

    def add(v):
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            if isinstance(x, int) and x >= 0 and x not in ids:
                ids.append(x)

    add(getattr(generation_config, "eos_token_id", None))
    add(getattr(tokenizer, "eos_token_id", None))
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    unk = getattr(tokenizer, "unk_token_id", None)
    for t in END_OF_TURN:
        i = vocab.get(t)
        if isinstance(i, int) and i != unk:
            add(i)
    return ids


def fit_context(prompt_tokens: int, max_new: int, max_len: int) -> tuple[int, int]:
    """(prompt tokens to keep, answer tokens) so that both fit in ``max_len``; the newest part of the prompt is kept. 0: no limit."""
    if not max_len:
        return prompt_tokens, max_new
    new = max(1, min(max_new, max_len - min(prompt_tokens, max_len // 2)))     # the prompt keeps at least half when the answer asked for is long
    keep = min(prompt_tokens, max_len - new)
    return keep, min(max_new, max_len - keep)


class ModelHost:
    """The base model with its adapter, loaded once, and the generation lock."""

    def __init__(self, model: str, adapter: Optional[str] = None, dtype: str = "bfloat16", four_bit: bool = False,
                 trust_remote_code: bool = False, device_map: str = "auto", max_len: int = 0):
        import torch
        self.max_len = int(max_len or 0)            # longest prompt plus answer, in tokens; 0: the model's own limit
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.model_path, self.adapter_path = model, adapter
        self.processor, self.media = None, []
        config = AutoConfig.from_pretrained(model, trust_remote_code=trust_remote_code)
        from bhaskera.models.multimodal import config_modalities, is_multimodal_config, model_class_and_config
        self.multimodal = is_multimodal_config(config)
        if self.multimodal:                     # a model that reads images, video or audio: its own class and processor
            from bhaskera.data.multimodal import load_processor
            cls, build_config = model_class_and_config("multimodal", config)
            self.processor = load_processor(model, {}, trust_remote_code)
            self.tokenizer = self.processor.tokenizer
            have = config_modalities(config)
            self.media = (["image", "video"] if "vision" in have else []) + (["audio"] if "audio" in have else [])
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
        kwargs: dict = {"torch_dtype": getattr(torch, dtype), "trust_remote_code": trust_remote_code}
        if torch.cuda.is_available():
            kwargs["device_map"] = device_map
        if four_bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=getattr(torch, dtype),
                                                               bnb_4bit_quant_type="nf4")
        from bhaskera.models.fast_load import fast_from_pretrained
        with fast_from_pretrained(model, kwargs.get("device_map")):
            if self.multimodal:
                self.model = cls.from_pretrained(model, config=build_config,
                                                 **{k: v for k, v in kwargs.items() if k != "trust_remote_code"})
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        self.has_adapter = bool(adapter)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.lock = threading.Lock()
        self.device = next(self.model.parameters()).device
        self.stop_ids = stop_token_ids(self.tokenizer, getattr(self.model, "generation_config", None))

    def _prompt_ids(self, messages: list[dict], thinking: bool):
        messages = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else
                     " ".join(p["text"] for p in m["content"] if p["type"] == "text")} for m in messages]
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        except Exception:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    def _media_inputs(self, req: dict, folder: str):
        """The model inputs for a conversation that may carry files: the files are written to ``folder`` (the processor
        and the video decoder read paths), turned into the chat template's parts, and run through the model's processor."""
        import torch
        from bhaskera.data.multimodal import load_media, run_processor
        items, messages = [], []
        for m in req["messages"]:
            if isinstance(m["content"], str):
                messages.append({"role": m["role"], "content": [{"type": "text", "text": m["content"]}]})
                continue
            parts = []
            for p in m["content"]:
                if p["type"] == "text":
                    parts.append(p)
                else:
                    path = os.path.join(folder, f"{len(items)}{p['ext']}")
                    with open(path, "wb") as f:
                        f.write(p["bytes"])
                    items.append({"type": p["type"], "path": path})
                    parts.append({"type": p["type"], p["type"]: path})
            messages.append({"role": m["role"], "content": parts})
        try:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=req["thinking"])
        except TypeError:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        try:
            media = load_media(items, self.processor, {})
            inputs = run_processor(self.processor, [text], media)
        except Exception as e:
            raise RuntimeError(f"could not read the attached files: {str(e)[:200]}")
        dtype = next(self.model.parameters()).dtype
        return {k: (v.to(self.device, dtype) if torch.is_tensor(v) and v.is_floating_point() else v.to(self.device) if torch.is_tensor(v) else v)
                for k, v in inputs.items()}

    def generate(self, req: dict) -> Iterator[str]:
        """Pieces of the answer as they are produced. One caller at a time."""
        import contextlib
        import tempfile
        import torch
        from transformers import TextIteratorStreamer
        keep = tempfile.TemporaryDirectory(prefix="bhaskera-chat-") if self.multimodal else None
        try:
            yield from self._generate(req, keep.name if keep else None, contextlib, torch, TextIteratorStreamer)
        finally:
            if keep:
                keep.cleanup()

    def _generate(self, req, folder, contextlib, torch, TextIteratorStreamer) -> Iterator[str]:
        asked = req                                               # the caller's request: req["finish"] tells it why the answer ended
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        sampling = req["temperature"] > 0
        if folder is not None:
            gen = dict(self._media_inputs(req, folder))
        else:
            ids = self._prompt_ids(req["messages"], req["thinking"])
            keep, req = fit_context(ids.shape[1], req["max_tokens"], getattr(self, "max_len", 0)), dict(req)
            ids, req["max_tokens"] = ids[:, ids.shape[1] - keep[0]:], keep[1]   # over the limit: the oldest part of the conversation is left out
            gen = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        gen.update({"max_new_tokens": req["max_tokens"], "streamer": streamer,
                    "do_sample": sampling, "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id})
        if getattr(self, "stop_ids", None):
            gen["eos_token_id"] = self.stop_ids                  # end of the turn, not only end of text (Qwen2.5-Omni ran on past <|im_end|>)
        if sampling:
            gen.update(temperature=req["temperature"], top_p=req["top_p"])
        stop = threading.Event()                  # set when the caller goes away (Stop on the page): generation ends at the next token
        gen["stopping_criteria"] = [_StopWhen(stop, torch)]
        use_adapter = req["use_adapter"] or not self.has_adapter
        errors: list[BaseException] = []
        made: list[int] = []

        def run():
            ctx = contextlib.nullcontext() if use_adapter else self.model.disable_adapter()
            try:
                with ctx, torch.inference_mode():
                    out = self.model.generate(**gen)
                made.append(int(out.shape[-1]) - int(gen["input_ids"].shape[-1]) if "input_ids" in gen else 0)
            except BaseException as e:           # reported to the caller; the streamer must still end
                errors.append(e)
                streamer.end()

        with self.lock:
            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            try:
                for piece in streamer:
                    yield piece
            finally:                              # also when the caller stopped reading: the GPU is free before the next question
                stop.set()
                worker.join()
        if errors:
            raise RuntimeError(str(errors[0])[:300])
        if made and made[0] >= req["max_tokens"]:
            asked["finish"] = "length"                            # cut at the longest answer allowed, not finished


class _StopWhen:
    """A stopping criterion of generate(): stop every sequence once the event is set."""

    def __init__(self, event: threading.Event, torch):
        self.event, self.torch = event, torch

    def __call__(self, input_ids, scores, **kwargs):
        return self.torch.full((input_ids.shape[0],), self.event.is_set(), dtype=self.torch.bool, device=input_ids.device)


def _is_thought(piece: str) -> bool:
    from .serve_vllm import Thought
    return isinstance(piece, Thought)


def _chunk(content: str, finish: Optional[str] = None) -> bytes:
    delta = {"reasoning" if _is_thought(content) else "content": content} if content else {}
    return ("data: " + json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n").encode()


def _tokens_so_far(line: bytes) -> int:
    """vLLM's own count, when this line of the stream carries it; else 0."""
    if b'"completion_tokens"' not in line:
        return 0
    try:
        return int((json.loads(line[6:]).get("usage") or {}).get("completion_tokens") or 0)
    except (ValueError, AttributeError, TypeError):
        return 0


class Stats:
    """What the job card shows about a running server: requests, how long answers take, tokens per second, errors."""

    def __init__(self, clock=time.monotonic):
        self._clock, self._lock = clock, threading.Lock()
        self.started = clock()
        self.requests = self.in_flight = self.errors = self.tokens = 0
        self.busy_s = self.first_s = 0.0
        self.firsts = 0

    def begin(self) -> float:
        with self._lock:
            self.in_flight += 1
        return self._clock()

    def first_token(self, t0: float) -> None:
        with self._lock:
            self.first_s += self._clock() - t0
            self.firsts += 1

    def end(self, t0: float, tokens: int, ok: bool) -> None:
        with self._lock:
            self.in_flight -= 1
            self.requests += 1
            self.errors += 0 if ok else 1
            self.tokens += tokens
            self.busy_s += self._clock() - t0

    def snapshot(self) -> dict:
        with self._lock:
            done = self.requests or 0
            return {"requests": done, "in_flight": self.in_flight, "errors": self.errors, "tokens": self.tokens,
                    "uptime_s": round(self._clock() - self.started, 1),
                    "avg_latency_s": round(self.busy_s / done, 2) if done else None,
                    "avg_first_token_s": round(self.first_s / self.firsts, 2) if self.firsts else None,
                    "tokens_per_s": round(self.tokens / self.busy_s, 1) if self.busy_s > 0 else None}


class _Progress:
    """How far one request got, so the statistics are right even when the answer stops half way."""

    def __init__(self) -> None:
        self.tokens = 0
        self.ok = False


class ChatRequestHandler(http.server.BaseHTTPRequestHandler):
    """One chat request. make_handler gives it the model host, the info for /health, the token cap and the statistics."""

    host = None
    info: dict = {}
    cap: Optional[int] = None           # the longest answer; without it 1024 tokens here and 16384 through the gateway
    max_chars: Optional[int] = None     # text of one conversation, from the model's context length (text_limit)
    stats: Optional[Stats] = None
    peer_check = None
    token = ""                         # set in shared mode: requests from the gateway carry it
    protocol_version = "HTTP/1.1"
    server_version = "bhaskera-serve"

    def log_message(self, *args):
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _allowed(self) -> bool:
        given = self.headers.get(share.GATEWAY_HEADER, "")
        self.from_gateway = False
        if self.token and given and hmac.compare_digest(given.encode(), self.token.encode()):
            self.from_gateway = True
            return True
        if not self.peer_check(self.client_address, self.connection.getsockname()[:2]):
            self._json(403, {"error": "private to the user who started this server"})
            return False
        if (self.headers.get("Host") or "").split(":")[0] not in ("localhost", "127.0.0.1"):
            self._json(421, {"error": "use localhost"})
            return False
        return True

    def do_GET(self):
        if self.token and self.headers.get(share.PROVE_HEADER):
            return self._json(200, {"proof": share.proof(self.token, self.headers[share.PROVE_HEADER])})
        if not self._allowed():
            return
        if self.path == "/health":
            out = {"status": "ready", **self.info, "metrics": self.stats.snapshot()}
            if self.from_gateway:
                if hasattr(self.host, "alive") and not self.host.alive():
                    return self._json(503, {**out, "status": "the engine does not answer"})
                if hasattr(self.host, "load"):
                    out["load"] = self.host.load()
            if hasattr(self.host, "replicas"):
                try:
                    out["replicas_state"] = self.host.replicas()
                except Exception:
                    pass
            return self._json(200, out)
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": self.info.get("model", "model"), "object": "model"}]})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        self.close_connection = True                           # one question on a connection: what a refusal leaves unread is never taken for a request
        if not self._allowed():
            return
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        if self.from_gateway and getattr(self.host, "openai", False):
            return self._pass_on()
        req = self._read_chat_request()
        if req is None or self._refuse_unreadable_media(req):
            return
        started = self.stats.begin()
        progress = _Progress()
        try:
            if req["stream"]:
                self._answer_streaming(req, started, progress)
            else:
                self._answer_whole(req, started, progress)
        finally:
            self.stats.end(started, progress.tokens, progress.ok)

    def _read_chat_request(self) -> Optional[dict]:
        """The checked request, or None after an error answer has been sent."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self._json(413, {"error": "request too large"})
                return None
            body = json.loads(self.rfile.read(length) or b"{}")
            asked = unsupported(body) if isinstance(body, dict) else []
            if asked:
                raise RequestError(f"this server does not support {', '.join(asked)}: serve the model with --engine vllm to use "
                                   + ("them" if len(asked) > 1 else "it"))
            return parse_request(body, self.cap, self.max_chars)
        except (ValueError, RequestError) as e:
            self._json(400, {"error": str(e)})
            return None

    def _pass_on(self) -> None:
        """A request from the gateway, answered by vLLM's own OpenAI API, word for word."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._json(413, {"error": "request too large"})
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise openai_api.BadRequest("the request is not a JSON object")
            request = openai_api.clean(body, self.cap or openai_api.MAX_ANSWER, self.info.get("modalities", ["text"]),
                                       self.host.tools, getattr(self.host, "switch", "on-off"))
        except openai_api.BadRequest as e:
            return self._json(400, e.body())
        except ValueError:
            return self._json(400, {"error": "the request is not JSON"})
        except Exception:                                      # a shape nobody thought of is the caller's mistake, not a broken server
            return self._json(400, {"error": "the request could not be read"})
        started, progress = self.stats.begin(), _Progress()
        conn = None
        try:
            try:
                conn, answer = self.host.ask(request, self.connection)
            except asker.Gone:
                self.close_connection = True
                return None
            except TimeoutError:
                return self._json(504, {"error": "the engine took too long"})
            except (OSError, http.client.HTTPException) as e:
                return self._json(503, {"error": f"cannot reach the engine: {e}"})
            if (answer.getheader("Content-Type") or "").startswith("text/event-stream"):
                self._pass_stream(answer, started, progress)
            else:
                data = answer.read()
                progress.ok = answer.status < 500
                try:
                    progress.tokens = int(json.loads(data)["usage"]["completion_tokens"])
                except (ValueError, KeyError, TypeError):
                    pass
                self.send_response(answer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except (OSError, http.client.HTTPException):           # the gateway or the engine went away: the closed connection says so
            self.close_connection = True
        finally:
            if conn is not None:
                conn.close()                                   # vLLM stops working on an answer nobody reads
            self.stats.end(started, progress.tokens, progress.ok)

    def _pass_stream(self, answer, started: float, progress: "_Progress") -> None:
        self.send_response(answer.status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")                # the end of the stream; sets close_connection too
        self.end_headers()
        rest = b""
        while data := answer.read1(65536):                     # all that has arrived, in one go
            self.wfile.write(data)
            *lines, rest = (rest + data).split(b"\n")
            for line in lines:
                if line.startswith(b"data: [DONE]"):
                    progress.ok = True
                elif line.startswith(b"data: "):
                    if not progress.tokens:
                        self.stats.first_token(started)
                    progress.tokens = _tokens_so_far(line) or progress.tokens + 1

    def _refuse_unreadable_media(self, req: dict) -> bool:
        """Answer 400 and return True when the request has files this model cannot read."""
        accepted = set(self.info.get("modalities", ["text"]))
        missing = [k for k in req["media"] if k not in accepted]
        if not missing:
            return False
        if len(accepted) > 1:
            reads = f" (it reads: {', '.join(sorted(accepted - {'text'}))})"
        else:
            reads = " (it reads text only)"
        self._json(400, {"error": f"this model cannot read {', '.join(missing)} files" + reads})
        return True

    def _answer_streaming(self, req: dict, started: float, progress: "_Progress") -> None:
        """Send the answer piece by piece as server-sent events."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for piece in self.host.generate(req):
                if not progress.tokens:
                    self.stats.first_token(started)
                progress.tokens += 1
                self.wfile.write(_chunk(piece))
                self.wfile.flush()
            self.wfile.write(_chunk("", req.get("finish") or "stop") + b"data: [DONE]\n\n")
            progress.tokens = req.get("tokens") or progress.tokens
            progress.ok = True
        except (BrokenPipeError, ConnectionResetError):
            progress.ok = True  # the caller closed the page
        except Exception as e:
            self.wfile.write(("data: " + json.dumps({"error": str(e)}) + "\n\n").encode())

    def _answer_whole(self, req: dict, started: float, progress: "_Progress") -> None:
        """Collect the whole answer, then send it in one piece."""
        pieces = []
        try:
            for piece in self.host.generate(req):
                if not progress.tokens:
                    self.stats.first_token(started)
                progress.tokens += 1
                pieces.append(piece)
        except Exception as e:
            return self._json(500, {"error": str(e)})
        progress.ok = True
        progress.tokens = req.get("tokens") or progress.tokens
        message = {"role": "assistant", "content": "".join(p for p in pieces if not _is_thought(p))}
        thoughts = "".join(p for p in pieces if _is_thought(p))
        if thoughts:
            message["reasoning"] = thoughts
        self._json(200, {"object": "chat.completion", "model": self.info.get("model"),
                         "choices": [{"index": 0, "message": message, "finish_reason": req.get("finish") or "stop"}],
                         "bhaskera": {"adapter": req["use_adapter"] and bool(self.info.get("adapter")),
                                      "seconds": round(time.monotonic() - started, 2), "tokens": progress.tokens}})



def make_handler(host, info: dict, cap: Optional[int] = None, peer_check=hub_guard.same_user_peer, stats: Optional[Stats] = None):
    """Request handler. ``host`` needs ``generate(req)`` yielding text pieces (see ModelHost); ``info`` is shown by /health.
    /health also carries ``metrics`` (see Stats) and, when ``host`` has ``replicas()``, the state of each model copy."""
    return type("Handler", (ChatRequestHandler,), {"host": host, "info": info, "cap": cap, "peer_check": staticmethod(peer_check),
                                                   "stats": stats or Stats()})


SHARE_AS = ""                           # the name given with --share: this server also answers the gateway (gateway.py)


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 1024           # callers waiting to be let in; the default of 5 drops connections when many ask at the same moment


class _SharedServer(_Server):
    """A chat server that other nodes can reach, for as long as it is announced to the gateway."""

    announcement = None
    most = 1024                         # connections at the same time; the gateway sends far fewer

    def process_request(self, request, client_address):
        with self._count:
            full = self._open >= self.most
            self._open += not full
        if full:
            return self.shutdown_request(request)
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._count:
                self._open -= 1

    def serve_forever(self, *args, **kw):
        self.announcement = share.Announcement(SHARE_AS, socket.gethostname(), self.server_port, {**self.info, "answer": self.RequestHandlerClass.cap}, self.RequestHandlerClass.token).start()
        try:
            super().serve_forever(*args, **kw)
        finally:
            self.announcement.stop()


def serve(host, info: dict, port: int, cap: Optional[int] = None, peer_check=hub_guard.same_user_peer) -> http.server.ThreadingHTTPServer:
    handler = make_handler(host, info, cap, peer_check)
    handler.max_chars = text_limit(info.get("context"))
    if SHARE_AS:
        handler.token = secrets.token_urlsafe(32)
        handler.timeout = 60                                   # a silent connection does not hold a thread
        srv = _SharedServer(("0.0.0.0", port), handler)
        srv._open, srv._count = 0, threading.Lock()
        srv.info = info
    else:
        srv = _Server(("127.0.0.1", port), handler)
    srv.daemon_threads = True
    return srv


def checkpoint_adapter(store: str, run_id: str, step: int, cache: Optional[str] = None) -> str:
    """The LoRA adapter of one saved step of a run, exported once into ~/.cache/bhaskera/adapters/<run>/<name>-step<N> and reused.
    The folder name is what the chat window shows next to the model, so two checkpoints of one run can be told apart."""
    import tempfile
    import yaml
    from . import export, fullmodel, resume
    rec = resume.run_record(store, run_id)
    params = Path(rec["run_dir"]) / "params"
    read = lambda k, d="": (params / k).read_text().strip() if (params / k).exists() else d
    if read("lora.enabled", "True").lower() in ("false", "0"):
        raise export.ExportError("this run trained the whole model, so a checkpoint is a model, not an adapter")
    if step not in resume.checkpoint_steps(rec["save_dir"]):
        raise export.ExportError(f"run {rec['name'] or run_id} has no complete checkpoint at step {step} in {rec['save_dir']}")
    root = Path(cache or os.path.expanduser("~/.cache/bhaskera/adapters")) / run_id
    out = root / f"{rec['name'] or 'run'}-step{step}"
    if (out / "adapter_config.json").exists():
        return str(out)
    cfg = {"model": {"name": read("model.name")}, "lora": {"r": int(read("lora.r", "16")), "alpha": int(read("lora.alpha", "32")),
                                                          "dropout": float(read("lora.dropout", "0.0"))}}
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=root, delete=False) as f:
        yaml.safe_dump(cfg, f)
    try:
        tmp = root / (out.name + ".part")
        export.export_adapter(str(fullmodel.step_folder(rec["save_dir"], step)), f.name, str(tmp), progress=lambda m: print(m, flush=True))
        os.replace(tmp, out)
    finally:
        os.unlink(f.name)
    return str(out)


class _UsageError(Exception):
    """A wrong or impossible option: main prints it as one "error:" line and exits with 1."""


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bhaskera-serve", description="Chat with a fine-tuned model.")
    p.add_argument("--run", help="MLflow run id of the training run (finds the base model and the adapter)")
    p.add_argument("--model", help="base model folder")
    p.add_argument("--adapter", help="adapter folder")
    p.add_argument("--checkpoint", type=int, default=0, help="with --run: serve the LoRA adapter of this saved step (step_N) instead of the run's final one")
    p.add_argument("--store", default=paths.mlflow_store(), help="MLflow store that holds the run (default: yours)")
    p.add_argument("--port", type=int, help="default: 8000 + (Slurm job id mod 1000)")
    p.add_argument("--dtype", default="bfloat16", help="model precision (default bfloat16)")
    p.add_argument("--4bit", action="store_true", dest="four_bit", help="load the base model in 4 bits (less memory, a little less accurate)")
    p.add_argument("--max-new-tokens-cap", type=int, dest="cap", help=f"longest answer the server allows, in tokens (default {MAX_NEW_TOKENS_CAP}, or {openai_api.MAX_ANSWER} for people with an API key)")
    p.add_argument("--trust-remote-code", action="store_true", dest="trust", help="allow the model's own Python code")
    p.add_argument("--engine", choices=("ray", "vllm", "auto", "transformers"), default=None,
                   help="ray (default; with --share: vllm): Ray Serve, one copy of the model per GPU, several answers at once, every feature; vllm: batching and paged attention, "
                        "and the way to serve a model that needs several nodes; auto: pick one from the model and --context-len (see serve_pick.py); "
                        "transformers: one plain copy, one answer at a time")
    p.add_argument("--replicas", type=int, default=0, help="copies of the model: ray (default one per GPU of the Ray cluster), vllm (data parallel on one node)")
    p.add_argument("--tensor-parallel", type=int, default=0, dest="tp", help="GPUs one copy of the model uses, for every engine (default 1; all GPUs of a node for a model split over several nodes)")
    p.add_argument("--gpus", type=int, default=0, help="GPUs to use on each node: as many copies of the model as fit, --tensor-parallel GPUs each (default: all for ray and for vllm on one node, one copy for the others)")
    p.add_argument("--nodes", type=int, default=1, help="nodes of the job (the model is split over them with vllm; ray spreads copies over them)")
    p.add_argument("--max-model-len", type=int, default=0, dest="max_len", help="longest prompt plus answer in tokens, for every engine (default: the model's); older turns are left out to fit")
    p.add_argument("--context-len", type=int, default=4096, dest="context_len", help="auto: the longest conversation you need, in tokens")
    p.add_argument("--users", type=int, default=1, help="auto: questions at the same time")
    p.add_argument("--auto-restart", action="store_true", dest="auto_restart", help="start the job again, for the time it had left, if the server crashes or its node fails (used by submit.sh and serve.sbatch)")
    p.add_argument("--share", default="", metavar="NAME", help="let other people use this model under NAME, through bhaskera-gateway and their API keys")
    p.add_argument("--tool-parser", default="auto", metavar="PARSER", help="with --share and vllm: how the model writes tool calls, as a vLLM parser name, or none (default: read from the model)")
    p.add_argument("--reasoning-parser", default="auto", metavar="PARSER", help="vllm: how the model marks its thinking, which is then kept apart from the answer, as a vLLM parser name, or none (default: read from the model)")
    p.add_argument("--speculative", nargs="?", const="ngram", default=None, choices=("ngram", "mtp"),
                   help="vllm: guess several words at a time. ngram (the default) guesses from the conversation: faster when answers repeat it, as in "
                        "editing code or summarising. mtp uses the model's own extra prediction layers, for models that ship them")
    p.add_argument("--copies-over-nodes", action="store_true", dest="spread",
                   help="vllm with --nodes: a copy of the model on the GPUs of every node, all behind one address, "
                        "instead of one copy split over the nodes")
    p.add_argument("--fp8", action="store_true", help="vllm: keep the weights in 8 bits (made while loading): half the memory, so fewer GPUs, about the same answers")
    p.add_argument("--cpu-cache", type=int, nargs="?", const=0, default=None, metavar="GIB", help="vllm: keep earlier conversations in this much CPU memory, so that long ones continue faster (without a number: a quarter of the node's memory)")
    return p


def _gpus_on_node() -> int:
    """GPUs this server may use: those it was handed in CUDA_VISIBLE_DEVICES (a judge job gives each of its two servers one
    GPU of the node), else all the GPUs of the node that Slurm gave the job."""
    seen = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    return len(seen) if seen else int(os.environ.get("SLURM_GPUS_ON_NODE", "1") or 1)


def _model_and_adapter(args) -> tuple:
    """The base model folder and the adapter folder, from --model/--adapter or from the MLflow run."""
    model, adapter = args.model, args.adapter
    if args.run:
        from .evaluate import EvalError, from_run
        try:
            run_model, run_adapter = from_run(args.store, args.run)
        except EvalError as e:
            raise _UsageError(e)
        model, adapter = model or run_model, adapter or run_adapter
        if args.checkpoint:
            try:
                if run_adapter:
                    adapter = checkpoint_adapter(args.store, args.run, args.checkpoint)
                else:                                     # every weight was trained: the checkpoint is a model of its own
                    from . import fullmodel, resume
                    from .evaluate import resolve_run
                    run_dir = resume.run_record(args.store, resolve_run(args.store, args.run))["run_dir"]
                    model = args.model or fullmodel.folder(run_dir, args.checkpoint)
            except Exception as e:                        # ExportError, ResumeError, a missing file: one line for the job log
                raise _UsageError(e)
    elif args.checkpoint:
        raise _UsageError("--checkpoint needs --run (the run whose checkpoints to use)")
    if not model:
        raise _UsageError("give --model <base model folder>, or --run <mlflow run id>")
    from . import serve_vllm
    problem = serve_vllm.adapter_mismatch(model, adapter)
    if problem:
        raise _UsageError(problem)
    return model, adapter


def _attention_heads(model: str) -> int:
    try:
        from . import recommend
        return recommend.read_model(model).get("heads", 0) if Path(model).is_dir() else 0
    except Exception:
        return 0


def _check_gpu_split(model: str, tp: int, nodes: int, spread: bool = False) -> None:
    """vLLM splits the attention heads over GPUs: refuse a GPU count that does not divide them, or a model that cannot be split."""
    from . import serve_pick
    from .openai_api import _model_type
    per_copy = tp or (_gpus_on_node() if nodes > 1 and not spread else 1)
    problem = serve_pick.split_problem(_attention_heads(model), per_copy) or serve_pick.one_gpu_problem(_model_type(model), per_copy)
    if problem:
        raise _UsageError(problem)


def _run_ray(args, model, adapter, port, tp) -> int:
    from . import serve_ray
    return serve_ray.run(model, adapter, port, replicas=args.replicas, gpus_per_replica=float(tp or 1), dtype=args.dtype,
                         four_bit=args.four_bit, trust_remote_code=args.trust, cap=args.cap, max_len=args.max_len)


def _run_vllm(args, model, adapter, port, tp, nodes) -> int:
    from . import serve_vllm
    spread = bool(getattr(args, "spread", False)) and nodes > 1               # copies over the nodes, not one copy split over them
    gpus_per_copy = (tp or _gpus_on_node()) if nodes > 1 and not spread else (tp or 1)
    if spread:
        _check_spread_copies(args, gpus_per_copy, nodes)
    else:
        _check_replicas(args.replicas, gpus_per_copy, nodes)
    return serve_vllm.run(model, adapter, port, tensor_parallel=gpus_per_copy, pipeline_parallel=1 if spread else nodes,
                          copies_nodes=nodes if spread else 1,
                          max_model_len=args.max_len, dtype=args.dtype, trust_remote_code=args.trust, cap=args.cap,
                          four_bit=args.four_bit, replicas=args.replicas, tool_parser=args.tool_parser,
                          reasoning_parser=args.reasoning_parser, speculative=args.speculative or False, cpu_cache=args.cpu_cache,
                          fp8=args.fp8)


def _check_spread_copies(args, gpus_per_copy: int, nodes: int) -> None:
    """--copies-over-nodes: every copy fits on one node, and there are copies on more than one node."""
    have = _gpus_on_node()
    if not args.replicas or args.replicas < 2:
        raise _UsageError("--copies-over-nodes needs at least 2 copies: give --replicas, or --gpus for each node")
    if args.speculative or args.cpu_cache is not None:
        raise _UsageError("--speculative and --cpu-cache work for copies on one node; leave them out, or use --nodes 1")
    if have and gpus_per_copy > have:
        raise _UsageError(f"one copy uses {gpus_per_copy} GPUs, but a node has {have}: leave out --copies-over-nodes "
                          "to split one copy over the nodes")
    if have and args.replicas * gpus_per_copy > have * nodes:
        raise _UsageError(f"{args.replicas} copies of {gpus_per_copy} GPU each need {args.replicas * gpus_per_copy} GPUs; "
                          f"{nodes} nodes have {have * nodes}")


def _check_replicas(replicas: int, gpus_per_copy: int, nodes: int) -> None:
    """vLLM runs replicas as data parallel copies on one node: they must fit on its GPUs."""
    if replicas and replicas > 1:
        if nodes > 1:
            raise _UsageError("replicas with vLLM run on one node unless you add --copies-over-nodes (one address for all), "
                              "or use Ray Serve")
        have = _gpus_on_node()
        if have and replicas * gpus_per_copy > have:
            raise _UsageError(f"{replicas} replicas of {gpus_per_copy} GPU each need {replicas * gpus_per_copy} GPUs; this node has {have}")


def _use_gpus(args) -> None:
    """--gpus N: turn the GPUs to use on each node into copies of the model (args.replicas) and GPUs per copy (args.tp)."""
    if args.gpus < 0:
        raise _UsageError("--gpus is 1 or more")
    if not args.gpus:
        per_copy = args.tp or 1          # vLLM on one node, nothing asked: a copy on every free GPU of the node, which the job holds anyway
        have = _gpus_on_node() if os.environ.get("SLURM_GPUS_ON_NODE") else 0
        if args.engine == "vllm" and args.nodes == 1 and not args.replicas and have >= 2 * per_copy:
            args.replicas = have // per_copy
        elif _spreads(args) and not args.replicas and have >= per_copy:
            args.replicas = have // per_copy * args.nodes      # copies on every GPU of every node
        return
    if args.replicas:
        raise _UsageError("give --gpus or --replicas, not both: --gpus works out the copies")
    if args.engine == "auto":
        raise _UsageError("--engine auto chooses the GPUs itself; leave out --gpus, or choose an engine")
    have = _gpus_on_node() if os.environ.get("SLURM_GPUS_ON_NODE") else 0
    if have and args.gpus > have:
        raise _UsageError(f"--gpus {args.gpus}: this node has {have}")
    if args.engine == "transformers" or (args.nodes > 1 and args.engine == "vllm" and not _spreads(args)):
        if args.tp and args.tp != args.gpus:              # one copy, on all of them
            raise _UsageError("here one copy of the model uses all the GPUs; leave out --tensor-parallel")
        args.tp = args.gpus
        return
    per_copy = args.tp or 1
    if args.gpus % per_copy:
        raise _UsageError(f"{args.gpus} GPUs cannot be shared out as {per_copy} per copy")
    over_nodes = args.engine == "ray" or _spreads(args)
    args.tp, args.replicas = per_copy, args.gpus // per_copy * (args.nodes if over_nodes else 1)


def _spreads(args) -> bool:
    """True for vLLM copies on several nodes behind one address (--copies-over-nodes)."""
    return bool(getattr(args, "spread", False)) and args.engine == "vllm" and args.nodes > 1


def _run_plain_server(args, model, adapter, port) -> int:
    """The transformers engine: one plain copy of the model in this process, one answer at a time."""
    if args.replicas and args.replicas > 1:
        raise _UsageError("the transformers engine runs one replica; Ray Serve runs the same model as several replicas (--engine ray)")
    if args.tp and args.tp > 0:                      # GPUs for the one copy: the first N this job was given
        have = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()] or [str(i) for i in range(_gpus_on_node() or args.tp)]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(have[:args.tp])
    print(f"loading {model}" + (f" with adapter {adapter}" if adapter else "") + " ...", flush=True)
    host = ModelHost(model, adapter, args.dtype, args.four_bit, args.trust, max_len=args.max_len)
    info = {"model": os.path.basename(model.rstrip("/")), "adapter": adapter_label(adapter),
            "host": socket.gethostname(), "modalities": ["text"] + list(getattr(host, "media", []))}
    srv = serve(host, info, port, args.cap)
    print(f"=== serving on {socket.gethostname()}:{port} ===", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _serve(args) -> int:
    _use_gpus(args)
    model, adapter = _model_and_adapter(args)
    port = args.port or port_for_job(os.environ.get("SLURM_JOB_ID", 0))
    engine, tp, nodes = args.engine, args.tp, args.nodes
    if engine == "auto":
        from . import serve_pick
        choice = serve_pick.pick_for(model, adapter, args.context_len, args.users)
        print(serve_pick.render(choice, os.path.basename(model.rstrip("/"))), flush=True)
        engine, tp, nodes = choice["engine"], choice["tensor_parallel"], max(nodes, choice["nodes"])
        args.max_len = args.max_len or args.context_len
    if args.engine != "vllm" and (args.speculative or args.cpu_cache is not None or args.fp8):
        raise _UsageError("--speculative, --cpu-cache and --fp8 need --engine vllm")
    if args.fp8 and args.four_bit:
        raise _UsageError("choose --fp8 or --4bit, not both")
    if getattr(args, "spread", False) and engine != "vllm":
        raise _UsageError("--copies-over-nodes is for --engine vllm (Ray Serve spreads its copies over the nodes already)")
    if args.speculative == "mtp":
        from .serve_vllm import has_mtp
        if not has_mtp(model):
            raise _UsageError("this model has no multi-token prediction layers: use --speculative ngram")
    if engine == "vllm":
        from .serve_vllm import model_problem
        problem = model_problem(model)
        if problem:
            raise _UsageError(problem + ("; it cannot be shared with API keys. You can chat with it yourself with --engine ray" if SHARE_AS else "; use --engine ray"))
        _check_gpu_split(model, tp, nodes, bool(getattr(args, "spread", False)))
    if engine == "ray":
        return _run_ray(args, model, adapter, port, tp)
    if engine == "vllm":
        return _run_vllm(args, model, adapter, port, tp, nodes)
    return _run_plain_server(args, model, adapter, port)


def main(argv: Optional[list[str]] = None) -> int:
    global SHARE_AS
    args = _build_parser().parse_args(argv)
    try:
        SHARE_AS = share.check_name(args.share, "--share") if args.share else ""
        args.engine = args.engine or ("vllm" if SHARE_AS else "ray")
        if SHARE_AS and args.engine != "vllm":
            raise _UsageError("a model shared with API keys runs on vLLM; use --engine vllm")
        return _serve(args)
    except (_UsageError, share.ShareError) as e:
        print(f"error: {e}")
        return 1


if __name__ == "__main__":
    # The engines import this file by its name; run that copy too, or the settings made here (the shared name) stay unknown to them.
    from bhaskera.launcher.serve import main as run_main
    sys.exit(run_main())
