"""Serve a model through vLLM: many people at once, faster answers (continuous batching), the same chat API and dashboard window.

    ./submit.sh serve --run <run id> --engine vllm                    # the base model with its LoRA adapter
    ./submit.sh serve --model <merged folder> --engine vllm            # a model exported with `bhaskera.launcher.export merge`
    python -m bhaskera.launcher.serve --run <run id> --engine vllm --tensor-parallel 2      # directly, on a GPU node

``serve.py`` starts this when ``--engine vllm`` is given. vLLM runs as its own OpenAI-style server on a private port of the node; this
module puts the ExaAI chat server in front of it, so the dashboard's chat window, the "tuned / base / both" choice, the peer checks and
the answer limits work exactly as with the default engine:

* with an adapter, vLLM serves the base model and the adapter as two names (``base`` and ``tuned``) and ``use_adapter`` picks one;
* answers stream; several requests run at the same time (the default engine answers one at a time);
* pictures, video and audio are passed to vLLM as data URLs (``image_url``, ``video_url``, ``audio_url``) for the models vLLM reads them with
  (Qwen2.5-VL, Qwen3-VL, Qwen2.5-Omni and others); the server is told how many files a question may carry.

vLLM is not part of the ExaAI environment (it brings its own PyTorch). ``slurm/install-vllm.sh`` installs it next to it; this module
looks for it in ``$BHASKERA_VLLM_PYTHON``, ``$BHASKERA_VLLM_HOME/bin/python`` or ``$BHASKERA_HOME/vllm/bin/python`` and says how to install
it when it is missing.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator, Optional

from . import asker

THINKING_ROOM = 8192            # tokens the model may think for in the dashboard's chat, on top of the answer's own limit
BASE_NAME = "base"
TUNED_NAME = "tuned"
AUTO_LEN = -1                   # max_model_len for "as long as the GPU memory holds" (vLLM: --max-model-len auto)


class VllmError(Exception):
    """A problem the user can fix, in words."""


def vllm_python(env: Optional[dict] = None) -> Optional[str]:
    """The Python of the vLLM environment, or None when there is none."""
    env = os.environ if env is None else env
    candidates = [env.get("BHASKERA_VLLM_PYTHON"),
                  f"{env['BHASKERA_VLLM_HOME']}/bin/python" if env.get("BHASKERA_VLLM_HOME") else None,
                  f"{env['BHASKERA_HOME']}/vllm/bin/python" if env.get("BHASKERA_HOME") else None]
    for c in candidates:
        if c and os.access(c, os.X_OK):
            return c
    return None


def available(env: Optional[dict] = None) -> bool:
    return vllm_python(env) is not None


def model_problem(model: str, env: Optional[dict] = None) -> Optional[str]:
    """A sentence when the installed vLLM cannot run this model, else None (also when that cannot be told). Reads files only: importing vLLM takes a minute.
    vLLM runs the models in its own list, and others through transformers when their code allows it (``_supports_attention_backend``)."""
    python = vllm_python(env)
    try:
        config = json.loads((Path(model) / "config.json").read_text())
        arch = config["architectures"][0]
        packages = next(iter((Path(python).parent.parent / "lib").glob("python3*/site-packages")))
        listed = (packages / "vllm/model_executor/models/registry.py").read_text()
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration):
        return None
    names = [arch]
    if config.get("thinker_config"):                      # Omni models: newer vLLM lists only the part that writes the answer
        names.append(arch.removesuffix("Model") + "ThinkerForConditionalGeneration")
    if any(f'"{name}"' in listed for name in names):
        return None
    says = f"the installed vLLM does not support this model ({arch})"
    own = (config.get("auto_map") or {}).get("AutoModel")
    try:
        if own:
            module, cls = str(own).split("--")[-1].rsplit(".", 1)
            return None if _allows_vllm((Path(model) / f"{module}.py").read_text(), cls) else says
        return None if f'"{arch}"' in (packages / "transformers/models/auto/modeling_auto.py").read_text() else says
    except (OSError, ValueError, SyntaxError):
        return None


def _allows_vllm(code: str, cls: str) -> bool:
    """False only when the class and all its parents in this file leave ``_supports_attention_backend`` off, up to transformers' PreTrainedModel."""
    import ast
    classes = {n.name: n for n in ast.parse(code).body if isinstance(n, ast.ClassDef)}
    while cls != "PreTrainedModel":
        node = classes.get(cls)
        if node is None or not node.bases or not isinstance(node.bases[0], ast.Name):
            return True                                   # its parent is elsewhere: cannot tell
        for line in node.body:
            if isinstance(line, ast.Assign) and getattr(line.targets[0], "id", "") == "_supports_attention_backend":
                return bool(getattr(line.value, "value", True))
        cls = node.bases[0].id
    return False


def fits_context_itself(env: Optional[dict] = None) -> bool:
    """Whether the installed vLLM takes ``--max-model-len auto``: the longest context that fits the GPU memory, instead of the model's own limit,
    which can be far more than the memory holds (then vLLM refuses to start). Read from its files; False when they cannot be read."""
    try:
        args = next(iter((Path(vllm_python(env)).parent.parent / "lib").glob("python3*/site-packages/vllm/engine/arg_utils.py")))
        return "human_readable_int_or_auto" in args.read_text()
    except (OSError, TypeError, StopIteration):
        return False


def knows_reasoning_parser(name: str, env: Optional[dict] = None) -> bool:
    """Whether the installed vLLM has this thinking parser. Read from its files; True when they cannot be read, so that vLLM decides."""
    try:
        folder = next(iter((Path(vllm_python(env)).parent.parent / "lib").glob("python3*/site-packages/vllm/reasoning")))
        return any(f'"{name}"' in f.read_text() for f in folder.glob("*.py"))
    except (OSError, TypeError, StopIteration):
        return True


def pick_reasoning_parser(model: str, asked: str = "auto", env: Optional[dict] = None) -> Optional[str]:
    """The parser that keeps the model's thinking apart from its answer, or None. Raises VllmError for a name this vLLM does not have."""
    from . import openai_api
    if asked == "none":
        return None
    name = openai_api.reasoning_parser(model) if asked == "auto" else asked
    if name and not knows_reasoning_parser(name, env):
        if asked == "auto":
            return None
        raise VllmError(f"the installed vLLM has no thinking parser named {name}")
    return name


def cpu_cache_gib(asked: Optional[int], replicas: int = 0, meminfo: str = "/proc/meminfo", shm: str = "/dev/shm") -> int:
    """GiB of CPU memory for one copy of the model. 0 asks for a quarter of the node's memory, shared among the copies; None is off.
    vLLM keeps it in /dev/shm, where another server on the node may have taken its part already."""
    if asked is None:
        return 0
    if asked < 0:
        raise VllmError("--cpu-cache is a size in GiB")
    copies = max(1, replicas)
    try:
        room = int(shutil.disk_usage(shm).free * 0.9) // copies >> 30
    except OSError:
        room = 0
    if asked:
        if asked > room:
            raise VllmError(f"--cpu-cache {asked} does not fit: {shm} on this node has room for {room} GiB for each copy of the model")
        return asked
    try:
        total = next(int(line.split()[1]) for line in Path(meminfo).read_text().splitlines() if line.startswith("MemTotal:")) >> 20
    except (OSError, ValueError, StopIteration):
        raise VllmError("cannot read this node's memory; give --cpu-cache a size in GiB")
    size = min(total // 4 // copies, room)
    if size < 1:
        raise VllmError(f"no room for a cache in CPU memory: {shm} on this node is full. Start without it.")
    return size


def install_hint() -> str:
    return ("vLLM is not installed for ExaAI. On a login node with internet run slurm/install-vllm.sh (it creates $BHASKERA_HOME/vllm, "
            "or set BHASKERA_VLLM_HOME), or point BHASKERA_VLLM_PYTHON at a Python that has vllm. Without it, use --engine transformers.")


def adapter_rank(adapter: str) -> int:
    try:
        return int(json.loads((Path(adapter) / "adapter_config.json").read_text()).get("r") or 16)
    except (OSError, ValueError):
        return 16


def adapter_mismatch(model: str, adapter: Optional[str]) -> Optional[str]:
    """A sentence when the LoRA adapter was not trained for this model (its input width differs from the model's hidden size), else None. vLLM does not check
    this (it answers with a garbled adapter), so it is checked before anything is started."""
    if not adapter:
        return None
    try:
        import struct
        cfg = json.loads((Path(model) / "config.json").read_text())
        hidden = int((cfg.get("text_config") or cfg).get("hidden_size") or 0)
        with open(Path(adapter) / "adapter_model.safetensors", "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    except (OSError, ValueError, KeyError, struct.error):
        return None                                   # not a layout this check knows: let the engine decide
    for name, meta in header.items():
        if "lora_A" in name and any(k in name for k in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")) and hidden and meta["shape"][1] != hidden:
            return (f"the adapter {Path(adapter).name} does not fit the model {Path(model.rstrip('/')).name}: it was trained for a model of width {meta['shape'][1]} "
                    f"({name}), this one is {hidden} wide. Use the adapter that was trained on this base model.")
    return None


_MIME = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "gif": "gif", "webp": "webp", "bmp": "bmp", "mp4": "mp4", "webm": "webm", "avi": "x-msvideo",
         "wav": "wav", "flac": "flac", "mp3": "mpeg", "ogg": "ogg"}


SPECULATIVE = ("ngram", "mtp")


def speculative_config(method) -> dict:
    """ngram guesses the next words from the conversation itself; mtp uses the extra prediction layers some models ship
    (see ``has_mtp``). Neither needs a second model."""
    method = "ngram" if method is True else method
    if method == "ngram":
        return {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}
    if method == "mtp":
        return {"method": "mtp", "num_speculative_tokens": 2}
    raise VllmError(f"speculative decoding is one of {', '.join(SPECULATIVE)}, not {method}")


def has_mtp(model: str) -> bool:
    """True when the model ships multi-token prediction layers (Qwen3.5 and later, DeepSeek V3, GLM 4.5 and others)."""
    try:
        cfg = json.loads((Path(model) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    for c in (cfg, cfg.get("text_config") or {}):
        if any(int(c.get(k) or 0) > 0 for k in ("mtp_num_hidden_layers", "num_nextn_predict_layers", "num_mtp_modules")):
            return True
    return False


# Model types vLLM runs through its Transformers backend with the model's own code, where that code cannot be compiled
# (Sarvam-30B calls a deprecated transformers helper that warns, and torch.compile stops at the warning). They run eagerly.
EAGER = ("sarvam_moe",)


def needs_eager(model: str) -> bool:
    """True when the model's own code breaks vLLM's torch.compile, so the server must start with --enforce-eager."""
    try:
        cfg = json.loads((Path(model) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return cfg.get("model_type") in EAGER


def model_media(model: str, trust_remote_code: bool = False) -> list[str]:
    """What files a model folder reads, from its config: image and video for a vision tower, audio for an audio tower."""
    try:
        from transformers import AutoConfig
        from bhaskera.models.multimodal import config_modalities
        have = config_modalities(AutoConfig.from_pretrained(model, trust_remote_code=trust_remote_code))
    except Exception:
        have = _modalities_from_file(model)        # a model type this transformers does not know, but vLLM may (Qwen4)
    return (["image", "video"] if "vision" in have else []) + (["audio"] if "audio" in have else [])


def _modalities_from_file(model: str) -> list[str]:
    """The encoders config.json lists, read as plain JSON: "vision" and/or "audio"."""
    try:
        config = json.loads((Path(model) / "config.json").read_text())
    except (OSError, ValueError):
        return []
    root = config.get("thinker_config") or config
    if not isinstance(root, dict):
        return []
    return [name for name, key in (("vision", "vision_config"), ("audio", "audio_config")) if root.get(key)]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


YARN_MAX_FACTOR = 4.0   # how far models publish YaRN stretching (Qwen: 4x); further than that answers get worse


def own_length(config: dict) -> tuple[int, float]:
    """(trained context length, rope theta) of a text model's config; (0, 0) when it is already stretched or not plain RoPE."""
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if config.get("text_config") or rope.get("rope_type", rope.get("type", "default")) != "default":
        return 0, 0.0
    theta = config.get("rope_theta") or rope.get("rope_theta") or 0
    return int(config.get("max_position_embeddings") or 0), float(theta)


def stretch_overrides(model: str, max_model_len: int) -> Optional[dict]:
    """vLLM ``--hf-overrides`` that stretch a model to ``max_model_len`` with YaRN when that is longer than it was trained for, else None.
    vLLM's YaRN takes max_position_embeddings as already stretched, so both are set."""
    try:
        native, theta = own_length(json.loads((Path(model) / "config.json").read_text()))
    except (OSError, ValueError, AttributeError):
        return None
    if not native or not theta or max_model_len <= native:
        return None
    factor = round(max_model_len / native, 3)
    if factor > YARN_MAX_FACTOR:
        raise VllmError(f"--max-model-len {max_model_len} is more than {YARN_MAX_FACTOR:g} times what this model was trained for "
                        f"({native}): choose at most {int(native * YARN_MAX_FACTOR)}")
    rope = {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": native, "rope_theta": theta}
    return {"rope_parameters": rope, "max_position_embeddings": max_model_len}


def rope_rename_overrides(model: str) -> Optional[dict]:
    """vLLM ``--hf-overrides`` for a checkpoint that names its rope "deepseek_yarn" (Sarvam-105B), else None. vLLM runs such
    models with transformers' DeepSeek-V3 code, which knows the same rope only as "yarn" (KeyError 'deepseek_yarn' otherwise)."""
    try:
        rope = json.loads((Path(model) / "config.json").read_text()).get("rope_parameters") or {}
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type")) != "deepseek_yarn":
        return None
    return {"rope_parameters": {**rope, "rope_type": "yarn", "type": "yarn"}}


def config_overrides(model: str, max_model_len: int) -> Optional[dict]:
    """The config changes vLLM needs for this model and length, or None: YaRN past the trained length, or a rope renamed."""
    stretch = stretch_overrides(model, max_model_len) if max_model_len > 0 else None
    return stretch or rope_rename_overrides(model)


def copies_over_nodes(replicas: int, nodes: int) -> list[str]:
    """vLLM options for copies on several nodes behind one address: vLLM's Ray backend places them over the Ray cluster
    the job started, so only this node runs vLLM. This node holds its share of the copies; Ray places the others."""
    per_node = -(-replicas // nodes)
    return ["--data-parallel-size-local", str(per_node), "--data-parallel-backend", "ray"]


def build_command(python: str, model: str, adapter: Optional[str], port: int, *, tensor_parallel: int = 1, max_model_len: int = 0,
                  dtype: str = "bfloat16", gpu_memory: float = 0.90, trust_remote_code: bool = False, extra: Optional[list] = None,
                  pipeline_parallel: int = 1, media: Optional[list] = None, four_bit: bool = False, replicas: int = 0,
                  reasoning_parser: Optional[str] = None, speculative=False, cpu_cache: int = 0, fp8: bool = False,
                  copies_nodes: int = 1) -> list[str]:
    """The vLLM server command: the base model under the name ``base`` and, with an adapter, the adapter as ``tuned``."""
    if tensor_parallel < 1:
        raise VllmError("--tensor-parallel must be at least 1")
    if (pipeline_parallel > 1 or copies_nodes > 1) and (speculative or cpu_cache):
        raise VllmError("--speculative and --cpu-cache work for a model on one node; leave them out, or use --nodes 1")
    cmd = [python, "-m", "vllm.entrypoints.cli.main", "serve", model, "--served-model-name", BASE_NAME,
           "--host", "127.0.0.1", "--port", str(port), "--dtype", dtype, "--tensor-parallel-size", str(tensor_parallel),
           "--gpu-memory-utilization", str(gpu_memory)]
    if pipeline_parallel > 1:                      # several nodes: pipeline stages across nodes, over the Ray cluster the job started
        cmd += ["--pipeline-parallel-size", str(pipeline_parallel), "--distributed-executor-backend", "ray"]
    if max_model_len:
        cmd += ["--max-model-len", "auto" if max_model_len == AUTO_LEN else str(max_model_len)]
    overrides = None if "--hf-overrides" in (extra or []) else config_overrides(model, max_model_len)
    if overrides:                                  # YaRN for long documents, or a rope name vLLM's model code does not know
        cmd += ["--hf-overrides", json.dumps(overrides)]
    if four_bit:                                   # 4-bit weights loaded with bitsandbytes, as the other engines do
        cmd += ["--quantization", "bitsandbytes"]
    if replicas and replicas > 1:                  # data parallel copies of the model on this node
        cmd += ["--data-parallel-size", str(replicas)]
    if replicas and replicas > 1 and copies_nodes > 1:
        cmd += copies_over_nodes(replicas, copies_nodes)
    if adapter:
        cmd += ["--enable-lora", "--lora-modules", f"{TUNED_NAME}={adapter}", "--max-lora-rank", str(max(8, adapter_rank(adapter)))]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if needs_eager(model):
        cmd.append("--enforce-eager")
    if reasoning_parser:
        cmd += ["--reasoning-parser", reasoning_parser]
    if fp8 and four_bit:
        raise VllmError("choose 8-bit or 4-bit weights, not both")
    if fp8:                                        # 8-bit weights, made while loading: half the memory of bf16, about the same answers
        cmd += ["--quantization", "fp8"]
    if speculative:
        cmd += ["--speculative-config", json.dumps(speculative_config(speculative))]
    if cpu_cache:
        cmd += ["--kv-offloading-size", str(cpu_cache)]
    if media:                                      # files per question: as the chat window allows (serve.MAX_MEDIA_ITEMS in all)
        limits = {"image": 4, "video": 1, "audio": 1}
        cmd += ["--limit-mm-per-prompt", json.dumps({k: limits[k] for k in media if k in limits})]
    return cmd + list(extra or [])


class Thought(str):
    """A piece of the model's thinking. The other pieces are the answer."""


class VllmHost:
    """The part of ``ModelHost`` the chat server needs, answered by a vLLM server: ``generate(req)`` yields the pieces of one answer."""

    def __init__(self, backend: str, has_adapter: bool, opener: Callable = urllib.request.urlopen, timeout: float = 600,
                 media: Optional[list] = None):
        self.backend, self.has_adapter, self._open, self.timeout = backend.rstrip("/"), has_adapter, opener, timeout
        self.media: list[str] = list(media or [])     # image / video / audio: passed on as data URLs; empty: text only

    openai = False                                     # True in shared mode: requests from the gateway go to vLLM as they are (openai_api.py)
    tools = False
    key = ""                                           # vLLM's API key
    switch = "on-off"                                  # how the model's thinking is controlled (openai_api.thinking_switch)
    room = 0                                           # tokens for thinking, when it is kept apart from the answer

    def ask(self, request: dict, for_whom=None):
        """(connection, response) of vLLM's own chat API. The caller closes the connection. Raises asker.Gone when ``for_whom``, the connection
        the question came on, is closed before the answer begins."""
        import http.client
        host, _, port = self.backend.split("://", 1)[1].partition(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=self.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps({**request, "model": TUNED_NAME if self.has_adapter else BASE_NAME}),
                         self._headers())
            if for_whom is not None:
                asker.wait(conn, for_whom, self.timeout)
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}

    def alive(self) -> bool:
        """Whether vLLM runs. A slow answer is an answer: it may only be busy."""
        try:
            with self._open(self.backend + "/health", timeout=2):
                return True
        except OSError as e:
            return isinstance(getattr(e, "reason", e), TimeoutError)

    def load(self) -> dict:
        """What vLLM is doing now: requests ``running`` and ``waiting``, and the share of its ``cache`` in use."""
        import re
        try:
            with self._open(self.backend + "/metrics", timeout=2) as r:
                text = r.read().decode("utf-8", "replace")
        except OSError:
            return {}
        read = lambda name: [float(v) for v in re.findall(rf"^vllm:{name}(?:\{{.*\}})? ([\d.eE+-]+)$", text, re.M)]                  # one line per copy of the model
        running, waiting, cache = read("num_requests_running"), read("num_requests_waiting"), read("kv_cache_usage_perc")
        return {"running": int(sum(running)), "waiting": int(sum(waiting)), "cache": round(max(cache), 3)} if running and waiting and cache else {}

    def context(self) -> Optional[int]:
        """The longest question plus answer, in tokens."""
        try:
            with self._open(urllib.request.Request(self.backend + "/v1/models", headers=self._headers()), timeout=10) as r:
                return int(json.load(r)["data"][0]["max_model_len"])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return None

    def _content(self, content):
        """A message's content for vLLM: text as it is; files as OpenAI-style parts with data URLs (text only when the model reads no files)."""
        if isinstance(content, str):
            return content
        if not self.media:
            return " ".join(p["text"] for p in content if p["type"] == "text")
        import base64
        out = []
        for p in content:
            if p["type"] == "text":
                out.append({"type": "text", "text": p["text"]})
                continue
            ext = (p.get("ext") or "").lstrip(".").lower()
            mime = f"{p['type']}/{_MIME.get(ext, ext or 'octet-stream')}"
            url = f"data:{mime};base64," + base64.b64encode(p["bytes"]).decode()
            out.append({"type": f"{p['type']}_url", f"{p['type']}_url": {"url": url}})
        return out

    def body(self, req: dict) -> dict:
        tuned = bool(req["use_adapter"]) and self.has_adapter
        body = {"model": TUNED_NAME if tuned else BASE_NAME, "messages": [{"role": m["role"], "content": self._content(m["content"])} for m in req["messages"]],
                "max_tokens": req["max_tokens"], "temperature": req["temperature"], "top_p": req["top_p"], "stream": True,
                "stream_options": {"include_usage": True}}
        if "thinking" in req:
            from . import openai_api
            body["chat_template_kwargs"] = openai_api.thinking_options(bool(req["thinking"]), self.switch)
            if self._thinks(req):
                body["max_tokens"] += self.room
        return body

    def _thinks(self, req: dict) -> bool:
        return bool(req.get("thinking")) or self.switch != "on-off"

    def generate(self, req: dict) -> Iterator[str]:
        """The pieces of the answer. ``req["tokens"]`` is set to vLLM's own count at the end: a piece can hold several tokens."""
        data, left = json.dumps(self.body(req)).encode(), req["max_tokens"]
        http_req = urllib.request.Request(self.backend + "/v1/chat/completions", data=data, headers=self._headers(), method="POST")
        try:
            with self._open(http_req, timeout=self.timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    try:
                        chunk = json.loads(payload)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(str(chunk["error"])[:300])
                    if chunk.get("usage"):
                        req["tokens"] = chunk["usage"].get("completion_tokens")
                    choice = (chunk.get("choices") or [{}])[0]
                    if choice.get("finish_reason"):
                        req["finish"] = choice["finish_reason"]         # "length" when the answer was cut at max_tokens
                    delta = choice.get("delta") or {}
                    thought = delta.get("reasoning") or delta.get("reasoning_content")      # the second name is that of older vLLM
                    if thought:
                        yield Thought(thought)
                    if delta.get("content"):
                        yield delta["content"]
                        left -= 1
                        if not left and self.room and self._thinks(req):       # the unused thinking room is not for a longer answer
                            return
            # the stream ended without [DONE]: the engine failed part-way (its log says why); say so instead of returning an empty answer
            raise RuntimeError("the engine stopped before finishing the answer; see the chat server's log")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                answer = json.loads(e.read())
                detail = (answer.get("error") or answer).get("message", "")
            except Exception:
                pass
            raise RuntimeError(f"vLLM answered {e.code}: {detail or e.reason}"[:300])
        except (urllib.error.URLError, OSError) as e:
            raise RuntimeError(f"cannot reach vLLM: {getattr(e, 'reason', e)}")


def serve_while_alive(srv, proc, name: str, every: float = 2.0) -> int:
    """Answer requests until the server is stopped (0) or the engine behind it ends by itself (3), so a job never stays up with nothing behind it."""
    import threading
    done, died = threading.Event(), []

    def watch() -> None:
        while not done.wait(every):
            if proc.poll() is not None:
                died.append(proc.returncode)
                srv.shutdown()
                return
    threading.Thread(target=watch, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        done.set()
    if died:
        print(f"error: {name} stopped by itself (exit code {died[0]}); see its messages above", flush=True)
        return 3
    return 0


def wait_ready(backend: str, proc, timeout: float = 1800, sleep: Callable = time.sleep, clock: Callable = time.monotonic,
               opener: Callable = urllib.request.urlopen) -> None:
    """Wait until vLLM answers /health (loading a big model takes minutes). Raises VllmError if it exits first or never comes up."""
    end = clock() + timeout
    while clock() < end:
        if proc.poll() is not None:
            raise VllmError(f"vLLM stopped while loading (exit code {proc.returncode}); see its messages above")
        try:
            with opener(backend.rstrip("/") + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        sleep(3)
    raise VllmError(f"vLLM did not become ready within {int(timeout)} s")


def compiler_env(python: str, env: Optional[dict] = None, system_headers: Optional[bool] = None) -> dict:
    """The environment for the vLLM process. vLLM compiles small Triton kernels with gcc, which needs the C library's headers; some clusters
    have none on the compute nodes. ``install-vllm.sh`` keeps a copy of a login node's ``/usr/include`` in ``<vLLM folder>/c-include``: it is put on
    ``CPATH`` when this node has no ``/usr/include/stdlib.h`` of its own."""
    out = dict(os.environ if env is None else env)
    headers = Path(python).parent.parent / "c-include"          # not resolve(): a venv's python is a link to the base interpreter
    have = Path("/usr/include/stdlib.h").exists() if system_headers is None else system_headers
    if headers.is_dir() and not have:
        out["CPATH"] = str(headers) + (":" + out["CPATH"] if out.get("CPATH") else "")
    return out


def run(model: str, adapter: Optional[str], port: int, *, tensor_parallel: int = 1, pipeline_parallel: int = 1, max_model_len: int = 0, dtype: str = "bfloat16",
        gpu_memory: float = 0.90, trust_remote_code: bool = False, cap: Optional[int] = None, label: Optional[str] = None, four_bit: bool = False, replicas: int = 0,
        tool_parser: str = "auto", reasoning_parser: str = "auto", speculative=False, cpu_cache: Optional[int] = None,
        fp8: bool = False, env: Optional[dict] = None, spawn: Callable = subprocess.Popen, copies_nodes: int = 1) -> int:
    from . import openai_api
    from . import serve as serve_mod
    python = vllm_python(env)
    if not python:
        print(f"error: {install_hint()}")
        return 1
    backend_port = free_port()
    import shlex
    source = os.environ if env is None else env
    media = model_media(model, trust_remote_code)
    extra, parser = shlex.split(source.get("BHASKERA_VLLM_ARGS", "")), None
    if serve_mod.SHARE_AS:
        parser = openai_api.tool_parser(model) if tool_parser == "auto" else None if tool_parser == "none" else tool_parser
        extra = openai_api.server_options(cap or openai_api.MAX_ANSWER, parser) + extra
        print(f"tool calls: {parser or 'not supported by this model'}", flush=True)
    if not max_model_len and fits_context_itself(env):
        max_model_len = AUTO_LEN                    # no length chosen: as long as the memory holds, at most the model's own limit
    try:
        thinking = pick_reasoning_parser(model, reasoning_parser, env)
        cmd = build_command(python, model, adapter, backend_port, tensor_parallel=tensor_parallel, pipeline_parallel=pipeline_parallel, max_model_len=max_model_len, dtype=dtype,
                            gpu_memory=gpu_memory, trust_remote_code=trust_remote_code, extra=extra, media=media,
                            four_bit=four_bit, replicas=replicas, reasoning_parser=thinking, speculative=speculative,
                            cpu_cache=cpu_cache_gib(cpu_cache, replicas), fp8=fp8, copies_nodes=copies_nodes)
    except VllmError as e:
        print(f"error: {e}")
        return 1
    if thinking:
        print(f"thinking is kept apart from the answer: {thinking}", flush=True)
    print("starting vLLM: " + " ".join(cmd), flush=True)
    key = secrets.token_urlsafe(32)                                                # vLLM's own port answers nobody else on this node
    proc = spawn(cmd, env={**compiler_env(python, env), "VLLM_API_KEY": key}, start_new_session=True)       # its own process group: it and its worker processes stop together

    def stop_vllm() -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()

    def on_term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)                                         # a stopped chat server stops vLLM too, and frees the GPU
    try:
        wait_ready(f"http://127.0.0.1:{backend_port}", proc)
    except (VllmError, KeyboardInterrupt) as e:
        stop_vllm()
        print(f"error: {e}" if isinstance(e, VllmError) else "stopped while vLLM was loading")
        return 1
    host = VllmHost(f"http://127.0.0.1:{backend_port}", bool(adapter), media=media)
    info = {"model": os.path.basename(model.rstrip("/")), "adapter": serve_mod.adapter_label(adapter), "host": socket.gethostname(),
            "modalities": ["text"] + media, "engine": "vllm", "nodes": max(pipeline_parallel, copies_nodes), "copies": max(1, replicas), "thinking": bool(thinking)}
    host.key = key
    host.switch = openai_api.thinking_switch(model)
    if thinking:
        host.room = min(THINKING_ROOM, (host.context() or 0) // 2)
    info["context"] = host.context()          # the chat window and the request check use it: long documents up to this length
    if serve_mod.SHARE_AS:
        host.openai, host.tools = True, bool(parser)
    srv = serve_mod.serve(host, info, port, cap)
    print(f"=== serving on {socket.gethostname()}:{port} (vLLM) ===", flush=True)
    try:
        return serve_while_alive(srv, proc, "vLLM")
    finally:
        stop_vllm()
