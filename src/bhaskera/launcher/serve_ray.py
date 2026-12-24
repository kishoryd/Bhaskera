"""Serve a model through Ray Serve: one copy of the model per GPU, questions spread over the copies, several answered at the same time.

    ./submit.sh serve --run <run id> --engine ray [--replicas 2]
    python -m bhaskera.launcher.serve --run <run id> --engine ray --replicas 2          # directly, on a GPU node

``serve.py`` starts this when ``--engine ray`` is given. Ray Serve (part of the Ray ExaAI already uses) starts ``--replicas`` copies of the
chat model, each on its own GPU (default: every GPU of every node of the job's Ray cluster), and routes each question to a free copy. The ExaAI chat server stays in front,
so the dashboard's chat window, the tuned / base / both choice, the access checks and image / video / audio input work as with the default
engine; each copy answers one question at a time, so N copies answer N questions at once. (vLLM batches many questions on one GPU and is faster
for text; Ray Serve keeps every feature of the default engine and scales over GPUs and, with ``RAY_ADDRESS``, over the nodes of a Ray cluster.)
Ray's own HTTP proxy is not started: the only way in is the ExaAI chat server, which answers its user only.
"""
from __future__ import annotations

import os
import socket
import sys
from typing import Iterator, Optional

TEST_MODEL = "__echo__"            # a model name the tests use: a host that answers without loading anything


class _EchoHost:
    """Stands in for ModelHost in tests: answers with the question, word by word."""
    media: list = []
    has_adapter = True

    def generate(self, req: dict) -> Iterator[str]:
        last = req["messages"][-1]["content"]
        text = last if isinstance(last, str) else " ".join(p.get("text", "") for p in last if p.get("type") == "text")
        who = "tuned" if req["use_adapter"] else "base"
        for word in f"{who}: {text}".split(" "):
            yield word + " "


def _make_host(model: str, adapter: Optional[str], dtype: str, four_bit: bool, trust: bool, max_len: int = 0):
    if model == TEST_MODEL:
        return _EchoHost()
    from .serve import ModelHost
    return ModelHost(model, adapter, dtype, four_bit, trust, max_len=max_len)


def build_deployment(replicas: int, gpus_per_replica: float):
    """The Ray Serve deployment: ``replicas`` copies, each holding its own model on its GPU(s)."""
    from ray import serve

    @serve.deployment(num_replicas=replicas, ray_actor_options={"num_gpus": gpus_per_replica}, max_ongoing_requests=1)
    class Chat:
        def __init__(self, model, adapter, dtype, four_bit, trust, max_len=0):
            self.host = _make_host(model, adapter, dtype, four_bit, trust, max_len)

        def generate(self, req: dict):
            yield from self.host.generate(req)             # a streaming method: pieces reach the caller as they are produced

        def info(self) -> dict:
            return {"media": list(getattr(self.host, "media", []))}

    return Chat


class RayHost:
    """The part of ``ModelHost`` the chat server needs, answered by the Ray Serve copies."""

    def __init__(self, handle, media: list[str], has_adapter: bool):
        self.handle, self.media, self.has_adapter = handle, media, has_adapter

    def generate(self, req: dict) -> Iterator[str]:
        stream = self.handle.options(stream=True).generate.remote(req)
        for piece in stream:
            yield piece

    def replicas(self) -> dict:
        """How many model copies are in each state, from Ray Serve: {"RUNNING": 4, "STARTING": 1}."""
        from ray import serve
        app = serve.status().applications.get("exaai-chat")
        out: dict = {}
        for dep in (app.deployments.values() if app else []):
            for state, n in (dep.replica_states or {}).items():
                key = getattr(state, "value", str(state))
                out[key] = out.get(key, 0) + n
        return out


def run(model: str, adapter: Optional[str], port: int, *, replicas: int = 0, gpus_per_replica: float = 1.0, dtype: str = "bfloat16",
        four_bit: bool = False, trust_remote_code: bool = False, cap: Optional[int] = None, max_len: int = 0) -> int:
    import ray
    from ray import serve
    from . import serve as serve_mod
    address = os.environ.get("RAY_ADDRESS")
    ray.init(address=address, ignore_reinit_error=True, include_dashboard=False, logging_level="WARNING")
    gpus = int(ray.cluster_resources().get("GPU", 0))              # every GPU of every node of the job's Ray cluster
    if model == TEST_MODEL:
        gpus_per_replica = 0
    replicas = replicas or max(1, int(gpus / gpus_per_replica) if gpus_per_replica else 1)
    if gpus_per_replica and gpus and replicas * gpus_per_replica > gpus:
        print(f"error: {replicas} copies need {replicas * gpus_per_replica:g} GPUs but the Ray cluster has {gpus}; use --replicas {int(gpus / gpus_per_replica)} or fewer")
        ray.shutdown()
        return 1
    print(f"starting Ray Serve: {replicas} cop{'y' if replicas == 1 else 'ies'} of {os.path.basename(model.rstrip('/'))}, {gpus_per_replica:g} GPU each", flush=True)
    serve.start(proxy_location="Disabled")
    chat = build_deployment(replicas, gpus_per_replica)
    handle = serve.run(chat.bind(model, adapter, dtype, four_bit, trust_remote_code, max_len), name="exaai-chat", route_prefix=None, blocking=False)
    media = handle.info.remote().result(timeout_s=1800)["media"]       # waits until a copy has loaded its model
    host = RayHost(handle, media, bool(adapter) or model == TEST_MODEL)
    info = {"model": os.path.basename(model.rstrip("/")), "adapter": serve_mod.adapter_label(adapter), "host": socket.gethostname(),
            "modalities": ["text"] + media, "engine": "ray", "replicas": replicas, "copies": replicas}
    srv = serve_mod.serve(host, info, port, cap)
    import signal
    import threading
    main_thread = threading.current_thread() is threading.main_thread()      # tests run this in a thread: no signal handler, no hard exit there

    def on_term(*_):                                   # scancel / the end of the job: stop the same way as Ctrl-C, so the copies are shut down in order
        raise KeyboardInterrupt
    if main_thread:
        signal.signal(signal.SIGTERM, on_term)
    print(f"=== serving on {socket.gethostname()}:{port} (Ray Serve, {replicas} cop{'y' if replicas == 1 else 'ies'}) ===", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            srv.server_close()
            serve.shutdown()
            ray.shutdown()
        except BaseException:
            pass
        # Ray's C++ threads can abort the process while Python tears down its modules ("Aborted (core dumped)" after a clean stop):
        # everything is shut down by now, so leave without running the interpreter's exit handlers.
        sys.stdout.flush()
        sys.stderr.flush()
        if main_thread and os.environ.get("BHASKERA_RAY_HARD_EXIT", "1") != "0":
            os._exit(0)
    return 0
