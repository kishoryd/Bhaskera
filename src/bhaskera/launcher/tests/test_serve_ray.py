"""Ray Serve engine: copies of the model behind the ExaAI chat server (CPU, echo host; needs ray)."""
from __future__ import annotations

import http.client
import json
import threading
import time

import pytest

pytest.importorskip("ray")
pytest.importorskip("ray.serve")

from bhaskera.launcher import serve, serve_ray  # noqa: E402


def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    t = threading.Thread(target=lambda: serve_ray.run(serve_ray.TEST_MODEL, None, port, replicas=2), daemon=True)
    t.start()
    for _ in range(300):
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/health", headers={"Host": "localhost"})
            body = json.loads(c.getresponse().read())
            if body.get("status") == "ready":
                break
        except OSError:
            time.sleep(0.5)
    else:
        pytest.fail("the chat server did not come up")
    yield port, body
    from ray import serve as rs
    import ray
    rs.shutdown()
    ray.shutdown()


def ask(port, text, adapter=True, stream=False):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": text}], "use_adapter": adapter, "stream": stream}),
              {"Host": "localhost", "Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read().decode()
    if stream:
        return "".join(json.loads(line[6:])["choices"][0]["delta"].get("content", "") for line in raw.split("\n") if line.startswith("data: {"))
    return json.loads(raw)["choices"][0]["message"]["content"]


def test_health_and_answers_through_the_copies(server):
    port, health = server
    assert health["engine"] == "ray" and health["replicas"] == 2 and health["modalities"] == ["text"]
    assert ask(port, "hello there").strip() == "tuned: hello there"
    assert ask(port, "hello", adapter=False).strip() == "base: hello"
    assert ask(port, "stream me please", stream=True).strip() == "tuned: stream me please"


def test_several_questions_at_once(server):
    port, _ = server
    results = {}

    def go(i):
        results[i] = ask(port, f"question {i}").strip()
    threads = [threading.Thread(target=go, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert results == {i: f"tuned: question {i}" for i in range(6)}
