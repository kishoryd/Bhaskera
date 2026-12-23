"""The chat server started the way a job starts it (python -m ...serve --share), with a stand-in for vLLM: the gateway finds it and gets an answer."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from bhaskera.launcher import gateway, share

FAKE = '''#!{python}
import http.server, json, sys
if "--port" not in sys.argv: sys.exit(0)
class H(http.server.BaseHTTPRequestHandler):
    def say(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.say({{"object": "list", "data": [{{"id": "base", "max_model_len": 4096}}]}})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.say({{"id": "x", "object": "chat.completion", "model": "base", "choices": [{{"index": 0, "finish_reason": "stop", "message": {{"role": "assistant", "content": "hello"}}}}],
                  "usage": {{"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}}})
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''


@pytest.fixture
def server(tmp_path, monkeypatch):
    model = tmp_path / "Tiny"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "llama", "num_attention_heads": 4, "hidden_size": 32, "num_hidden_layers": 1}))
    fake = tmp_path / "vllm" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text(FAKE.format(python=sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("BHASKERA_SHARE_DIR", str(tmp_path / "share"))
    env = {**os.environ, "BHASKERA_VLLM_PYTHON": str(fake), "SLURM_JOB_ID": "77", "SLURM_GPUS_ON_NODE": "1"}
    log = open(tmp_path / "log", "w")
    p = subprocess.Popen([sys.executable, "-m", "bhaskera.launcher.serve", "--model", str(model), "--share", "team", "--port", str(share_port())], env=env,
                         stdout=log, stderr=subprocess.STDOUT)
    yield p, tmp_path / "log"
    p.send_signal(signal.SIGTERM)
    p.wait(20)


def share_port() -> int:
    from bhaskera.launcher.serve_vllm import free_port
    return free_port()


def test_the_gateway_finds_a_shared_vllm_server(server):
    p, log = server
    end = time.monotonic() + 45
    while not share.endpoints():
        assert p.poll() is None and time.monotonic() < end, log.read_text()
        time.sleep(0.3)
    e = share.endpoints()[0]
    assert (e["id"], e["share"], e["engine"], e["context"]) == ("77", "team", "vllm", 4096)
    pool = gateway.Pool(share.gateway_secret())
    pool._find = lambda: [{**r, "host": "127.0.0.1"} for r in share.endpoints()]
    pool.refresh()
    assert pool.names() == ["team"]
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", e["port"], timeout=20)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "team", "messages": [{"role": "user", "content": "hi"}]}),
              {"Content-Type": "application/json", share.GATEWAY_HEADER: share.gateway_secret()})
    r = c.getresponse()
    assert r.status == 200 and json.loads(r.read())["choices"][0]["message"]["content"] == "hello"
