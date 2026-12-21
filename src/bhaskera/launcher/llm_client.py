"""A small client for OpenAI-style chat endpoints: the ExaAI chat server (``./submit.sh serve``), vLLM, or any compatible server.

    chat("http://localhost:8000", [{"role": "user", "content": "Hi"}], max_tokens=64, use_adapter=False)

Only the standard library is used. ``use_adapter`` is the ExaAI chat server's switch between the tuned model and the base
(other servers ignore the extra field). The ExaAI server listens on 127.0.0.1 of its node and answers only the user who started it,
so a client elsewhere reaches it through an ssh tunnel (``ssh -L 8000:localhost:8000 <node>``) and a ``http://localhost:8000`` URL.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Optional


class ClientError(Exception):
    """A request that failed, in words."""


def chat(url: str, messages: list[dict], *, model: str = "", max_tokens: int = 512, temperature: float = 0.0, top_p: float = 1.0,
         use_adapter: Optional[bool] = None, api_key: str = "", timeout: float = 300, retries: int = 2, extra: Optional[dict] = None) -> str:
    """One answer from the endpoint at ``url`` (the part before /v1/chat/completions)."""
    body: dict = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
    if model:
        body["model"] = model
    if use_adapter is not None:
        body["use_adapter"] = use_adapter
    body.update(extra or {})
    endpoint = url.rstrip("/") + ("/chat/completions" if url.rstrip("/").endswith("/v1") else "/v1/chat/completions")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(endpoint, data=json.dumps(body).encode(), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = json.loads(r.read())
            return payload["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = json.loads(e.read()).get("error", "")
            except Exception:
                pass
            if e.code < 500:
                raise ClientError(f"{endpoint}: {e.code} {detail or e.reason}")
            last = ClientError(f"{endpoint}: {e.code} {detail or e.reason}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = ClientError(f"cannot reach {endpoint}: {getattr(e, 'reason', e)} (is the server running, and the ssh tunnel open?)")
        except (KeyError, IndexError, ValueError) as e:
            raise ClientError(f"{endpoint} answered in an unexpected shape ({e})")
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    raise last or ClientError("request failed")


def health(url: str, timeout: float = 5) -> dict:
    """The ExaAI server's /health (empty dict when the server has none)."""
    base = url.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return {}
