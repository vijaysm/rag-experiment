"""Any OpenAI-compatible Chat Completions endpoint, with tool calls; no SDK needed.

Works with vLLM, Ollama, Google AI Studio's OpenAI endpoint, and the ALCF
inference service (provider "alcf", see docs/ALCF_INFERENCE.md).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Sequence

from .backend import BackendError, ToolCall, ToolSpec, Turn

DEFAULT_URL = "http://localhost:8000/v1"

# ALCF inference service: https://docs.alcf.anl.gov/services/inference-endpoints/
ALCF_URL = "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1"
ALCF_MODEL = "google/gemma-4-31B-it"
ALCF_TOKEN_VAR = "ALCF_AI_TOKEN"

_RETRY = (429, 500, 502, 503, 504)


class ChatBackend:
    provider = "chat"

    def __init__(self, model: str = "default", base_url: str = DEFAULT_URL, api_key: str | None = None,
                 effort: str | None = None, max_tokens: int = 8000, temperature: float | None = None,
                 timeout: float = 600, retries: int = 4, post=None):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.effort, self.max_tokens, self.temperature = effort, max_tokens, temperature
        self.timeout, self.retries = timeout, retries
        self._post = post or self._http_post

    def _http_post(self, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(payload).encode()
        for attempt in range(self.retries):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                if e.code in _RETRY and attempt < self.retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                hint = ""
                if e.code in (401, 403) and "alcf.anl.gov" in self.base_url:
                    hint = f"; the {ALCF_TOKEN_VAR} token is missing, wrong or expired (see docs/ALCF_INFERENCE.md)"
                raise BackendError(f"{self.base_url} returned HTTP {e.code}: {body}{hint}") from e
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < self.retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise BackendError(f"cannot reach {self.base_url}: {e}") from e
        raise BackendError(f"cannot reach {self.base_url}")  # pragma: no cover

    def complete(self, system: str, messages: list[dict], tools: Sequence[ToolSpec] = ()) -> Turn:
        payload: dict = {"model": self.model, "max_tokens": self.max_tokens,
                         "messages": ([{"role": "system", "content": system}] if system else []) + _messages(messages)}
        if tools:
            payload["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                                  "parameters": t.parameters}} for t in tools]
        if self.effort:
            payload["reasoning_effort"] = self.effort
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        data = self._post(payload)
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError(f"unexpected response from {self.base_url}: {str(data)[:300]}") from exc
        raw_calls = [c for c in message.get("tool_calls") or [] if c.get("function")]
        calls = [ToolCall(c.get("id") or f"call_{i}", c["function"]["name"],
                          _arguments(c["function"].get("arguments") or "{}")) for i, c in enumerate(raw_calls)]
        text = message.get("content") or ""
        if choice.get("finish_reason") == "length" and not calls:
            raise BackendError(f"the model ran out of output tokens (max_tokens={self.max_tokens})")
        raw = {"role": "assistant", "content": text or None}
        if calls:
            raw["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": rc["function"].get("arguments") or "{}"}}
                                 for c, rc in zip(calls, raw_calls)]
        u = data.get("usage") or {}
        usage = {k: u[src] for k, src in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"))
                 if u.get(src) is not None}
        return Turn(text, calls, raw=raw, usage=usage, model=data.get("model") or self.model)


def alcf_backend(model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 **options) -> ChatBackend:
    """ChatBackend for the ALCF inference service; the token comes from ALCF_AI_TOKEN."""
    key = api_key or os.environ.get(ALCF_TOKEN_VAR)
    if not key:
        raise BackendError(
            f"the ALCF inference service needs an access token: export {ALCF_TOKEN_VAR}=<token> "
            "(get one with inference_auth_token.py, see docs/ALCF_INFERENCE.md)")
    backend = ChatBackend(model=model or ALCF_MODEL, base_url=base_url or ALCF_URL, api_key=key, **options)
    backend.provider = "alcf"
    return backend


def _arguments(text: str):
    """Parsed arguments; malformed JSON is passed through so the tool runner reports it to the model."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def _messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for message in messages:
        if message["role"] == "assistant":
            out.append(message["turn"].raw)
        elif message["role"] == "tool":
            out.extend({"role": "tool", "tool_call_id": r.call_id, "content": r.content}
                       for r in message["results"])
        else:
            out.append({"role": "user", "content": message["text"]})
    return out
