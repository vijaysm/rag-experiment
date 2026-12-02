"""Claude through the Anthropic SDK (Messages API)."""

from __future__ import annotations

from typing import Sequence

from .backend import BackendError, ToolCall, ToolSpec, Turn, load_sdk

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_USAGE = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


class AnthropicBackend:
    provider = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "high", client=None, max_tokens: int = 16000):
        sdk = load_sdk("anthropic", required=client is None)
        self._api_error = sdk.APIError if sdk else ()
        self.client = client if client is not None else sdk.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def complete(self, system: str, messages: list[dict], tools: Sequence[ToolSpec] = ()) -> Turn:
        request = dict(
            model=self.model, max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=_messages(messages), output_config={"effort": self.effort},
            # A request the model declines is retried server-side on the provider's default substitutes.
            betas=[FALLBACK_BETA], fallbacks="default")
        if tools:
            request["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                                for t in tools]
        try:
            response = self.client.beta.messages.create(**request)
        except self._api_error as exc:
            raise BackendError(f"Anthropic API request failed: {exc}") from exc
        except TypeError as exc:
            if "authentication" not in str(exc):
                raise
            raise BackendError("no Anthropic credentials; set ANTHROPIC_API_KEY") from exc
        if response.stop_reason == "refusal":
            details = response.stop_details
            raise BackendError(f"the model declined the request (category: {getattr(details, 'category', None)}; "
                               f"{getattr(details, 'explanation', None) or 'no explanation'})")
        if response.stop_reason not in ("end_turn", "tool_use"):
            raise BackendError(f"the model stopped without a usable turn (stop_reason: {response.stop_reason})")
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"]
        usage = {k: v for k in _USAGE if (v := getattr(response.usage, k, None)) is not None}
        return Turn(text, calls, raw=response.content, usage=usage, model=response.model)


def _messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for message in messages:
        if message["role"] == "assistant":
            out.append({"role": "assistant", "content": message["turn"].raw})
        elif message["role"] == "tool":
            out.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content, "is_error": r.is_error}
                for r in message["results"]]})
        elif out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
            # Text after tool results belongs to the same user turn.
            out[-1]["content"].append({"type": "text", "text": message["text"]})
        else:
            out.append({"role": "user", "content": message["text"]})
    return out
