"""Codex and GPT models through the OpenAI SDK (Responses API)."""

from __future__ import annotations

import json
from typing import Sequence

from .backend import BackendError, ToolCall, ToolSpec, Turn, load_sdk

DEFAULT_MODEL = "gpt-5.3-codex"


class OpenAIBackend:
    provider = "openai"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str | None = None, client=None,
                 base_url: str | None = None):
        sdk = load_sdk("openai", required=client is None)
        self._api_error = sdk.OpenAIError if sdk else ()
        if client is None:
            try:
                client = sdk.OpenAI(base_url=base_url)
            except sdk.OpenAIError as exc:
                raise BackendError(f"cannot create the OpenAI client: {exc}") from exc
        self.client, self.model, self.effort = client, model, effort

    def complete(self, system: str, messages: list[dict], tools: Sequence[ToolSpec] = ()) -> Turn:
        # Nothing is stored server-side: earlier output items, with their encrypted reasoning, are sent back.
        request = dict(model=self.model, instructions=system, input=_input(messages), store=False,
                       include=["reasoning.encrypted_content"])
        if tools:
            request["tools"] = [{"type": "function", "name": t.name, "description": t.description,
                                 "parameters": t.parameters, "strict": False} for t in tools]
        if self.effort:
            request["reasoning"] = {"effort": self.effort}
        try:
            response = self.client.responses.create(**request)
        except self._api_error as exc:
            raise BackendError(f"OpenAI API request failed: {exc}") from exc
        if response.status != "completed":
            reason = (getattr(response.incomplete_details, "reason", None)
                      or getattr(response.error, "message", None) or "no reason given")
            raise BackendError(f"the model did not complete the response (status: {response.status}; {reason})")
        refusals = [part.refusal for item in response.output if item.type == "message"
                    for part in item.content if part.type == "refusal"]
        if refusals:
            raise BackendError(f"the model declined to answer: {' '.join(refusals)}")
        calls = [ToolCall(item.call_id, item.name, _arguments(item.arguments))
                 for item in response.output if item.type == "function_call"]
        usage = {k: v for k in ("input_tokens", "output_tokens")
                 if (v := getattr(response.usage, k, None)) is not None}
        return Turn(response.output_text, calls, raw=list(response.output), usage=usage, model=response.model)


def _arguments(text: str):
    """Parsed arguments; malformed JSON is passed through so the tool runner reports it to the model."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def _input(messages: list[dict]) -> list:
    items: list = []
    for message in messages:
        if message["role"] == "assistant":
            items.extend(message["turn"].raw)
        elif message["role"] == "tool":
            items.extend({"type": "function_call_output", "call_id": r.call_id, "output": r.content}
                         for r in message["results"])
        else:
            items.append({"role": "user", "content": message["text"]})
    return items
