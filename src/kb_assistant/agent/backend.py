"""Provider-neutral model interface used by the agents.

A conversation is a list of dicts:
  {"role": "user", "text": str}
  {"role": "assistant", "turn": Turn}          # Turn.raw is sent back to the provider unchanged
  {"role": "tool", "results": [ToolResult]}    # all results of one assistant turn
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON schema of the arguments


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Any  # dict when the model produced valid arguments


@dataclass
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall]
    raw: Any = None  # provider content of this turn, re-sent as is
    usage: dict = field(default_factory=dict)
    model: str = ""


class BackendError(RuntimeError):
    """The model could not produce a usable turn (refusal, truncation, API or setup failure)."""


class Backend(Protocol):
    provider: str
    model: str

    def complete(self, system: str, messages: list[dict], tools: Sequence[ToolSpec] = ()) -> Turn: ...


PROVIDERS = ("anthropic", "openai", "chat", "alcf")


def load_sdk(name: str, required: bool = True):
    """Import a provider SDK; these are optional extras."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        if not required:
            return None
        raise BackendError(f"the {name} package is not installed; run: pip install -e '.[{name}]'") from exc


def provider_from_env(prefix: str = "KB_LLM") -> str:
    """<prefix>_PROVIDER; else "chat" when an endpoint URL is set (<prefix>_BASE_URL, or the older
    KB_LLM_URL); else "anthropic"."""
    env = os.environ.get
    if p := env(f"{prefix}_PROVIDER"):
        return p.lower()
    if env(f"{prefix}_BASE_URL") or (prefix == "KB_LLM" and env("KB_LLM_URL")):
        return "chat"
    return "anthropic"


def backend_from_env(provider: str | None = None, model: str | None = None, prefix: str = "KB_LLM") -> Backend:
    """The backend selected by arguments, then <prefix>_PROVIDER / _MODEL / _EFFORT / _BASE_URL / _API_KEY.

    The same variables configure `kb ask` (agents), `kb ask --mode rag` and `kb eval --answers`,
    so one model is used everywhere unless an argument overrides it."""
    env = os.environ.get
    provider = (provider or provider_from_env(prefix)).lower()
    options = {"model": model or env(f"{prefix}_MODEL"), "effort": env(f"{prefix}_EFFORT")}
    base_url = env(f"{prefix}_BASE_URL") or (env("KB_LLM_URL") if prefix == "KB_LLM" else None)
    if provider == "anthropic":
        from . import anthropic_backend
        make = anthropic_backend.AnthropicBackend
    elif provider == "openai":
        from . import openai_backend
        make = openai_backend.OpenAIBackend
        options["base_url"] = base_url
    elif provider in ("chat", "alcf"):
        from . import chat_backend
        make = chat_backend.ChatBackend if provider == "chat" else chat_backend.alcf_backend
        options.update(base_url=base_url, api_key=env(f"{prefix}_API_KEY"))
    else:
        raise BackendError(f"unknown provider {provider!r}; use one of: {', '.join(PROVIDERS)}")
    return make(**{k: v for k, v in options.items() if v})
