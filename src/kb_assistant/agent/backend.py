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


PROVIDERS = ("anthropic", "openai")


def load_sdk(name: str, required: bool = True):
    """Import a provider SDK; these are optional extras."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        if not required:
            return None
        raise BackendError(f"the {name} package is not installed; run: pip install -e '.[{name}]'") from exc


def backend_from_env(provider: str | None = None, model: str | None = None, prefix: str = "KB_LLM") -> Backend:
    """The backend selected by arguments, then <prefix>_PROVIDER / _MODEL / _EFFORT / _BASE_URL."""
    env = os.environ.get
    provider = (provider or env(f"{prefix}_PROVIDER") or "anthropic").lower()
    options = {"model": model or env(f"{prefix}_MODEL"), "effort": env(f"{prefix}_EFFORT")}
    if provider == "anthropic":
        from . import anthropic_backend
        make = anthropic_backend.AnthropicBackend
    elif provider == "openai":
        from . import openai_backend
        make = openai_backend.OpenAIBackend
        options["base_url"] = env(f"{prefix}_BASE_URL")
    else:
        raise BackendError(f"unknown provider {provider!r}; use one of: {', '.join(PROVIDERS)}")
    return make(**{k: v for k, v in options.items() if v})
