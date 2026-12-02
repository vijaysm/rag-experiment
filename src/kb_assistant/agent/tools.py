"""The knowledge base tools as seen by an agent: schemas, execution, and collected evidence."""

from __future__ import annotations

import inspect
import json
import types
import typing
from typing import Callable

from .backend import ToolCall, ToolResult, ToolSpec

MAX_RESULT_CHARS = 12000
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _json_type(annotation) -> str:
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        annotation = next(a for a in typing.get_args(annotation) if a is not type(None))
    return _JSON_TYPES[annotation]


def tool_specs(tools: dict[str, Callable]) -> list[ToolSpec]:
    """JSON-schema descriptions derived from the tool functions' signatures and docstrings."""
    specs = []
    for name, fn in tools.items():
        hints = typing.get_type_hints(fn)
        params = inspect.signature(fn).parameters
        specs.append(ToolSpec(name, inspect.getdoc(fn) or "", {
            "type": "object",
            "properties": {p: {"type": _json_type(hints[p])} for p in params},
            "required": [p for p, v in params.items() if v.default is inspect.Parameter.empty],
            "additionalProperties": False,
        }))
    return specs


class Evidence:
    """Every link a tool returned in this run; an answer may only cite these."""

    def __init__(self):
        self.urls: dict[str, dict] = {}

    def __contains__(self, url: str) -> bool:
        return url in self.urls

    def add(self, tool: str, payload) -> None:
        if isinstance(payload, list):
            for item in payload:
                self.add(tool, item)
        elif isinstance(payload, dict):
            label = payload.get("title") or payload.get("name") or payload.get("path") or ""
            for key, value in payload.items():
                if key.endswith("url") and isinstance(value, str) and value.startswith(("http://", "https://")):
                    self.urls.setdefault(value, {"tool": tool, "label": str(label), "path": payload.get("path", "")})
                else:
                    self.add(tool, value)


def run_tool(tools: dict[str, Callable], call: ToolCall, evidence: Evidence,
             max_chars: int = MAX_RESULT_CHARS) -> ToolResult:
    """Run one tool call. Failures come back as error results the model can read."""

    def error(message: str) -> ToolResult:
        return ToolResult(call.id, message, is_error=True)

    fn = tools.get(call.name)
    if fn is None:
        return error(f"unknown tool {call.name!r}; available: {', '.join(tools)}")
    if not isinstance(call.arguments, dict):
        return error(f"arguments for {call.name} must be a JSON object")
    try:
        inspect.signature(fn).bind(**call.arguments)
    except TypeError as e:
        return error(f"bad arguments for {call.name}: {e}")
    try:
        payload = fn(**call.arguments)
    except Exception as e:  # a tool failure must not end the run
        return error(f"{call.name} failed: {type(e).__name__}: {e}")
    evidence.add(call.name, payload)
    content = json.dumps(payload, indent=1, default=str)
    if len(content) > max_chars:
        content = (content[:max_chars]
                   + f"\n... [truncated: {len(content) - max_chars} more characters; narrow the request]")
    return ToolResult(call.id, content)
