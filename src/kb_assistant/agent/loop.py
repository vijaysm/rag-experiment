"""One agent: a model that calls knowledge base tools until it answers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .backend import Backend, Turn
from .tools import Evidence, run_tool, tool_specs

BUDGET_MESSAGE = ("The tool budget for this task is used up. Do not call more tools; "
                  "answer now from what you have gathered and say what is still unknown.")


class Trace:
    """Every prompt, model turn and tool call of a run; written as JSON lines when given a path."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.events: list[dict] = []

    def add(self, event: dict) -> None:
        self.events.append(event)

    def write(self) -> None:
        if self.path:
            self.path.write_text("".join(json.dumps(e, default=str) + "\n" for e in self.events))


@dataclass
class AgentResult:
    text: str
    steps: int
    stopped: str  # "done" or "max_steps"
    usage: dict = field(default_factory=dict)
    observations: list[str] = field(default_factory=list)  # successful tool results, as the model saw them


def add_usage(total: dict, usage: dict) -> None:
    for key, value in usage.items():
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value


def record_turn(trace: Trace | None, role: str, turn: Turn) -> None:
    if trace is not None:
        trace.add({"event": "model", "role": role, "model": turn.model, "text": turn.text,
                   "tool_calls": [asdict(c) for c in turn.tool_calls], "usage": turn.usage})


def run_agent(backend: Backend, system: str, user: str, tools: dict[str, Callable], evidence: Evidence,
              trace: Trace | None = None, max_steps: int = 12, role: str = "agent") -> AgentResult:
    """Run the tool loop. After max_steps turns the agent gets one more turn to answer without tools."""
    specs = tool_specs(tools)
    messages: list[dict] = [{"role": "user", "text": user}]
    usage: dict = {}
    observations: list[str] = []
    if trace is not None:
        trace.add({"event": "prompt", "role": role, "system": system, "user": user})
    steps = 0
    while True:
        turn = backend.complete(system, messages, specs)
        steps += 1
        add_usage(usage, turn.usage)
        record_turn(trace, role, turn)
        if not turn.tool_calls:
            return AgentResult(turn.text, steps, "done", usage, observations)
        if steps > max_steps:
            return AgentResult(turn.text, steps, "max_steps", usage, observations)
        results = []
        for tool_call in turn.tool_calls:
            result = run_tool(tools, tool_call, evidence)
            results.append(result)
            if not result.is_error:
                observations.append(f"### {tool_call.name}({json.dumps(tool_call.arguments)})\n{result.content}")
            if trace is not None:
                trace.add({"event": "tool", "role": role, "name": tool_call.name,
                           "arguments": tool_call.arguments, "content": result.content,
                           "is_error": result.is_error})
        messages.append({"role": "assistant", "turn": turn})
        messages.append({"role": "tool", "results": results})
        if steps == max_steps:
            messages.append({"role": "user", "text": BUDGET_MESSAGE})
