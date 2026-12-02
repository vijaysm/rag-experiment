"""Test doubles for the agent package: an indexed fixture and a scripted model backend."""

import tempfile
import unittest
from pathlib import Path

from fixtures import build_fixture, fixture_domain
from kb_assistant.agent.backend import ToolCall, Turn
from kb_assistant.pipeline import ingest_domain
from kb_assistant.server import build_tools
from kb_assistant.store import Store


class IndexedCase(unittest.TestCase):
    """A fixture index with self.tools, as the MCP server would expose them."""

    extra_files: dict[str, str] = {}  # written into the fixture tree before indexing

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        dirs = build_fixture(self.base)
        for rel, content in self.extra_files.items():
            (self.base / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.base / rel).write_text(content)
        self.cfg = fixture_domain(dirs)
        self.store = Store(self.base / "kb.sqlite")
        self.addCleanup(self.store.db.close)
        ingest_domain(self.cfg, self.store)
        self.tools = build_tools(self.store, self.cfg)


def say(text):
    return Turn(text=text, tool_calls=[])


def call(*calls, text=""):
    """A turn requesting tools; each call is (name, arguments) or (name, arguments, id)."""
    return Turn(text=text, tool_calls=[
        ToolCall(id=c[2] if len(c) > 2 else f"c{n}", name=c[0], arguments=c[1]) for n, c in enumerate(calls)])


class ScriptedBackend:
    """Returns the given turns in order and records every complete() call."""

    provider, model = "scripted", "scripted-1"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, system, messages, tools=()):
        self.calls.append({"system": system, "messages": list(messages), "tools": list(tools)})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn
