"""The MCP tool contract: tool names and parameter schemas served for the shipped domain configs.

Clients (Claude Desktop, Claude Code, the fine-tune's tool calls) depend on these names and
parameters. A change here must be deliberate: regenerate the snapshot with

    KB_UPDATE_CONTRACT=1 python -m pytest tests/test_mcp_contract.py

and say in the commit message what changed for clients. Docstrings are not part of the
snapshot, so rewording a tool description does not trip it.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from kb_assistant.agent.tools import tool_specs
from kb_assistant.config import load_all_domains
from kb_assistant.server import build_tools
from kb_assistant.store import Store

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(__file__).with_name("data") / "mcp_contract.json"


def current_contract() -> dict:
    domains = load_all_domains(ROOT / "config" / "domains", base_dir=ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "kb.sqlite")
        try:
            tools = build_tools(store, domains, None, ["public"])
            return {spec.name: spec.parameters for spec in sorted(tool_specs(tools), key=lambda s: s.name)}
        finally:
            store.db.close()


class McpContractTest(unittest.TestCase):
    def test_tools_match_snapshot(self):
        contract = current_contract()
        if os.environ.get("KB_UPDATE_CONTRACT") == "1":
            SNAPSHOT.parent.mkdir(exist_ok=True)
            SNAPSHOT.write_text(json.dumps(contract, indent=1, sort_keys=True) + "\n")
        expected = json.loads(SNAPSHOT.read_text())
        self.assertEqual(sorted(expected), sorted(contract), "tool set changed (names added, removed or renamed)")
        for name, params in expected.items():
            self.assertEqual(params, contract[name], f"parameters of {name} changed")


if __name__ == "__main__":
    unittest.main()
