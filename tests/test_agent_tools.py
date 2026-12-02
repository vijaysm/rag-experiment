import json
import unittest

from agent_fakes import IndexedCase
from fixtures import DOCS_BASE
from kb_assistant.agent.backend import ToolCall
from kb_assistant.agent.tools import MAX_RESULT_CHARS, Evidence, run_tool, tool_specs


class ToolSpecsTest(IndexedCase):
    def test_one_spec_per_server_tool(self):
        self.assertEqual([s.name for s in tool_specs(self.tools)], list(self.tools))

    def test_search_schema_from_signature(self):
        spec = {s.name: s for s in tool_specs(self.tools)}["search"]
        self.assertEqual(spec.parameters, {
            "type": "object",
            "properties": {"query": {"type": "string"}, "k": {"type": "integer"}, "source": {"type": "string"},
                           "kind": {"type": "string"}, "domain": {"type": "string"}, "rerank": {"type": "boolean"}},
            "required": ["query"],
            "additionalProperties": False,
        })
        self.assertTrue(spec.description.startswith("Hybrid keyword + semantic search over docs"))

    def test_no_argument_tool(self):
        spec = {s.name: s for s in tool_specs(self.tools)}["list_sources"]
        self.assertEqual(spec.parameters["properties"], {})
        self.assertEqual(spec.parameters["required"], [])


class RunToolTest(IndexedCase):
    def run_tool(self, name, arguments, **kw):
        self.evidence = Evidence()
        return run_tool(self.tools, ToolCall("c1", name, arguments), self.evidence, **kw)

    def test_result_is_json_and_links_become_evidence(self):
        res = self.run_tool("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})
        self.assertEqual((res.call_id, res.is_error), ("c1", False))
        fn = json.loads(res.content)
        self.assertEqual(fn["name"], "iMOAB_GetMeshInfo")
        for key in ("url", "doc_url", "fortran_doc_url"):
            self.assertIn(fn[key], self.evidence)
        self.assertEqual(self.evidence.urls[fn["url"]]["tool"], "lookup_imoab_function")
        self.assertTrue(fn["doc_url"].startswith(DOCS_BASE))

    def test_links_in_nested_lists_are_recorded(self):
        res = self.run_tool("search", {"query": "iMOAB_GetMeshInfo", "k": 3})
        hits = json.loads(res.content)
        self.assertTrue(hits)
        self.assertTrue(all(h["url"] in self.evidence for h in hits))
        self.assertNotIn("", self.evidence.urls)

    def test_unknown_tool_is_an_error_result(self):
        res = self.run_tool("delete_everything", {})
        self.assertTrue(res.is_error)
        self.assertIn("unknown tool", res.content)
        self.assertIn("lookup_tool", res.content)

    def test_missing_and_unexpected_arguments_are_error_results(self):
        self.assertTrue(self.run_tool("lookup_tool", {}).is_error)
        res = self.run_tool("lookup_tool", {"name": "mbsize", "verbose": True})
        self.assertTrue(res.is_error)
        self.assertIn("verbose", res.content)
        self.assertTrue(self.run_tool("lookup_tool", ["mbsize"]).is_error)

    def test_tool_exception_is_an_error_result(self):
        def boom(name: str) -> dict:
            """Always fails."""
            raise ValueError("index is corrupt")

        res = run_tool({"boom": boom}, ToolCall("c9", "boom", {"name": "x"}), Evidence())
        self.assertTrue(res.is_error)
        self.assertIn("ValueError: index is corrupt", res.content)

    def test_large_result_is_cut_with_a_note_but_links_are_kept(self):
        res = self.run_tool("search", {"query": "iMOAB_GetMeshInfo", "k": 5}, max_chars=300)
        self.assertFalse(res.is_error)
        self.assertLessEqual(len(res.content), 300 + 200)
        self.assertIn("truncated", res.content)
        full = self.tools["search"]("iMOAB_GetMeshInfo", k=5)
        self.assertTrue(all(h["url"] in self.evidence for h in full))
        self.assertEqual(MAX_RESULT_CHARS, 12000)


if __name__ == "__main__":
    unittest.main()
