"""Citation parsing, the mock model, and the answer eval (no model or GPU needed)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kb_assistant import llm
from kb_assistant.chunking import Chunk
from kb_assistant.evaluate import run_answer_eval
from kb_assistant.store import Hit, Store


def hit(text, path="docs/a.md", url="https://example.org/a"):
    return Hit(Chunk(domain="e3sm", source="E3SM", kind="doc", path=path, title="T", text=text,
                     url=url, version="master@abc"), 1.0)


class Citations(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(llm.citations("A [1]. B [2, 3]. C[10]"), [1, 2, 3, 10])
        self.assertEqual(llm.citations("no refs, list [a] or [ ]"), [])

    def test_mock_quotes_first_passage(self):
        with mock.patch.dict(os.environ, {"KB_LLM_URL": "mock"}):
            out = llm.answer("q?", [hit("Use pm-cpu with 128 tasks."), hit("other")], "E3SM")
        self.assertIn("Use pm-cpu with 128 tasks. [1]", out)
        # only cited passages are listed as sources
        self.assertIn("[1] E3SM: docs/a.md L1 @ master@abc https://example.org/a", out)
        self.assertNotIn("[2]", out.split("Sources:")[1])

    def test_uncited_answer_is_flagged(self):
        with mock.patch.object(llm, "chat", return_value="It is 128."):
            self.assertIn("(No sources cited.)", llm.answer("q?", [hit("x")], "E3SM"))

    def test_answer_eval_scores_citations(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d) / "kb.sqlite")
            store.add_chunks([hit("pm-cpu MAX_MPITASKS_PER_NODE is 128", path="machines.xml").chunk])
            qs = Path(d) / "q.yaml"
            qs.write_text("- id: t\n  question: MPI tasks per node on pm-cpu\n"
                          "  expect_paths: [machines.xml]\n  expect_answer: ['128']\n")
            out = Path(d) / "a.jsonl"
            with mock.patch.object(llm, "chat", side_effect=["Up to 128 [1].", "Up to 128 [7]."]):
                run_answer_eval(store, str(qs), "E3SM", out=str(out))
                rec = json.loads(out.read_text())
                self.assertEqual((rec["cites"], rec["valid"], rec["gold"], rec["content"]),
                                 (True, True, True, True))
                run_answer_eval(store, str(qs), "E3SM", out=str(out))
                rec = json.loads(out.read_text())
                self.assertEqual((rec["valid"], rec["gold"]), (False, False))
            store.db.close()


if __name__ == "__main__":
    unittest.main()
