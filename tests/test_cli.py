import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from agent_fakes import ScriptedBackend, call, say
from fixtures import build_fixture, fixture_domain
from kb_assistant.agent.backend import BackendError
from kb_assistant.cli import DEFAULT_HOLDOUT, build_parser, main


class ParserTest(unittest.TestCase):
    def test_cli_parser(self):
        args = build_parser().parse_args(["lookup", "tool", "mbsize"])
        self.assertEqual((args.cmd, args.kind, args.key), ("lookup", "tool", "mbsize"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            build_parser().parse_args(["converse", "x"])
        self.assertEqual(err.exception.code, 2)

    def test_subcommands_and_defaults(self):
        p = build_parser()
        self.assertIsNone(p.parse_args(["stats"]).domain)  # every config/domains/*.yaml
        self.assertEqual(p.parse_args(["fetch", "--only", "moab"]).only, ["moab"])
        for argv in (["fetch-apidocs"], ["ingest"], ["search", "q"], ["serve"], ["eval", "f.yaml"], ["stats"],
                     ["ask", "q"], ["eval-answers", "f.yaml"],
                     ["lookup", "imoab_function", "x"], ["lookup", "imoab_call", "x"],
                     ["lookup", "driver_pair", "x"], ["lookup", "api_doc", "x"], ["lookup", "compset", "x"],
                     ["repos", "status"], ["papers", "list"]):
            self.assertEqual(p.parse_args(argv).cmd, argv[0])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            p.parse_args(["lookup", "tool_option", "x"])
        ask = p.parse_args(["ask", "q"])
        self.assertEqual((ask.mode, ask.max_steps, ask.provider, ask.model, ask.trace, ask.json),
                         ("multi", 12, None, None, None, False))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            p.parse_args(["ask", "q", "--mode", "swarm"])


class CliCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        dirs = build_fixture(base)
        cfg = fixture_domain(dirs)
        self.domain = base / "moab.yaml"
        self.domain.write_text(yaml.safe_dump({
            "name": cfg.name,
            "description": cfg.description,
            "sources": [{"name": s.name, "type": s.type, "local_path": str(s.local_path), "url": s.url,
                         "web_url": s.web_url, "include": s.include, "exclude": s.exclude,
                         "contains": [{"paths": c.paths, "pattern": c.pattern} for c in s.contains]}
                        for s in cfg.sources] + [{"name": "gone", "type": "git_repo",
                                                  "local_path": str(base / "gone"), "url": "https://x/gone"}],
            "structured": cfg.structured,
            "apidocs": {**cfg.apidocs, "cache_dir": str(base / "no-cache")},
        }))
        self.db = base / "kb.sqlite"

    def run_kb(self, *argv, backend=None):
        out, self.err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(self.err):
            code = main(["--db", str(self.db), "--domain", str(self.domain), *argv], backend=backend)
        return code, out.getvalue()


class MainTest(CliCase):
    def test_ingest_prints_report_and_lookup_reads_it(self):
        code, out = self.run_kb("ingest")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"(?m)^moab\s+ok\s+\d+ files\s+\d+ chunks")
        self.assertRegex(out, r"(?m)^gone\s+missing")
        self.assertRegex(out, r"(?m)^\s*imoab_api\s+4 facts")
        self.assertIn("api docs cache missing — run kb fetch-apidocs", out)
        self.assertIn("unparsed tools: mbsize", out)
        self.assertIn("doc_url: 0 resolved, 0 unresolved", out)
        code, out = self.run_kb("lookup", "tool", "mbsize")
        self.assertEqual(code, 0)
        self.assertIn('"key": "mbsize"', out)
        code, out = self.run_kb("search", "iMOAB_GetMeshInfo", "-k", "2")
        self.assertIn("src/moab/iMOAB.h", out)

    def test_fetch_does_not_create_index(self):
        code, out = self.run_kb("fetch", "--only", "nope")
        self.assertEqual(code, 0)
        self.assertFalse(self.db.exists())


class AskTest(CliCase):
    LOOKUP = ("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})

    def setUp(self):
        super().setUp()
        self.run_kb("ingest")
        _, out = self.run_kb("lookup", "imoab_function", "iMOAB_GetMeshInfo")
        self.url = json.loads(out)[0]["url"]
        patch = mock.patch.dict(os.environ, {}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def test_ask_prints_answer_and_sources(self):
        backend = ScriptedBackend([call(self.LOOKUP), say(f"It returns counts. {self.url}")])
        code, out = self.run_kb("ask", "What does iMOAB_GetMeshInfo return?", "--mode", "single", backend=backend)
        self.assertEqual(code, 0)
        self.assertIn(f"It returns counts. {self.url}", out)
        self.assertRegex(out, rf"(?s)Sources:\n.*{re.escape(self.url)}")
        self.assertEqual(self.err.getvalue(), "")

    def test_ask_multi_is_the_default(self):
        backend = ScriptedBackend([say('["look it up"]'), call(self.LOOKUP), say(f"notes {self.url}"),
                                   say(f"answer {self.url}")])
        code, _ = self.run_kb("ask", "q", backend=backend)
        self.assertEqual((code, len(backend.calls)), (0, 4))

    def test_ask_unverified_link_exits_2(self):
        bad = say("See https://made.up/never.")
        code, out = self.run_kb("ask", "q", "--mode", "single", backend=ScriptedBackend([bad, bad]))
        self.assertEqual(code, 2)
        self.assertIn("See https://made.up/never.", out)
        self.assertRegex(self.err.getvalue(), r"(?s)not returned by any tool.*https://made\.up/never")

    def test_ask_without_citations_exits_2(self):
        code, _ = self.run_kb("ask", "q", "--mode", "single", backend=ScriptedBackend([say("a"), say("b")]))
        self.assertEqual(code, 2)
        self.assertIn("cites no retrieved link", self.err.getvalue())

    def test_ask_backend_error_exits_1(self):
        code, out = self.run_kb("ask", "q", backend=ScriptedBackend([BackendError("the model declined")]))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("error: the model declined", self.err.getvalue())

    def test_ask_unknown_provider_exits_1(self):
        code, _ = self.run_kb("ask", "q", "--provider", "llama")
        self.assertEqual(code, 1)
        self.assertIn("unknown provider 'llama'", self.err.getvalue())

    def test_ask_without_an_index_exits_1(self):
        self.db = self.db.with_name("absent.sqlite")
        code, _ = self.run_kb("ask", "q", backend=ScriptedBackend([]))
        self.assertEqual(code, 1)
        self.assertIn("kb ingest", self.err.getvalue())
        self.assertFalse(self.db.exists())

    def test_ask_json_and_trace(self):
        trace = Path(self._tmp.name) / "trace.jsonl"
        backend = ScriptedBackend([call(self.LOOKUP), say(f"Counts. {self.url}")])
        code, out = self.run_kb("ask", "q", "--mode", "single", "--json", "--trace", str(trace), backend=backend)
        got = json.loads(out)
        self.assertEqual((code, got["text"], got["citations"], got["unverified"], got["mode"], got["model"]),
                         (0, f"Counts. {self.url}", [self.url], [], "single", "scripted-1"))
        self.assertIn(self.url, got["evidence"])
        events = [json.loads(line)["event"] for line in trace.read_text().splitlines()]
        self.assertEqual(events, ["prompt", "model", "tool", "model", "answer"])

    def test_unwritable_trace_path_fails_before_any_model_call(self):
        backend = ScriptedBackend([say(f"answer {self.url}")])
        code, out = self.run_kb("ask", "q", "--mode", "single", "--trace",
                                str(Path(self._tmp.name) / "missing" / "trace.jsonl"), backend=backend)
        self.assertEqual((code, out, backend.calls), (1, "", []))
        self.assertIn("error: cannot write trace file", self.err.getvalue())

    def test_trace_is_written_when_the_backend_fails(self):
        trace = Path(self._tmp.name) / "trace.jsonl"
        backend = ScriptedBackend([call(self.LOOKUP), BackendError("boom")])
        code, _ = self.run_kb("ask", "q", "--mode", "single", "--trace", str(trace), backend=backend)
        self.assertEqual(code, 1)
        self.assertEqual(len(trace.read_text().splitlines()), 3)

    def test_eval_answers_uses_the_answering_backend_as_judge(self):
        questions = Path(self._tmp.name) / "q.yaml"
        questions.write_text(yaml.safe_dump([{"id": "one", "question": "q?", "expect_paths": ["src/moab/iMOAB.h"],
                                              "reference_answer": "counts"}]))
        out_file = Path(self._tmp.name) / "a.jsonl"
        backend = ScriptedBackend([call(self.LOOKUP), say(f"Counts. {self.url}"),
                                   say('{"verdict": "correct", "reason": "ok"}')])
        code, out = self.run_kb("eval-answers", str(questions), "--mode", "single", "--out", str(out_file),
                                backend=backend)
        self.assertEqual(code, 0)
        self.assertRegex(out, r"(?m)^correct\s.*one")
        self.assertEqual(json.loads(out_file.read_text())["path_hit"], True)


class SftDataTest(CliCase):
    LOOKUP = ("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})

    def setUp(self):
        super().setUp()
        self.run_kb("ingest")
        _, out = self.run_kb("lookup", "imoab_function", "iMOAB_GetMeshInfo")
        self.url = json.loads(out)[0]["url"]
        self.tmp = Path(self._tmp.name)
        self.out = self.tmp / "sft.jsonl"

    def records(self, path=None):
        return [json.loads(line) for line in (path or self.out).read_text().splitlines()]

    def make_traces(self):
        """Traces of one good and one failed question, written by eval-answers --trace-dir."""
        questions = self.tmp / "q.yaml"
        questions.write_text(yaml.safe_dump([{"id": "one", "question": "What does iMOAB_GetMeshInfo return?"},
                                             {"id": "two", "question": "What fails?"}]))
        traces = self.tmp / "traces"
        backend = ScriptedBackend([call(self.LOOKUP), say(f"Counts. {self.url}"), BackendError("boom")])
        with mock.patch.dict(os.environ, {}, clear=True):
            code, _ = self.run_kb("eval-answers", str(questions), "--mode", "single", "--trace-dir", str(traces),
                                  backend=backend)
        self.assertEqual(code, 1)
        return traces

    def test_parser_defaults(self):
        args = build_parser().parse_args(["sft-data", "--out", "x.jsonl"])
        self.assertEqual((args.out, args.val_out, args.traces, args.no_facts, args.holdout, args.no_holdout,
                          args.arguments), ("x.jsonl", None, [], False, None, False, "string"))
        self.assertEqual(DEFAULT_HOLDOUT, "eval/moab_seed.yaml")
        self.assertIsNone(build_parser().parse_args(["eval-answers", "f.yaml"]).trace_dir)

    def test_same_file_for_both_splits_is_refused(self):
        code, _ = self.run_kb("sft-data", "--out", str(self.out), "--val-out", str(self.tmp / "." / "sft.jsonl"),
                              "--no-holdout")
        self.assertEqual(code, 1)
        self.assertFalse(self.out.exists())

    def test_writes_parseable_jsonl_and_prints_counts(self):
        code, out = self.run_kb("sft-data", "--out", str(self.out), "--no-holdout")
        self.assertEqual(code, 0)
        records = self.records()
        self.assertTrue(records)
        for rec in records:
            self.assertEqual(list(rec), ["id", "origin", "category", "split", "messages", "tools"])
        self.assertIn(f"wrote {len(records)} examples", out)
        functions = sum(r["category"] == "imoab_function" for r in records)
        self.assertRegex(out, rf"(?m)^template\s+imoab_function\s+{functions}\b")
        self.assertEqual(self.err.getvalue(), "")

    def test_val_out_takes_the_validation_examples(self):
        val = self.tmp / "val.jsonl"
        code, out = self.run_kb("sft-data", "--out", str(self.out), "--val-out", str(val), "--no-holdout",
                                "--arguments", "object")
        self.assertEqual(code, 0)
        train, held = self.records(), self.records(val)
        self.assertEqual({r["split"] for r in train}, {"train"})
        self.assertEqual({r["split"] for r in held}, {"val"})
        self.assertIn(f"wrote {len(train) + len(held)} examples", out)
        self.assertIsInstance(train[0]["messages"][2]["tool_calls"][0]["function"]["arguments"], dict)

    def test_holdout_file_drops_its_questions(self):
        self.run_kb("sft-data", "--out", str(self.out), "--no-holdout")
        first = self.records()[0]
        held = self.tmp / "held.yaml"
        held.write_text(yaml.safe_dump([{"id": "h", "question": first["messages"][1]["content"].upper()}]))
        code, out = self.run_kb("sft-data", "--out", str(self.out), "--holdout", str(held))
        self.assertEqual(code, 0)
        self.assertNotIn(first["id"], {r["id"] for r in self.records()})
        self.assertRegex(out, r"(?m)^dropped\s+held_out\s+1\b")

    def test_missing_holdout_file_exits_1_and_writes_nothing(self):
        code, out = self.run_kb("sft-data", "--out", str(self.out), "--holdout", str(self.tmp / "absent.yaml"))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("absent.yaml", self.err.getvalue())
        self.assertFalse(self.out.exists())

    def test_holdout_file_that_is_not_a_question_list_exits_1(self):
        held = self.tmp / "held.yaml"
        held.write_text("just: a mapping\n")
        code, _ = self.run_kb("sft-data", "--out", str(self.out), "--holdout", str(held))
        self.assertEqual(code, 1)
        self.assertIn("held.yaml", self.err.getvalue())
        self.assertFalse(self.out.exists())

    def test_nothing_to_write_exits_1(self):
        code, _ = self.run_kb("sft-data", "--out", str(self.out), "--no-facts", "--no-holdout")
        self.assertEqual(code, 1)
        self.assertIn("nothing to write", self.err.getvalue())
        self.assertFalse(self.out.exists())

    def test_trace_directory_is_expanded_and_bad_traces_are_counted(self):
        traces = self.make_traces()
        (traces / "notes.txt").write_text("not a trace")
        code, out = self.run_kb("sft-data", "--out", str(self.out), "--no-facts", "--no-holdout",
                                "--traces", str(traces))
        self.assertEqual(code, 0)
        self.assertEqual([r["id"] for r in self.records()], ["trace-one"])
        self.assertRegex(out, r"(?m)^trace\s+single\s+1\b")
        self.assertRegex(out, r"(?m)^dropped\s+no_answer\s+1\b")

    def test_missing_trace_path_exits_1(self):
        code, _ = self.run_kb("sft-data", "--out", str(self.out), "--no-holdout",
                              "--traces", str(self.tmp / "absent"))
        self.assertEqual(code, 1)
        self.assertIn("absent", self.err.getvalue())
        self.assertFalse(self.out.exists())

    def test_unwritable_output_exits_1(self):
        code, _ = self.run_kb("sft-data", "--out", str(self.tmp / "no" / "dir" / "x.jsonl"), "--no-holdout")
        self.assertEqual(code, 1)
        self.assertIn("cannot write", self.err.getvalue())

    def test_without_an_index_exits_1(self):
        self.db = self.db.with_name("absent.sqlite")
        code, _ = self.run_kb("sft-data", "--out", str(self.out), "--no-holdout")
        self.assertEqual(code, 1)
        self.assertIn("kb ingest", self.err.getvalue())
        self.assertFalse(self.db.exists())

    def test_unwritable_trace_dir_fails_before_any_model_call(self):
        blocker = self.tmp / "file"
        blocker.write_text("")
        questions = self.tmp / "q.yaml"
        questions.write_text(yaml.safe_dump([{"id": "one", "question": "q?"}]))
        backend = ScriptedBackend([say("x")])
        code, _ = self.run_kb("eval-answers", str(questions), "--trace-dir", str(blocker / "sub"), backend=backend)
        self.assertEqual((code, backend.calls), (1, []))
        self.assertIn("cannot write trace directory", self.err.getvalue())


if __name__ == "__main__":
    unittest.main()


class EmbedCommandTest(CliCase):
    """`kb embed` fills missing vectors and nothing else, even where no source checkout exists."""

    class FakeEmbedder:
        def embed(self, texts, is_query=False):
            import numpy as np
            return np.ones((len(texts), 4), dtype=np.float32)

    def snapshot(self):
        from kb_assistant.store import Store
        store = Store(self.db)
        try:
            return (store.db.execute("SELECT id, text, url FROM chunks ORDER BY id").fetchall(),
                    store.db.execute("SELECT * FROM facts ORDER BY kind, key, path, line").fetchall(),
                    store.stats()["vectors"])
        finally:
            store.db.close()

    def test_embed_touches_only_vectors(self):
        import shutil
        self.assertEqual(self.run_kb("ingest")[0], 0)
        chunks, facts, vectors = self.snapshot()
        self.assertTrue(chunks and facts)
        self.assertEqual(vectors, 0)
        # As on another machine: the checkouts the index was built from are gone.
        for line in self.domain.read_text().splitlines():
            if "local_path:" in line:
                shutil.rmtree(line.split("local_path:", 1)[1].strip(), ignore_errors=True)
        with mock.patch("kb_assistant.cli.embedder_from_env", return_value=self.FakeEmbedder()):
            code, out = self.run_kb("embed")
            self.assertEqual(code, 0)
            self.assertIn(f"embedded {len(chunks)} chunks", out)
            after_chunks, after_facts, after_vectors = self.snapshot()
            self.assertEqual((after_chunks, after_facts, after_vectors), (chunks, facts, len(chunks)))
            self.assertIn("embedded 0 chunks", self.run_kb("embed")[1])  # resumable: nothing left

    def test_embed_needs_a_model(self):
        with mock.patch("kb_assistant.cli.embedder_from_env", return_value=None), \
                self.assertRaises(SystemExit):
            self.run_kb("embed")
