import contextlib
import io
import json
import unittest

import yaml

from agent_fakes import IndexedCase, ScriptedBackend, call, say
from kb_assistant.agent.answer_eval import judge_answer, run_answer_eval
from kb_assistant.agent.backend import BackendError


class JudgeTest(unittest.TestCase):
    def judge(self, reply):
        self.backend = ScriptedBackend([reply])
        return judge_answer(self.backend, "What is X?", "X is a mesh.", "X is a mesh, see link.")

    def test_json_verdict(self):
        got = self.judge(say('```json\n{"verdict": "Partial", "reason": "misses the id"}\n```'))
        self.assertEqual(got, {"verdict": "partial", "reason": "misses the id"})
        request = self.backend.calls[0]
        self.assertEqual(request["tools"], [])
        for part in ("What is X?", "X is a mesh.", "X is a mesh, see link."):
            self.assertIn(part, request["messages"][0]["text"])

    def test_prose_or_unknown_verdict_is_ungraded(self):
        self.assertEqual(self.judge(say("Looks right to me."))["verdict"], "ungraded")
        self.assertEqual(self.judge(say('{"verdict": "great"}'))["verdict"], "ungraded")
        self.assertEqual(self.judge(say('["correct"]'))["verdict"], "ungraded")

    def test_judge_failure_is_ungraded(self):
        got = self.judge(BackendError("declined"))
        self.assertEqual(got["verdict"], "ungraded")
        self.assertIn("declined", got["reason"])


class RunAnswerEvalTest(IndexedCase):
    def setUp(self):
        super().setUp()
        self.fn_url = self.tools["lookup_imoab_function"]("iMOAB_GetMeshInfo")["url"]
        self.items = [
            {"id": "mesh-info", "category": "imoab_api", "question": "What does iMOAB_GetMeshInfo return?",
             "expect_paths": ["src/moab/iMOAB.h"], "reference_answer": "Counts of vertices and elements."},
            {"id": "mbsize", "category": "tools", "question": "What does mbsize do?",
             "expect_paths": ["tools/size.cpp"], "reference_answer": "Prints mesh statistics."},
            {"id": "extra", "category": "tools", "question": "Never asked with limit 2?"},
        ]
        self.path = self.base / "questions.yaml"
        self.path.write_text(yaml.safe_dump(self.items))
        self.out = self.base / "answers.jsonl"

    def run_eval(self, backend, judge, **kw):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = run_answer_eval(self.path, backend, judge, self.tools, mode="single", out=self.out, **kw)
        records = [json.loads(line) for line in self.out.read_text().splitlines()]
        return code, stdout.getvalue(), records

    def test_grades_each_item_and_writes_records(self):
        backend = ScriptedBackend([
            call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})), say(f"Counts. {self.fn_url}"),
            say("It prints statistics."), say("It prints statistics, I believe.")])
        judge = ScriptedBackend([say('{"verdict": "correct", "reason": "matches"}'),
                                 say('{"verdict": "partial", "reason": "no detail"}')])
        code, out, records = self.run_eval(backend, judge, limit=2)
        self.assertEqual(code, 0)
        self.assertEqual([r["id"] for r in records], ["mesh-info", "mbsize"])
        first, second = records
        self.assertEqual((first["verdict"], first["cited"], first["citations_valid"], first["path_hit"]),
                         ("correct", True, True, True))
        self.assertEqual(first["citations"], [self.fn_url])
        self.assertEqual(first["answer"], f"Counts. {self.fn_url}")
        self.assertEqual((second["verdict"], second["cited"], second["citations_valid"], second["path_hit"],
                          second["revised"]), ("partial", False, False, False, True))
        self.assertRegex(out, r"(?m)^correct\s.*mesh-info")
        self.assertRegex(out, r"(?m)^partial\s.*mbsize")
        self.assertIn("answered 2/2", out)
        self.assertIn("correct 1, partial 1", out)
        self.assertIn("cited 1/2", out)
        self.assertIn("path hit 1/2", out)

    def test_backend_error_is_recorded_and_the_run_continues(self):
        backend = ScriptedBackend([BackendError("the model declined the request"),
                                   say("It prints statistics."), say("Still no link.")])
        judge = ScriptedBackend([say('{"verdict": "incorrect", "reason": "wrong"}')])
        code, out, records = self.run_eval(backend, judge, limit=2)
        self.assertEqual(code, 1)
        self.assertEqual([r["verdict"] for r in records], ["error", "incorrect"])
        self.assertIn("declined", records[0]["error"])
        self.assertRegex(out, r"(?m)^error\s.*mesh-info")
        self.assertIn("answered 1/2", out)
        self.assertIn("error 1", out)

    def test_item_without_reference_is_ungraded_without_a_judge_call(self):
        self.path.write_text(yaml.safe_dump(self.items[2:]))
        judge = ScriptedBackend([])
        code, out, records = self.run_eval(ScriptedBackend([say("a"), say("b")]), judge)
        self.assertEqual((code, records[0]["verdict"], records[0]["path_hit"]), (0, "ungraded", None))
        self.assertEqual(judge.calls, [])

    def test_trace_dir_gets_one_trace_per_question_also_for_one_that_fails(self):
        self.items[0]["id"] = "mesh/info one"
        self.path.write_text(yaml.safe_dump(self.items))
        backend = ScriptedBackend([
            call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})), say(f"Counts. {self.fn_url}"),
            BackendError("the model declined the request")])
        judge = ScriptedBackend([say('{"verdict": "correct", "reason": "matches"}')])
        traces = self.base / "runs" / "traces"
        code, _, records = self.run_eval(backend, judge, limit=2, trace_dir=traces)
        self.assertEqual(code, 1)
        self.assertEqual(sorted(p.name for p in traces.iterdir()), ["mbsize.jsonl", "mesh_info_one.jsonl"])
        events = [json.loads(line) for line in (traces / "mesh_info_one.jsonl").read_text().splitlines()]
        self.assertEqual([e["event"] for e in events], ["prompt", "model", "tool", "model", "answer"])
        self.assertEqual(events[-1]["question"], self.items[0]["question"])
        failed = [json.loads(line)["event"] for line in (traces / "mbsize.jsonl").read_text().splitlines()]
        self.assertEqual(failed, ["prompt"])


if __name__ == "__main__":
    unittest.main()
