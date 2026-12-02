import unittest

from agent_fakes import IndexedCase, ScriptedBackend, call, say
from kb_assistant.agent.backend import BackendError
from kb_assistant.agent.loop import Trace
from kb_assistant.agent.orchestrator import MAX_TASKS, answer_question, cited_urls, extract_json


class HelpersTest(unittest.TestCase):
    def test_cited_urls_strips_punctuation_and_markup(self):
        text = ("See https://x.org/a.h#lines-3:9. Also [the docs](https://x.org/d.html#a1), "
                "<https://x.org/b>; **https://x.org/c** and `https://x.org/e`, then https://x.org/a.h#lines-3:9!")
        self.assertEqual(cited_urls(text), ["https://x.org/a.h#lines-3:9", "https://x.org/d.html#a1",
                                            "https://x.org/b", "https://x.org/c", "https://x.org/e"])
        self.assertEqual(cited_urls("no links here"), [])

    def test_extract_json_finds_the_first_value_in_prose(self):
        self.assertEqual(extract_json('Here you go:\n```json\n["a", "b"]\n```'), ["a", "b"])
        self.assertEqual(extract_json('{"verdict": "correct"} trailing'), {"verdict": "correct"})
        self.assertEqual(extract_json("a set {x} then [1, 2]"), [1, 2])
        self.assertIsNone(extract_json("nothing structured"))
        self.assertIsNone(extract_json(""))


class AnswerQuestionTest(IndexedCase):
    Q = "What does iMOAB_GetMeshInfo return and where is mbsize implemented?"

    def setUp(self):
        super().setUp()
        self.fn_url = self.tools["lookup_imoab_function"]("iMOAB_GetMeshInfo")["url"]
        self.tool_url = self.tools["lookup_tool"]("mbsize")["url"]

    def ask(self, turns, **kw):
        self.backend = ScriptedBackend(turns)
        return answer_question(self.Q, self.backend, self.tools, **kw)

    def multi_turns(self, *writer_turns, plan='["what iMOAB_GetMeshInfo returns", "where mbsize lives"]'):
        return [say(plan),
                call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})),
                say(f"It returns vertex counts. {self.fn_url}"),
                call(("lookup_tool", {"name": "mbsize"})),
                say(f"mbsize is in tools/size.cpp. {self.tool_url} and https://made.up/never"),
                *writer_turns]

    def test_multi_plans_researches_and_writes(self):
        ans = self.ask(self.multi_turns(say(f"It returns counts ({self.fn_url}); mbsize: {self.tool_url}.")))
        self.assertEqual(ans.tasks, ["what iMOAB_GetMeshInfo returns", "where mbsize lives"])
        self.assertEqual((ans.mode, ans.stopped, ans.revised), ("multi", "done", False))
        self.assertEqual(ans.citations, [self.fn_url, self.tool_url])
        self.assertEqual(ans.unverified, [])
        calls = self.backend.calls
        self.assertEqual(len(calls), 6)
        self.assertEqual(calls[0]["tools"], [])
        self.assertIn(self.Q, calls[0]["messages"][0]["text"])
        self.assertIn("what iMOAB_GetMeshInfo returns", calls[1]["messages"][0]["text"])
        self.assertIn("where mbsize lives", calls[3]["messages"][0]["text"])
        self.assertEqual(len(calls[1]["tools"]), len(self.tools))
        writer = calls[5]
        self.assertEqual(writer["tools"], [])
        prompt = writer["messages"][0]["text"]
        self.assertIn("It returns vertex counts.", prompt)
        self.assertIn(f"- {self.fn_url}", prompt)
        self.assertIn(f"- {self.tool_url}", prompt)
        self.assertNotIn("- https://made.up/never", prompt)

    def test_planner_prose_falls_back_to_the_question(self):
        ans = self.ask([say("I would look at the header first."),
                        call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})),
                        say(f"notes {self.fn_url}"), say(f"answer {self.fn_url}")])
        self.assertEqual(ans.tasks, [self.Q])

    def test_plan_is_capped_and_cleaned(self):
        plan = '["a", "", 7, "b", "c", "d"]'
        ans = self.ask([say(plan)] + [say(f"n {self.fn_url}")] * MAX_TASKS + [say("answer")] * 2)
        self.assertEqual(ans.tasks, ["a", "b", "c"])
        self.assertEqual(MAX_TASKS, 3)

    def test_fabricated_link_gets_one_revision(self):
        ans = self.ask(self.multi_turns(say(f"See https://made.up/never and {self.fn_url}."),
                                        say(f"See {self.fn_url}.")))
        self.assertEqual((ans.citations, ans.unverified, ans.revised), ([self.fn_url], [], True))
        self.assertEqual(ans.text, f"See {self.fn_url}.")
        revision = self.backend.calls[6]["messages"]
        self.assertEqual(len(revision), 1)
        self.assertEqual(self.backend.calls[6]["tools"], [])
        self.assertIn("- https://made.up/never", revision[0]["text"].split("Draft answer:")[1])
        self.assertIn("It returns vertex counts.", revision[0]["text"])

    def test_link_still_fabricated_after_revision_is_reported(self):
        bad = say("See https://made.up/never.")
        ans = self.ask(self.multi_turns(bad, bad))
        self.assertEqual((ans.citations, ans.unverified, ans.revised), ([], ["https://made.up/never"], True))
        self.assertEqual(len(self.backend.calls), 7)

    def test_answer_without_links_gets_one_revision(self):
        ans = self.ask(self.multi_turns(say("It returns counts."), say("It returns counts, I think.")))
        self.assertEqual((ans.citations, ans.unverified, ans.revised), ([], [], True))
        self.assertIn("cites no link", self.backend.calls[6]["messages"][0]["text"])

    def test_researcher_hitting_the_budget_is_reported(self):
        looping = call(("list_sources", {}))
        ans = self.ask([say('["one"]'), looping, looping, say("answer"), say("answer")], max_steps=1)
        self.assertEqual(ans.stopped, "max_steps")

    def test_single_mode_is_one_agent_with_tools(self):
        ans = self.ask([call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})),
                        say(f"It returns counts: {self.fn_url}")], mode="single")
        self.assertEqual((ans.mode, ans.tasks, ans.citations, ans.revised), ("single", [self.Q], [self.fn_url], False))
        self.assertEqual(len(self.backend.calls), 2)
        self.assertEqual(len(self.backend.calls[0]["tools"]), len(self.tools))

    def test_single_mode_revision_lists_retrieved_links(self):
        ans = self.ask([call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"})),
                        say("It returns counts."), say(f"It returns counts: {self.fn_url}")], mode="single")
        self.assertEqual((ans.citations, ans.revised), ([self.fn_url], True))
        self.assertIn(f"- {self.fn_url}", self.backend.calls[2]["messages"][0]["text"])

    def test_single_mode_revision_sees_the_tool_results(self):
        self.ask([call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"}), ("no_such_tool", {})),
                  say("It returns counts."), say(f"It returns counts: {self.fn_url}")], mode="single")
        prompt = self.backend.calls[2]["messages"][0]["text"]
        self.assertIn("Tool results:", prompt)
        self.assertIn("lookup_imoab_function", prompt)
        self.assertIn('"signature"', prompt)
        self.assertNotIn("no_such_tool", prompt)   # failed calls are not evidence

    def test_single_mode_out_of_budget_writes_from_the_tool_results(self):
        looping = call(("lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"}))
        ans = self.ask([looping, looping, say(f"It returns counts: {self.fn_url}")], mode="single", max_steps=1)
        self.assertEqual((ans.stopped, ans.citations, ans.revised), ("max_steps", [self.fn_url], True))
        self.assertIn('"signature"', self.backend.calls[2]["messages"][0]["text"])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self.ask([], mode="swarm")

    def test_backend_error_propagates(self):
        with self.assertRaises(BackendError):
            self.ask([BackendError("refused")])

    def test_trace_covers_every_role_and_usage_is_summed(self):
        turns = self.multi_turns(say(f"answer {self.fn_url}"))
        for t in turns:
            t.usage = {"input_tokens": 1}
        trace = Trace()
        ans = self.ask(turns, trace=trace)
        self.assertEqual(ans.usage, {"input_tokens": 6})
        roles = [e["role"] for e in trace.events if e["event"] == "model"]
        self.assertEqual(roles, ["planner", "researcher", "researcher", "researcher", "researcher", "writer"])
        self.assertEqual(trace.events[-1]["event"], "answer")
        self.assertEqual(trace.events[-1]["citations"], [self.fn_url])


if __name__ == "__main__":
    unittest.main()
