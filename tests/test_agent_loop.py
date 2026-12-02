import json
import unittest

from agent_fakes import IndexedCase, ScriptedBackend, call, say
from kb_assistant.agent.loop import Trace, run_agent
from kb_assistant.agent.tools import Evidence


class RunAgentTest(IndexedCase):
    def run_agent(self, turns, **kw):
        self.backend = ScriptedBackend(turns)
        self.evidence = Evidence()
        return run_agent(self.backend, "SYSTEM", "What does mbsize do?", self.tools, self.evidence, **kw)

    def test_tool_call_then_answer(self):
        res = self.run_agent([call(("lookup_tool", {"name": "mbsize"})), say("It reports sizes.")])
        self.assertEqual((res.text, res.steps, res.stopped), ("It reports sizes.", 2, "done"))
        first, second = self.backend.calls
        self.assertEqual(first["system"], "SYSTEM")
        self.assertEqual(first["messages"], [{"role": "user", "text": "What does mbsize do?"}])
        self.assertEqual(len(first["tools"]), len(self.tools))
        self.assertEqual([m["role"] for m in second["messages"]], ["user", "assistant", "tool"])
        self.assertIs(second["messages"][1]["turn"].tool_calls[0].arguments["name"], "mbsize")
        (result,) = second["messages"][2]["results"]
        self.assertEqual((result.call_id, result.is_error), ("c0", False))
        self.assertTrue(self.evidence.urls)

    def test_parallel_calls_go_back_in_one_message(self):
        self.run_agent([call(("lookup_tool", {"name": "mbsize"}), ("list_sources", {})), say("done")])
        tool_messages = [m for m in self.backend.calls[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual([r.call_id for r in tool_messages[0]["results"]], ["c0", "c1"])

    def test_error_result_is_passed_back_and_loop_continues(self):
        res = self.run_agent([call(("nope", {})), say("I could not look that up.")])
        self.assertEqual(res.stopped, "done")
        self.assertTrue(self.backend.calls[1]["messages"][2]["results"][0].is_error)

    def test_step_budget_asks_for_an_answer(self):
        looping = call(("list_sources", {}))
        res = self.run_agent([looping, looping, say("Answer from what I have.")], max_steps=2)
        self.assertEqual((res.text, res.stopped, res.steps), ("Answer from what I have.", "done", 3))
        last = self.backend.calls[2]["messages"][-1]
        self.assertEqual(last["role"], "user")
        self.assertIn("budget", last["text"])

    def test_tool_call_after_budget_stops_the_run(self):
        looping = call(("list_sources", {}), text="still looking")
        res = self.run_agent([looping, looping], max_steps=1)
        self.assertEqual((res.stopped, res.text, res.steps), ("max_steps", "still looking", 2))

    def test_usage_is_summed(self):
        a, b = call(("list_sources", {})), say("done")
        a.usage, b.usage = {"input_tokens": 10, "output_tokens": 2}, {"input_tokens": 30, "output_tokens": 5}
        self.assertEqual(self.run_agent([a, b]).usage, {"input_tokens": 40, "output_tokens": 7})

    def test_trace_records_model_and_tool_events(self):
        path = self.base / "trace.jsonl"
        trace = Trace(path)
        self.run_agent([call(("lookup_tool", {"name": "mbsize"})), say("done")], trace=trace, role="researcher")
        trace.write()
        events = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([e["event"] for e in events], ["prompt", "model", "tool", "model"])
        self.assertEqual({e["role"] for e in events}, {"researcher"})
        self.assertEqual(events[0]["user"], "What does mbsize do?")
        self.assertEqual(events[1]["tool_calls"], [{"id": "c0", "name": "lookup_tool", "arguments": {"name": "mbsize"}}])
        self.assertEqual((events[2]["name"], events[2]["is_error"]), ("lookup_tool", False))
        self.assertIn("mbsize", events[2]["content"])
        self.assertEqual(events[3]["text"], "done")

    def test_trace_without_path_only_collects(self):
        trace = Trace()
        trace.add({"event": "x"})
        trace.write()
        self.assertEqual(trace.events, [{"event": "x"}])


if __name__ == "__main__":
    unittest.main()
