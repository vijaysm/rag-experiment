import json
from collections import Counter

from agent_fakes import IndexedCase, ScriptedBackend, call, say
from kb_assistant.agent.loop import Trace
from kb_assistant.agent.orchestrator import SINGLE_SYSTEM, answer_question
from kb_assistant.sft import (build_dataset, chat_tools, load_holdout, load_holdout_terms, norm_question, split_of, trace_example,
                              ungrounded, write_jsonl)

QUESTION = "What does mbsize report?"


class TraceCase(IndexedCase):
    def setUp(self):
        super().setUp()
        self.url = self.tools["lookup_tool"]("mbsize")["url"]

    def run_trace(self, turns, mode="single", **kwargs):
        trace = Trace()
        answer_question(QUESTION, ScriptedBackend(turns), self.tools, mode=mode, trace=trace, **kwargs)
        return json.loads(json.dumps(trace.events, default=str))  # as read back from a file

    def single(self, answer=None):
        return self.run_trace([call(("lookup_tool", {"name": "mbsize"}, "toolu_9"), text="Looking it up."),
                               say(answer or f"mbsize prints sizes ({self.url}).")])


class TraceExampleTest(TraceCase):
    def test_single_agent_trace_becomes_one_conversation(self):
        events = self.single()
        ex, reason = trace_example(events, "run1")
        self.assertEqual(reason, "")
        self.assertEqual((ex["id"], ex["origin"], ex["category"]), ("trace-run1", "trace", "single"))
        system, user, request, result, final = ex["messages"]
        self.assertEqual(system, {"role": "system", "content": SINGLE_SYSTEM})
        self.assertEqual(user, {"role": "user", "content": QUESTION})
        self.assertEqual(request, {"role": "assistant", "content": "Looking it up.", "tool_calls": [{
            "id": "call_1", "type": "function", "function": {"name": "lookup_tool", "arguments": {"name": "mbsize"}}}]})
        tool_event = next(e for e in events if e["event"] == "tool")
        self.assertEqual(result, {"role": "tool", "tool_call_id": "call_1", "content": tool_event["content"]})
        self.assertEqual(final, {"role": "assistant", "content": f"mbsize prints sizes ({self.url})."})
        self.assertEqual(ungrounded(ex), [])

    def test_multi_agent_trace_keeps_researcher_tool_turns_and_the_final_answer(self):
        events = self.run_trace([
            say('["what mbsize does", "where mbsize is implemented"]'),
            call(("lookup_tool", {"name": "mbsize"})), say("notes one"),
            call(("list_tools", {}), ("lookup_tool", {"name": "mbsize"})), say("notes two"),
            say(f"mbsize prints sizes ({self.url})."),
        ], mode="multi")
        ex, reason = trace_example(events, "run2")
        self.assertEqual(reason, "")
        self.assertEqual(ex["category"], "multi")
        self.assertEqual([m["role"] for m in ex["messages"]],
                         ["system", "user", "assistant", "tool", "assistant", "tool", "tool", "assistant"])
        ids = [c["id"] for m in ex["messages"] if m.get("tool_calls") for c in m["tool_calls"]]
        self.assertEqual(ids, ["call_1", "call_2", "call_3"])
        self.assertEqual([m["tool_call_id"] for m in ex["messages"] if m["role"] == "tool"], ids)
        self.assertEqual(ex["messages"][-1]["content"], f"mbsize prints sizes ({self.url}).")

    def test_trace_with_an_unverified_link_is_rejected(self):
        bad = "mbsize, see https://example.org/made-up."
        events = self.run_trace([call(("lookup_tool", {"name": "mbsize"})), say(bad), say(bad)])
        self.assertEqual(trace_example(events, "r"), (None, "unverified"))

    def test_trace_without_citations_is_rejected(self):
        events = self.run_trace([call(("lookup_tool", {"name": "mbsize"})), say("no links"), say("no links")])
        self.assertEqual(trace_example(events, "r"), (None, "uncited"))

    def test_trace_that_ran_out_of_budget_is_rejected(self):
        events = self.run_trace([call(("lookup_tool", {"name": "mbsize"})), call(("list_tools", {})),
                                 say(f"mbsize ({self.url}).")], max_steps=1)
        self.assertEqual(trace_example(events, "r"), (None, "stopped"))

    def test_unfinished_or_empty_trace_is_rejected(self):
        events = self.single()
        self.assertEqual(trace_example(events[:-1], "r"), (None, "no_answer"))
        self.assertEqual(trace_example([], "r"), (None, "no_answer"))

    def test_trace_missing_a_tool_result_is_rejected(self):
        events = [e for e in self.single() if e["event"] != "tool"]
        self.assertEqual(trace_example(events, "r"), (None, "malformed"))

    def test_events_that_are_not_objects_are_rejected(self):
        self.assertEqual(trace_example(["x", 3], "r"), (None, "malformed"))

    def test_answer_link_absent_from_the_kept_tool_results_is_rejected(self):
        events = self.single()
        for e in events:
            if e["event"] == "tool":
                e["content"] = e["content"][:60] + "\n... [truncated]"
        self.assertEqual(trace_example(events, "r"), (None, "ungrounded"))


    def test_answer_with_a_link_the_check_cannot_verify_is_rejected(self):
        for answer in (f"mbsize ({self.url}); see github.com/SNL/moab/tools.",
                       f"mbsize ({self.url}); see HTTPS://example.org/a.",
                       f"mbsize ({self.url}); see ftp://example.org/a.",
                       f"mbsize ({self.url}); see www.example.org.",
                       f"mbsize ({self.url}); see [the guide](docs/guide.md).",
                       f"mbsize: {self.url}(v2)/other",
                       f"mbsize: {self.url}'s-page"):
            self.assertEqual(trace_example(self.single(answer), "r"), (None, "ungrounded"), answer)

    def test_file_names_and_wrapped_links_are_not_taken_for_unverified_links(self):
        answer = (f"`mbsize` is built from `tools/size.cpp` in driver-moab/main; see [size.cpp:12]({self.url}), "
                  f"<{self.url}> and **{self.url}**.")
        self.assertEqual(trace_example(self.single(answer), "r")[1], "")

    def test_trace_with_a_failed_tool_call_is_rejected(self):
        events = self.run_trace([call(("lookup_tool", {"nme": "mbsize"})), call(("lookup_tool", {"name": "mbsize"})),
                                 say(f"mbsize prints sizes ({self.url}).")])
        self.assertTrue(any(e.get("is_error") for e in events if e["event"] == "tool"))
        self.assertEqual(trace_example(events, "r"), (None, "tool_error"))


class DatasetTest(TraceCase):
    def trace_file(self, name="run1"):
        path = self.base / f"{name}.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in self.single()))
        return path

    def test_records_carry_tools_split_and_string_arguments(self):
        records, counts = build_dataset(self.store, "moab", self.tools, traces=[self.trace_file()])
        tools = chat_tools(self.tools)
        for rec in records:
            self.assertEqual(list(rec), ["id", "origin", "category", "split", "messages", "tools"])
            self.assertEqual(rec["tools"], tools)
            self.assertIn(rec["split"], ("train", "val"))
            for m in rec["messages"]:
                for c in m.get("tool_calls", []):
                    self.assertIsInstance(json.loads(c["function"]["arguments"]), dict)
        self.assertEqual(records[-1]["id"], "trace-run1")
        self.assertEqual(counts["kept:trace:single"], 1)
        kept = sum(n for key, n in counts.items() if key.startswith("kept:"))
        self.assertEqual(kept, len(records))
        self.assertEqual(Counter(f"kept:{r['origin']}:{r['category']}" for r in records),
                         Counter({k: n for k, n in counts.items() if k.startswith("kept:")}))

    def test_object_arguments(self):
        records, _ = build_dataset(self.store, "moab", self.tools, arguments="object")
        args = [c["function"]["arguments"] for r in records for m in r["messages"] for c in m.get("tool_calls", [])]
        self.assertTrue(args)
        self.assertTrue(all(isinstance(a, dict) for a in args))

    def test_held_out_questions_are_dropped_whatever_their_case_and_spacing(self):
        records, _ = build_dataset(self.store, "moab", self.tools)
        target = records[0]
        question = target["messages"][1]["content"]
        path = self.base / "eval.yaml"
        path.write_text(json.dumps([{"id": "q1", "question": "  " + question.upper().replace(" ", "   ")},
                                    {"id": "q2", "question": QUESTION + "\n"}]))
        held = load_holdout([path])
        self.assertEqual(held, {norm_question(question), norm_question(QUESTION)})
        records2, counts = build_dataset(self.store, "moab", self.tools, traces=[self.trace_file()], holdout=held)
        self.assertEqual(len(records2), len(records) - 1)
        self.assertNotIn(target["id"], {r["id"] for r in records2})
        self.assertNotIn("trace-run1", {r["id"] for r in records2})
        self.assertEqual(counts["dropped:held_out"], 2)

    def test_no_facts_gives_only_trace_examples(self):
        records, _ = build_dataset(self.store, "moab", self.tools, traces=[self.trace_file()], facts=False)
        self.assertEqual([r["id"] for r in records], ["trace-run1"])

    def test_unreadable_and_rejected_traces_are_counted(self):
        broken = self.base / "broken.jsonl"
        broken.write_text('{"event": "prompt"}\n{not json\n')
        empty = self.base / "empty.jsonl"
        empty.write_text("")
        records, counts = build_dataset(self.store, "moab", self.tools, facts=False,
                                        traces=[broken, empty, self.base / "missing.jsonl"])
        self.assertEqual(records, [])
        self.assertEqual(counts["dropped:unreadable_trace"], 2)
        self.assertEqual(counts["dropped:no_answer"], 1)

    def test_two_traces_with_the_same_name_keep_one(self):
        other = self.base / "sub"
        other.mkdir()
        (other / "run1.jsonl").write_text(self.trace_file().read_text())
        records, counts = build_dataset(self.store, "moab", self.tools, facts=False,
                                        traces=[self.trace_file(), other / "run1.jsonl"])
        self.assertEqual(len(records), 1)
        self.assertEqual(counts["dropped:duplicate_id"], 1)

    def test_the_same_question_in_two_traces_is_kept_once(self):
        (self.base / "run2.jsonl").write_text(self.trace_file().read_text().replace(QUESTION, QUESTION.upper()))
        records, counts = build_dataset(self.store, "moab", self.tools, facts=False,
                                        traces=[self.trace_file(), self.base / "run2.jsonl"])
        self.assertEqual([r["id"] for r in records], ["trace-run1"])
        self.assertEqual(counts["dropped:duplicate_question"], 1)

    def test_held_out_question_differing_in_punctuation_is_dropped(self):
        path = self.base / "eval.yaml"
        path.write_text(json.dumps([{"id": "q1", "question": "what does `mbsize` report"}]))
        records, counts = build_dataset(self.store, "moab", self.tools, facts=False, traces=[self.trace_file()],
                                        holdout=load_holdout([path]))
        self.assertEqual(records, [])
        self.assertEqual(counts["dropped:held_out"], 1)

    def test_every_category_with_several_examples_has_a_validation_example(self):
        records, _ = build_dataset(self.store, "moab", self.tools)
        for category in {r["category"] for r in records}:
            members = [r for r in records if r["category"] == category]
            if len(members) > 1:
                self.assertIn("val", {r["split"] for r in members}, category)

    def test_holdout_terms_drop_template_examples_about_the_named_entity(self):
        records, _ = build_dataset(self.store, "moab", self.tools)
        target = next(r for r in records if r["category"] == "tool")
        key = target["id"].split("-", 2)[2]
        path = self.base / "terms.yaml"
        path.write_text(json.dumps([{"id": "q", "question": "Something unrelated?", "expect_text": [key.upper()]}]))
        self.assertIn(key.lower(), load_holdout_terms([path]))
        records2, counts = build_dataset(self.store, "moab", self.tools, holdout_terms=load_holdout_terms([path]))
        self.assertNotIn(target["id"], {r["id"] for r in records2})
        self.assertEqual(counts["dropped:held_out_entity"], 1)

    def test_split_is_stable_and_mostly_train(self):
        ids = [f"tmpl-tool-{n}" for n in range(400)]
        splits = Counter(split_of(i) for i in ids)
        self.assertEqual(set(splits), {"train", "val"})
        self.assertGreater(splits["train"], 5 * splits["val"])
        self.assertEqual([split_of(i) for i in ids], [split_of(i) for i in ids])

    def test_write_jsonl_round_trips(self):
        records, _ = build_dataset(self.store, "moab", self.tools)
        path = self.base / "out.jsonl"
        write_jsonl(records, path)
        lines = path.read_text().splitlines()
        self.assertEqual([json.loads(line) for line in lines], records)
        write_jsonl(build_dataset(self.store, "moab", self.tools)[0], self.base / "again.jsonl")
        self.assertEqual((self.base / "again.jsonl").read_bytes(), path.read_bytes())
