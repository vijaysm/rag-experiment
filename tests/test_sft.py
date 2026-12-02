import json
from collections import Counter
from unittest import mock

from agent_fakes import IndexedCase
from kb_assistant.agent.backend import ToolCall
from kb_assistant.agent.orchestrator import SINGLE_SYSTEM, cited_urls
from kb_assistant.agent.tools import Evidence, run_tool, tool_specs
from kb_assistant import sft
from kb_assistant.sft import ABSTAIN, QUESTIONS, chat_tools, fact_examples, ungrounded


def by_id(examples):
    return {e["id"]: e for e in examples}


def tool_messages(example):
    return [m for m in example["messages"] if m["role"] == "tool"]


class ChatToolsTest(IndexedCase):
    def test_schemas_are_the_agent_tool_specs(self):
        specs = tool_specs(self.tools)
        out = chat_tools(self.tools)
        self.assertEqual([t["function"]["name"] for t in out], [s.name for s in specs])
        self.assertEqual(out[0], {"type": "function", "function": {
            "name": specs[0].name, "description": specs[0].description, "parameters": specs[0].parameters}})


class FactExamplesTest(IndexedCase):
    def setUp(self):
        super().setUp()
        self.examples, self.dropped = fact_examples(self.store, "moab", self.tools)

    def test_imoab_function_example_is_a_grounded_tool_conversation(self):
        ex = by_id(self.examples)["tmpl-imoab_function-iMOAB_GetMeshInfo"]
        self.assertEqual((ex["origin"], ex["category"]), ("template", "imoab_function"))
        system, user, request, result, final = ex["messages"]
        self.assertEqual(system, {"role": "system", "content": SINGLE_SYSTEM})
        self.assertEqual(user["role"], "user")
        self.assertIn("iMOAB_GetMeshInfo", user["content"])
        self.assertEqual(request, {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "lookup_imoab_function", "arguments": {"name": "iMOAB_GetMeshInfo"}}}]})
        seen = run_tool(self.tools, ToolCall("x", "lookup_imoab_function", {"name": "iMOAB_GetMeshInfo"}), Evidence())
        self.assertEqual(result, {"role": "tool", "tool_call_id": "call_1", "content": seen.content})
        payload = json.loads(seen.content)
        self.assertEqual(final["role"], "assistant")
        self.assertIn(payload["url"], cited_urls(final["content"]))
        self.assertIn(payload["signature"], final["content"])
        self.assertIn("num_visible_vertices", final["content"])

    def test_one_example_per_fact_and_template(self):
        got = Counter(e["category"] for e in self.examples)
        functions = [f["key"] for f in self.store.list_facts("moab", "imoab_function")]
        with_calls = [f for f in functions if self.tools["find_imoab_calls"](f, "e3sm", 1)["total"]]
        self.assertTrue(with_calls)
        self.assertEqual(got["imoab_function"], len(functions))
        self.assertEqual(got["imoab_calls"], len(with_calls))
        self.assertEqual(got["tool"], len(self.store.list_facts("moab", "tool")))
        self.assertEqual(got["driver_pair"], len(self.store.list_facts("moab", "driver_pair")))
        self.assertEqual(got["abstain"], sum(len(names) for names in ABSTAIN.values()))
        self.assertEqual(len({e["id"] for e in self.examples}), len(self.examples))

    def test_every_answer_link_is_in_a_tool_result_of_the_example(self):
        for ex in self.examples:
            links = cited_urls(ex["messages"][-1]["content"])
            self.assertEqual(ungrounded(ex), [], ex["id"])
            if ex["category"] == "abstain":
                self.assertEqual(links, [], ex["id"])
                self.assertIn('"error"', tool_messages(ex)[0]["content"])
            else:
                self.assertTrue(links, ex["id"])

    def test_call_site_answer_names_file_line_and_routine(self):
        ex = by_id(self.examples)["tmpl-imoab_calls-iMOAB_RegisterApplication"]
        call = ex["messages"][2]["tool_calls"][0]["function"]
        self.assertEqual(call, {"name": "find_imoab_calls", "arguments": {
            "function": "iMOAB_RegisterApplication", "source": "e3sm", "limit": 5}})
        payload = json.loads(tool_messages(ex)[0]["content"])
        site = payload["calls"][0]
        answer = ex["messages"][-1]["content"]
        self.assertIn(site["url"], answer)
        self.assertIn(f"{site['path']}:{site['line']}", answer)
        self.assertIn(site["routine"], answer)

    def test_partial_call_site_list_is_asked_for_as_a_sample(self):
        with mock.patch.object(sft, "CALLS_LIMIT", 1):
            examples = by_id(fact_examples(self.store, "moab", self.tools)[0])
        complete = lambda key: [q.format(key=key) for q in QUESTIONS["imoab_calls"]]
        partial = examples["tmpl-imoab_calls-iMOAB_RegisterApplication"]  # two call sites, one shown
        self.assertEqual(partial["messages"][2]["tool_calls"][0]["function"]["arguments"]["limit"], 1)
        self.assertEqual(len(json.loads(tool_messages(partial)[0]["content"])["calls"]), 1)
        self.assertNotIn(partial["messages"][1]["content"], complete("iMOAB_RegisterApplication"))
        self.assertIn(partial["messages"][1]["content"],
                      [q.format(key="iMOAB_RegisterApplication", n=1) for q in QUESTIONS["imoab_calls_some"]])
        whole = examples["tmpl-imoab_calls-iMOAB_GetMeshInfo"]  # one call site, shown
        self.assertIn(whole["messages"][1]["content"], complete("iMOAB_GetMeshInfo"))

    def test_driver_pair_answers_follow_the_status(self):
        examples = by_id(self.examples)
        both = examples["tmpl-driver_pair-cplcomp_exchange_mod"]["messages"][-1]["content"]
        self.assertIn("driver-moab/main/cplcomp_exchange_mod.F90", both)
        self.assertIn("driver-mct/main/cplcomp_exchange_mod.F90", both)
        moab_only = examples["tmpl-driver_pair-cplcomp_moab_helpers_mod"]["messages"][-1]["content"]
        self.assertIn("no counterpart in driver-mct", moab_only)
        mct_only = examples["tmpl-driver_pair-hdf5_init_workaround"]["messages"][-1]["content"]
        self.assertIn("no counterpart in driver-moab", mct_only)

    def test_tool_answer_lists_parsed_options(self):
        ex = by_id(self.examples)["tmpl-tool-mbsize"]
        payload = json.loads(tool_messages(ex)[0]["content"])
        answer = ex["messages"][-1]["content"]
        self.assertIn(payload["url"], answer)
        for option in payload["options"]:
            self.assertIn(option["flag"], answer)

    def test_two_runs_are_identical(self):
        again, dropped = fact_examples(self.store, "moab", self.tools)
        self.assertEqual(json.dumps(again), json.dumps(self.examples))
        self.assertEqual(dropped, self.dropped)

    def test_truncated_results_are_dropped(self):
        examples, dropped = fact_examples(self.store, "moab", self.tools, max_chars=20)
        self.assertEqual(examples, [])
        self.assertEqual(set(dropped), {"truncated"})
        self.assertEqual(dropped["truncated"], len(self.examples) + sum(self.dropped.values()))


class UngroundedTest(IndexedCase):
    def record(self, answer, content):
        return {"messages": [{"role": "tool", "tool_call_id": "call_1", "content": content},
                             {"role": "assistant", "content": answer}]}

    def test_link_in_a_tool_result_is_grounded(self):
        rec = self.record("See https://x.org/a/b#L3.", json.dumps({"url": "https://x.org/a/b#L3"}))
        self.assertEqual(ungrounded(rec), [])

    def test_prefix_of_a_retrieved_link_is_not_grounded(self):
        rec = self.record("See https://x.org/a/b and https://y.org/z", json.dumps({"url": "https://x.org/a/b#L3"}))
        self.assertEqual(ungrounded(rec), ["https://x.org/a/b", "https://y.org/z"])


class AmbiguousKeyTest(IndexedCase):
    def test_key_indexed_twice_gets_no_example(self):
        store = self.store

        class Twice:
            def __getattr__(self, name):
                return getattr(store, name)

            def list_facts(self, domain, kind, *args, **kwargs):
                rows = store.list_facts(domain, kind, *args, **kwargs)
                return rows + rows[:1] if kind == "tool" else rows

        key = store.list_facts("moab", "tool")[0]["key"]
        plain, _ = fact_examples(store, "moab", self.tools)
        examples, dropped = fact_examples(Twice(), "moab", self.tools)
        self.assertIn(f"tmpl-tool-{key}", by_id(plain))
        self.assertNotIn(f"tmpl-tool-{key}", by_id(examples))
        self.assertEqual(len(examples), len(plain) - 1)
        self.assertEqual(dropped["ambiguous_key"], 1)


class DuplicateDriverStemTest(IndexedCase):
    module = "module seq_timemgr_mod\ncontains\n  subroutine clock_init()\n  end subroutine clock_init\nend module\n"
    extra_files = {
        "e3sm/driver-moab/shr/seq_timemgr_mod.F90": module,
        "e3sm/driver-mct/shr/seq_timemgr_mod.F90": module,
        "e3sm/driver-mct/unit_test/stubs/seq_timemgr_mod.F90": "module seq_timemgr_mod\nend module seq_timemgr_mod\n",
    }

    def test_stem_shared_by_two_files_gets_one_example_naming_both(self):
        examples, dropped = fact_examples(self.store, "moab", self.tools)
        self.assertNotIn("ambiguous_key", dropped)
        matching = [e for e in examples if e["id"] == "tmpl-driver_pair-seq_timemgr_mod"]
        self.assertEqual(len(matching), 1)
        answer = matching[0]["messages"][-1]["content"]
        self.assertIn("exists in both coupler drivers", answer)
        self.assertIn("driver-moab/shr/seq_timemgr_mod.F90", answer)
        self.assertIn("`driver-mct/unit_test/stubs/seq_timemgr_mod.F90` (only in the MCT driver)", answer)
        self.assertEqual(ungrounded(matching[0]), [])


class ComposeTest(IndexedCase):
    def test_tool_list_cites_the_source_of_a_tool_without_a_doc_page(self):
        ex = by_id(fact_examples(self.store, "moab", self.tools)[0])["tmpl-tool_list-tempestremap"]
        url = self.tools["lookup_tool"]("GenerateOfflineMap")["url"]
        self.assertIn(f"[`GenerateOfflineMap`]({url})", ex["messages"][-1]["content"])

    def test_function_answer_names_arguments_that_depend_on_the_build(self):
        payload = dict(self.tools["lookup_imoab_function"]("iMOAB_GetMeshInfo"), conditional_params=["MPI_Comm* comm"])
        self.assertIn("Present only in some build configurations: `MPI_Comm* comm`", sft._imoab_function(payload))
        self.assertNotIn("build configurations", sft._imoab_function(
            self.tools["lookup_imoab_function"]("iMOAB_GetMeshInfo")))

    def test_question_wording_does_not_follow_the_split(self):
        ids = [f"tmpl-tool-{n}" for n in range(400)]
        options = [str(n) for n in range(10)]
        picked = {sft._pick(options, i) for i in ids if sft.split_of(i) == "val"}
        self.assertGreater(len(picked), 5)
