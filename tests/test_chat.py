import io
import os
import unittest
from unittest import mock

from test_cli import CliCase

from kb_assistant import chat as chatmod
from kb_assistant.chat import REWRITE_PROMPT, ChatSession, repl
from kb_assistant.store import Store


class FakeModel:
    """Stands in for llm.chat: records every call; rewrite requests get `rewrite`."""

    def __init__(self, answers=("iMOAB_GetMeshInfo returns the counts [1].",), rewrite="iMOAB_GetMeshInfo counts"):
        self.answers, self.rewrite, self.calls = list(answers), rewrite, []

    def __call__(self, messages, **kw):
        self.calls.append((messages, kw))
        if messages[0]["content"] == REWRITE_PROMPT:
            if isinstance(self.rewrite, Exception):
                raise self.rewrite
            return self.rewrite
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def answer_prompts(self):
        return [m[-1]["content"] for m, _ in self.calls if m[0]["content"] != REWRITE_PROMPT]

    def rewrites(self):
        return [m for m, _ in self.calls if m[0]["content"] == REWRITE_PROMPT]


class ChatCase(CliCase):
    def setUp(self):
        super().setUp()
        self.run_kb("ingest")
        env = mock.patch.dict(os.environ, {"KB_LLM_URL": "http://fake/v1"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.model = FakeModel()
        patch = mock.patch.object(chatmod.llm, "chat", self.model)
        patch.start()
        self.addCleanup(patch.stop)
        self.store = Store(self.db)
        self.searched = []
        real = self.store.search

        def search(query, **kw):
            self.searched.append(query)
            return real(query, **kw)

        self.store.search = search

    def session(self, **kw):
        return ChatSession(self.store, "MOAB", k=4, **kw)


class SessionTest(ChatCase):
    def test_first_message_is_searched_as_is_and_answered_with_sources(self):
        s = self.session()
        reply = s.ask("What does iMOAB_GetMeshInfo return?")
        self.assertEqual(self.searched, ["What does iMOAB_GetMeshInfo return?"])
        self.assertEqual(self.model.rewrites(), [])
        self.assertTrue(reply.hits)
        self.assertIn("Sources:\n[1] ", reply.text)
        self.assertNotIn("Earlier in this conversation", self.model.answer_prompts()[0])

    def test_follow_up_is_rewritten_and_sees_the_earlier_turn_without_its_citations(self):
        s = self.session()
        s.ask("What does iMOAB_GetMeshInfo return?")
        reply = s.ask("and the element counts?")
        self.assertEqual(self.searched[-1], "iMOAB_GetMeshInfo counts")
        self.assertEqual(reply.query, "iMOAB_GetMeshInfo counts")
        self.assertIn("Last message: and the element counts?", self.model.rewrites()[0][-1]["content"])
        prompt = self.model.answer_prompts()[-1]
        self.assertIn("User: What does iMOAB_GetMeshInfo return?\nAssistant: iMOAB_GetMeshInfo returns the counts.",
                      prompt)
        self.assertTrue(prompt.index("Earlier in this conversation") < prompt.index("Context:"))
        self.assertTrue(prompt.endswith("Question: and the element counts?"))

    def test_unusable_rewrite_falls_back_to_previous_question_plus_message(self):
        for bad in ("", "x" * 400, RuntimeError("down")):
            with self.subTest(rewrite=bad):
                self.model.rewrite = bad
                s = self.session()
                s.ask("first question")
                s.ask("follow up")
                self.assertEqual(self.searched[-1], "first question follow up")

    def test_rewrite_reply_is_trimmed_to_the_query(self):
        self.model.rewrite = '"Query: iMOAB_GetMeshInfo vertex count"\nbecause ...'
        s = self.session()
        s.ask("q1")
        self.assertEqual(s.ask("q2").query, "iMOAB_GetMeshInfo vertex count")

    def test_no_rewrite_makes_one_model_call_per_message(self):
        s = self.session(rewrite=False)
        s.ask("first question")
        s.ask("follow up")
        self.assertEqual(self.model.rewrites(), [])
        self.assertEqual(len(self.model.calls), 2)
        self.assertEqual(self.searched[-1], "first question follow up")

    def test_mock_model_skips_the_rewrite(self):
        os.environ["KB_LLM_URL"] = "mock"
        s = self.session()
        s.ask("first question")
        s.ask("follow up")
        self.assertEqual(self.model.rewrites(), [])

    def test_history_keeps_the_last_turns_only_and_reset_clears_it(self):
        s = self.session(history_turns=2, rewrite=False)
        for q in ("q1", "q2", "q3", "q4"):
            s.ask(q)
        self.assertEqual([q for q, _ in s.history], ["q3", "q4"])
        prompt = self.model.answer_prompts()[-1]  # q4's: the two turns before it
        self.assertIn("User: q2", prompt)
        self.assertIn("User: q3", prompt)
        self.assertNotIn("User: q1", prompt)
        s.reset()
        self.assertEqual((s.history, s.last), ([], None))

    def test_zero_history_turns_sends_no_history(self):
        s = self.session(history_turns=0, rewrite=False)
        s.ask("q1")
        s.ask("q2")
        self.assertNotIn("Earlier in this conversation", self.model.answer_prompts()[-1])
        self.assertEqual(s.history, [])

    def test_llm_options_reach_every_call(self):
        s = self.session(llm_opts={"model": "ft"})
        s.ask("q1")
        s.ask("q2")
        self.assertTrue(all(kw.get("model") == "ft" for _, kw in self.model.calls))


class ReplTest(ChatCase):
    def run_repl(self, *lines, session=None):
        feed = iter(lines)

        def read(_prompt):
            try:
                return next(feed)
            except StopIteration:
                raise EOFError

        out = io.StringIO()
        code = repl(session or self.session(), read=read, out=out)
        return code, out.getvalue()

    def test_commands_and_a_question(self):
        code, out = self.run_repl("/help", "/sources", "", "What does iMOAB_GetMeshInfo return?",
                                  "/sources", "/bogus", "/reset", "/quit", "never read")
        self.assertEqual(code, 0)
        self.assertIn("/reset    forget", out)
        self.assertIn("(nothing asked yet)", out)
        self.assertIn("iMOAB_GetMeshInfo returns the counts [1].\n\nSources:", out)
        self.assertIn("searched: What does iMOAB_GetMeshInfo return?\n[1] ", out)
        self.assertIn("unknown command /bogus", out)
        self.assertIn("(conversation cleared)", out)
        self.assertEqual(len(self.model.calls), 1)

    def test_model_error_is_reported_and_the_chat_goes_on(self):
        s = self.session()
        with mock.patch.object(chatmod.llm, "generate", side_effect=[RuntimeError("server down"), "ok [1]"]):
            code, out = self.run_repl("q1", "q2", session=s)
        self.assertEqual(code, 0)
        self.assertIn("error: server down", out)
        self.assertIn("ok [1]", out)
        self.assertEqual([q for q, _ in s.history], ["q2"])


class ChatCliTest(CliCase):
    def test_kb_chat_with_the_mock_model(self):
        self.run_kb("ingest")
        answers = iter(["What does iMOAB_GetMeshInfo return?"])

        def read(_prompt):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError

        with mock.patch.dict(os.environ, {"KB_LLM_URL": "mock"}, clear=True), \
                mock.patch("builtins.input", read):
            code, out = self.run_kb("chat", "-k", "3")
        self.assertEqual(code, 0)
        self.assertIn("(mock model) According to the first passage:", out)
        self.assertIn("Sources:\n[1] ", out)

    def test_parser_defaults(self):
        from kb_assistant.cli import build_parser

        a = build_parser().parse_args(["chat"])
        self.assertEqual((a.k, a.history, a.no_rewrite, a.provider, a.model), (8, 4, False, None, None))

    def test_without_an_index_exits_1_and_creates_nothing(self):
        self.db = self.db.with_name("absent.sqlite")
        code, _ = self.run_kb("chat")
        self.assertEqual(code, 1)
        self.assertIn("kb ingest", self.err.getvalue())
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
