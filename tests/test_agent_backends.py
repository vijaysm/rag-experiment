import importlib.util
import os
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from kb_assistant.agent import anthropic_backend, openai_backend
from kb_assistant.agent.anthropic_backend import AnthropicBackend
from kb_assistant.agent.backend import BackendError, ToolCall, ToolResult, ToolSpec, Turn, backend_from_env
from kb_assistant.agent.openai_backend import OpenAIBackend

SPEC = ToolSpec("search", "Search the index.", {"type": "object", "properties": {"query": {"type": "string"}},
                                                "required": ["query"], "additionalProperties": False})


def needs(sdk):
    return unittest.skipUnless(importlib.util.find_spec(sdk), f"{sdk} SDK not installed")


class FakeEndpoint:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def anthropic_client(*responses):
    endpoint = FakeEndpoint(*responses)
    return NS(beta=NS(messages=endpoint)), endpoint


def a_message(content, stop_reason="end_turn", **kw):
    return NS(content=content, stop_reason=stop_reason, stop_details=kw.get("stop_details"),
              model=kw.get("model", "claude-opus-5-5"),
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=3, cache_creation_input_tokens=None))


class AnthropicBackendTest(unittest.TestCase):
    def test_request_shape(self):
        client, endpoint = anthropic_client(a_message([NS(type="text", text="hi")]))
        turn = AnthropicBackend(client=client).complete("SYS", [{"role": "user", "text": "q"}], [SPEC])
        request = endpoint.requests[0]
        self.assertEqual(request["model"], "claude-opus-5-5")
        self.assertEqual(request["max_tokens"], 16000)
        self.assertEqual(request["output_config"], {"effort": "high"})
        self.assertEqual(request["betas"], ["server-side-fallback-2026-07-01"])
        self.assertEqual(request["fallbacks"], "default")
        self.assertEqual(request["system"], [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}])
        self.assertEqual(request["tools"], [{"name": "search", "description": "Search the index.",
                                             "input_schema": SPEC.parameters}])
        self.assertEqual(request["messages"], [{"role": "user", "content": "q"}])
        self.assertNotIn("thinking", request)
        self.assertNotIn("tool_choice", request)
        self.assertEqual((turn.text, turn.tool_calls, turn.model), ("hi", [], "claude-opus-5-5"))
        self.assertEqual(turn.usage, {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 3})

    def test_no_tools_key_without_tools_and_overrides(self):
        client, endpoint = anthropic_client(a_message([NS(type="text", text="hi")]))
        AnthropicBackend(model="claude-x", effort="low", client=client, max_tokens=99).complete(
            "S", [{"role": "user", "text": "q"}])
        request = endpoint.requests[0]
        self.assertNotIn("tools", request)
        self.assertEqual((request["model"], request["max_tokens"], request["output_config"]),
                         ("claude-x", 99, {"effort": "low"}))

    def test_tool_use_blocks_become_tool_calls(self):
        content = [NS(type="thinking", thinking="..."), NS(type="text", text="Looking. "),
                   NS(type="tool_use", id="tu_1", name="search", input={"query": "x"}),
                   NS(type="text", text="And more.")]
        client, _ = anthropic_client(a_message(content, "tool_use"))
        turn = AnthropicBackend(client=client).complete("S", [{"role": "user", "text": "q"}], [SPEC])
        self.assertEqual(turn.tool_calls, [ToolCall("tu_1", "search", {"query": "x"})])
        self.assertEqual(turn.text, "Looking. And more.")
        self.assertIs(turn.raw, content)

    def test_history_resends_raw_and_groups_tool_results(self):
        raw = [NS(type="tool_use", id="tu_1", name="search", input={})]
        client, endpoint = anthropic_client(a_message([NS(type="text", text="done")]))
        AnthropicBackend(client=client).complete("S", [
            {"role": "user", "text": "q"},
            {"role": "assistant", "turn": Turn("", [], raw=raw)},
            {"role": "tool", "results": [ToolResult("tu_1", "{}"), ToolResult("tu_2", "boom", is_error=True)]},
            {"role": "user", "text": "budget used"},
        ], [SPEC])
        messages = endpoint.requests[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertIs(messages[1]["content"], raw)
        self.assertEqual(messages[2]["content"], [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "{}", "is_error": False},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": "boom", "is_error": True},
            {"type": "text", "text": "budget used"}])

    def test_refusal_and_truncation_raise(self):
        cases = [(a_message([], "refusal", stop_details=NS(category="cyber", explanation="declined")), "cyber"),
                 (a_message([NS(type="text", text="par")], "max_tokens"), "max_tokens"),
                 (a_message([], "pause_turn"), "pause_turn")]
        for response, needle in cases:
            client, _ = anthropic_client(response)
            with self.assertRaisesRegex(BackendError, needle):
                AnthropicBackend(client=client).complete("S", [{"role": "user", "text": "q"}])

    @needs("anthropic")
    def test_api_errors_become_backend_errors(self):
        import anthropic
        error = anthropic.APIConnectionError(request=None)
        client, _ = anthropic_client(error)
        with self.assertRaisesRegex(BackendError, "Anthropic API"):
            AnthropicBackend(client=client).complete("S", [{"role": "user", "text": "q"}])

    @needs("anthropic")
    def test_missing_credentials_are_a_backend_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(BackendError, "ANTHROPIC_API_KEY"):
                AnthropicBackend().complete("S", [{"role": "user", "text": "q"}])

    def test_other_exceptions_are_not_swallowed(self):
        client, _ = anthropic_client(KeyError("bug"))
        with self.assertRaises(KeyError):
            AnthropicBackend(client=client).complete("S", [{"role": "user", "text": "q"}])


def openai_client(*responses):
    endpoint = FakeEndpoint(*responses)
    return NS(responses=endpoint), endpoint


def o_response(output, status="completed", text="", **kw):
    return NS(output=output, status=status, output_text=text, model="gpt-5.3-codex",
              incomplete_details=kw.get("incomplete_details"), error=kw.get("error"),
              usage=NS(input_tokens=7, output_tokens=2, total_tokens=9))


class OpenAIBackendTest(unittest.TestCase):
    def test_request_shape(self):
        client, endpoint = openai_client(o_response([NS(type="message", content=[NS(type="output_text", text="hi")])], text="hi"))
        turn = OpenAIBackend(client=client).complete("SYS", [{"role": "user", "text": "q"}], [SPEC])
        request = endpoint.requests[0]
        self.assertEqual(request["model"], "gpt-5.3-codex")
        self.assertEqual(request["instructions"], "SYS")
        self.assertIs(request["store"], False)
        self.assertEqual(request["include"], ["reasoning.encrypted_content"])
        self.assertEqual(request["input"], [{"role": "user", "content": "q"}])
        self.assertEqual(request["tools"], [{"type": "function", "name": "search", "description": "Search the index.",
                                             "parameters": SPEC.parameters, "strict": False}])
        self.assertNotIn("reasoning", request)
        self.assertEqual((turn.text, turn.tool_calls, turn.model), ("hi", [], "gpt-5.3-codex"))
        self.assertEqual(turn.usage, {"input_tokens": 7, "output_tokens": 2})

    def test_effort_and_no_tools(self):
        client, endpoint = openai_client(o_response([], text="hi"))
        OpenAIBackend(model="m", effort="low", client=client).complete("S", [{"role": "user", "text": "q"}])
        request = endpoint.requests[0]
        self.assertEqual((request["model"], request["reasoning"]), ("m", {"effort": "low"}))
        self.assertNotIn("tools", request)

    def test_function_calls_become_tool_calls(self):
        output = [NS(type="reasoning", id="r1"),
                  NS(type="function_call", call_id="call_1", name="search", arguments='{"query": "x"}'),
                  NS(type="function_call", call_id="call_2", name="search", arguments='{"query": ')]
        client, _ = openai_client(o_response(output))
        turn = OpenAIBackend(client=client).complete("S", [{"role": "user", "text": "q"}], [SPEC])
        self.assertEqual(turn.tool_calls, [ToolCall("call_1", "search", {"query": "x"}),
                                           ToolCall("call_2", "search", '{"query": ')])
        self.assertEqual(turn.raw, output)

    def test_history_resends_output_items_and_tool_outputs(self):
        raw = [NS(type="reasoning", id="r1"), NS(type="function_call", call_id="call_1")]
        client, endpoint = openai_client(o_response([], text="done"))
        OpenAIBackend(client=client).complete("S", [
            {"role": "user", "text": "q"},
            {"role": "assistant", "turn": Turn("", [], raw=raw)},
            {"role": "tool", "results": [ToolResult("call_1", "{}"), ToolResult("call_2", "boom", is_error=True)]},
            {"role": "user", "text": "budget used"},
        ], [SPEC])
        self.assertEqual(endpoint.requests[0]["input"], [
            {"role": "user", "content": "q"}, raw[0], raw[1],
            {"type": "function_call_output", "call_id": "call_1", "output": "{}"},
            {"type": "function_call_output", "call_id": "call_2", "output": "boom"},
            {"role": "user", "content": "budget used"}])

    def test_incomplete_and_failed_raise(self):
        cases = [(o_response([], "incomplete", incomplete_details=NS(reason="max_output_tokens")), "max_output_tokens"),
                 (o_response([], "failed", error=NS(message="server exploded")), "server exploded")]
        for response, needle in cases:
            client, _ = openai_client(response)
            with self.assertRaisesRegex(BackendError, needle):
                OpenAIBackend(client=client).complete("S", [{"role": "user", "text": "q"}])

    def test_refusal_raises(self):
        message = NS(type="message", content=[NS(type="refusal", refusal="I can't help with that")])
        client, _ = openai_client(o_response([message]))
        with self.assertRaisesRegex(BackendError, "declined.*I can't help with that"):
            OpenAIBackend(client=client).complete("S", [{"role": "user", "text": "q"}])

    @needs("openai")
    def test_api_errors_become_backend_errors(self):
        import openai
        client, _ = openai_client(openai.APIConnectionError(request=None))
        with self.assertRaisesRegex(BackendError, "OpenAI API"):
            OpenAIBackend(client=client).complete("S", [{"role": "user", "text": "q"}])


class BackendFromEnvTest(unittest.TestCase):
    def make(self, env, **kw):
        made = {}

        def fake(name):
            def build(**options):
                made.update(options, cls=name)
                return made
            return build

        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(anthropic_backend, "AnthropicBackend", fake("anthropic")), \
                mock.patch.object(openai_backend, "OpenAIBackend", fake("openai")):
            return backend_from_env(**kw)

    def test_defaults_to_anthropic_with_sdk_defaults(self):
        self.assertEqual(self.make({}), {"cls": "anthropic"})

    def test_environment_selects_provider_model_effort_and_base_url(self):
        made = self.make({"KB_LLM_PROVIDER": "OpenAI", "KB_LLM_MODEL": "m1", "KB_LLM_EFFORT": "low",
                          "KB_LLM_BASE_URL": "http://localhost:8000/v1"})
        self.assertEqual(made, {"cls": "openai", "model": "m1", "effort": "low",
                                "base_url": "http://localhost:8000/v1"})

    def test_arguments_override_environment(self):
        made = self.make({"KB_LLM_PROVIDER": "openai", "KB_LLM_MODEL": "m1"}, provider="anthropic", model="m2")
        self.assertEqual(made, {"cls": "anthropic", "model": "m2"})

    def test_prefix_selects_other_variables(self):
        made = self.make({"KB_LLM_PROVIDER": "anthropic", "KB_JUDGE_PROVIDER": "openai", "KB_JUDGE_MODEL": "j"},
                         prefix="KB_JUDGE")
        self.assertEqual(made, {"cls": "openai", "model": "j"})

    def test_unknown_provider(self):
        with self.assertRaisesRegex(BackendError, "unknown provider 'llama'.*anthropic.*openai"):
            self.make({"KB_LLM_PROVIDER": "llama"})

    def test_missing_sdk_names_the_extra(self):
        for provider, module in (("anthropic", "anthropic"), ("openai", "openai")):
            with mock.patch.dict("sys.modules", {module: None}), mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(BackendError, rf"pip install -e '\.\[{provider}\]'"):
                    backend_from_env(provider=provider)

    @needs("openai")
    def test_missing_key_is_a_backend_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(BackendError, "OPENAI_API_KEY"):
                backend_from_env(provider="openai")


if __name__ == "__main__":
    unittest.main()
