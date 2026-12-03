"""finetune/serve_hf.py with a fake model, driven by the real Chat Completions client."""

import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from kb_assistant.agent.backend import BackendError, ToolSpec
from kb_assistant.agent.chat_backend import ChatBackend

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "finetune"))
import serve_hf  # noqa: E402


class ServeHFTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def generate(messages, max_tokens, temperature):
            self.calls.append((messages, max_tokens, temperature))
            return "It is 128 [1].", 42, 5

        server = ThreadingHTTPServer(("127.0.0.1", 0), serve_hf.make_handler(generate, "ft", 64))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.backend = ChatBackend(model="ft", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                   max_tokens=500, temperature=0.1, retries=1)

    def test_chat_round_trip_caps_tokens(self):
        turn = self.backend.complete("SYS", [{"role": "user", "text": "q"}])
        self.assertEqual((turn.text, turn.model, turn.usage), ("It is 128 [1].", "ft",
                                                               {"input_tokens": 42, "output_tokens": 5}))
        self.assertEqual(self.calls, [([{"role": "system", "content": "SYS"}, {"role": "user", "content": "q"}],
                                       64, 0.1)])

    def test_tools_rejected(self):
        spec = ToolSpec("search", "s", {"type": "object", "properties": {}})
        with self.assertRaisesRegex(BackendError, "HTTP 400.*tool calls are not supported"):
            self.backend.complete("", [{"role": "user", "text": "q"}], [spec])


if __name__ == "__main__":
    unittest.main()
