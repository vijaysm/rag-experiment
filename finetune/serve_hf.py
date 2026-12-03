"""Minimal OpenAI-compatible chat server for a local Hugging Face model (no vLLM needed).

Serves /v1/chat/completions (text only, no tool calls), /v1/models and /health,
one request at a time, so `kb eval --answers` / `kb ask --mode rag` can score a
base or fine-tuned (merged) model on a GPU node:

    python finetune/serve_hf.py --model work/merged --name ft --port 8000 &
    KB_LLM_URL=http://localhost:8000/v1 KB_LLM_MODEL=ft kb eval --answers eval/e3sm_seed.yaml

Decoding is greedy unless --sample is given, so evals are repeatable. Generation
is plain `model.generate`: fine for evaluating tens to hundreds of questions, not
for serving users (use vLLM for that).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


def chat_response(body: dict, generate: Callable[[list[dict], int, float], tuple[str, int, int]],
                  name: str, max_new_tokens: int) -> dict:
    """OpenAI chat.completion for one request; generate(messages, max_tokens, temperature)
    returns (text, prompt_tokens, completion_tokens)."""
    if body.get("tools"):
        raise ValueError("tool calls are not supported by this server")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    limit = min(int(body.get("max_tokens") or max_new_tokens), max_new_tokens)
    text, n_in, n_out = generate(messages, limit, float(body.get("temperature") or 0.0))
    return {
        "id": f"chatcmpl-{time.time_ns()}", "object": "chat.completion", "created": int(time.time()),
        "model": name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "length" if n_out >= limit else "stop"}],
        "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
    }


def make_handler(generate, name: str, max_new_tokens: int):
    lock = threading.Lock()  # one generation at a time on the GPU

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") in ("/health", "/v1/health"):
                self._send(200, {"status": "ok"})
            elif self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": name, "object": "model"}]})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "not found"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                with lock:
                    t0 = time.time()
                    resp = chat_response(body, generate, name, max_new_tokens)
                    u = resp["usage"]
                    print(f"generated prompt={u['prompt_tokens']} completion={u['completion_tokens']} "
                          f"finish={resp['choices'][0]['finish_reason']} {time.time() - t0:.1f}s", flush=True)
                    self._send(200, resp)
            except (ValueError, TypeError, KeyError) as e:
                self._send(400, {"error": {"message": str(e)}})

        def log_message(self, fmt, *args):  # quiet: one line per request
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return Handler


def hf_generate(model_path: str, dtype: str = "bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype), device_map="cuda"
                                                 if torch.cuda.is_available() else None)
    model.eval()

    def generate(messages, max_tokens, temperature):
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True).to(model.device)
        kw = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        with torch.inference_mode():
            out = model.generate(**ids, max_new_tokens=max_tokens, **kw)
        new = out[0, ids["input_ids"].shape[1]:]
        return tokenizer.decode(new, skip_special_tokens=True).strip(), ids["input_ids"].shape[1], len(new)

    return generate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="HF id or local path (e.g. a merged fine-tune)")
    ap.add_argument("--name", default="local", help="model name clients send (KB_LLM_MODEL)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--sample", action="store_true",
                    help="sample at the request's temperature; default greedy, so evals are repeatable")
    args = ap.parse_args(argv)
    generate = hf_generate(args.model, args.dtype)
    if not args.sample:
        sample = generate
        generate = lambda messages, max_tokens, temperature: sample(messages, max_tokens, 0.0)  # noqa: E731
    server = ThreadingHTTPServer((args.host, args.port), make_handler(generate, args.name, args.max_new_tokens))
    print(f"serving {args.model} as {args.name!r} on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
