"""Answer a question with retrieved context, using any OpenAI-compatible endpoint.

Point it at an open-weight model served on a GPU node, e.g.
    vllm serve google/gemma-... --port 8000
    export KB_LLM_URL=http://gpu-node:8000/v1 KB_LLM_MODEL=google/gemma-...
"""

from __future__ import annotations

import json
import os
import urllib.request

from .store import Hit

SYSTEM_PROMPT = """You are an assistant for {domain_desc}
Answer ONLY from the numbered context passages. Cite every factual claim with its
passage number in square brackets, e.g. [2]. If the passages do not contain the
answer, say you don't know and suggest where to ask. Show shell commands
(create_newcase, xmlchange, case.submit, ...) in code blocks but never claim to
have run them. Mention the E3SM version a passage comes from when it matters."""


def format_context(hits: list[Hit], max_chars: int = 2500) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        where = f"{c.path}:{c.start_line}-{c.end_line}" if c.kind != "paper" else c.title
        ver = f" (version {c.version})" if c.version else ""
        blocks.append(f"[{i}] {c.title} | {where}{ver}\n{c.text[:max_chars]}")
    return "\n\n".join(blocks)


def chat(messages: list[dict], url: str | None = None, model: str | None = None,
         temperature: float = 0.1, max_tokens: int = 1200) -> str:
    url = url or os.environ.get("KB_LLM_URL", "http://localhost:8000/v1")
    model = model or os.environ.get("KB_LLM_MODEL", "default")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("KB_LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "messages": messages, "temperature": temperature,
                         "max_tokens": max_tokens}).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def answer(question: str, hits: list[Hit], domain_desc: str, **kw) -> str:
    system = SYSTEM_PROMPT.format(domain_desc=domain_desc)
    user = f"Context:\n{format_context(hits)}\n\nQuestion: {question}"
    if os.environ.get("KB_LLM_MERGE_SYSTEM"):
        # Some chat templates (e.g. older Gemma) reject a separate system role.
        messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
    else:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = chat(messages, **kw)
    refs = "\n".join(f"[{i}] {h.chunk.url or h.chunk.path}" for i, h in enumerate(hits, 1))
    return f"{text}\n\nSources:\n{refs}"
