"""Answer a question with retrieved context, using any OpenAI-compatible endpoint.

The same code talks to every stage of testing (see docs/TESTING.md):
    KB_LLM_URL=mock                                    no model; canned cited answer
    KB_LLM_URL=http://localhost:11434/v1               Ollama on a laptop (gemma3:1b / 4b)
    KB_LLM_URL=https://generativelanguage.googleapis.com/v1beta/openai
                                                       Gemma hosted by Google AI Studio
    KB_LLM_URL=http://gpu-node:8000/v1                 vLLM on a GPU node
with KB_LLM_MODEL naming the model and KB_LLM_API_KEY when the endpoint needs one.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .store import Hit

SYSTEM_PROMPT = """You are an assistant for {domain_desc}
Answer ONLY from the numbered context passages. Cite every factual claim with its
passage number in square brackets, e.g. [2]; never cite a number that is not in
the context and never invent references. If the passages do not contain the
answer, say you don't know and suggest where to ask. Show shell commands
(create_newcase, xmlchange, case.submit, ...) in code blocks but never claim to
have run them. Mention the E3SM version a passage comes from when it matters."""


def format_context(hits: list[Hit], max_chars: int | None = None) -> str:
    """Numbered passages for the prompt. Truncation matches the chunker's cap, so a
    chunk that retrieval scored is shown in full; only a chunk made of one over-long
    line, which the chunker cannot split, is cut."""
    from .chunking import MAX_CHARS

    max_chars = max_chars or MAX_CHARS
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[{i}] {c.title} | {c.cite}\n{c.text[:max_chars]}")
    return "\n\n".join(blocks)


def _mock_reply(messages: list[dict]) -> str:
    """Deterministic stand-in for a model: quote the first context passage and cite it.
    Lets the whole pipeline (prompt, call, citation checks) run with no model at all."""
    m = re.search(r"^\[1\] [^\n]*\n(.+?)(?:\n\n\[2\]|\n\nQuestion:)",
                  messages[-1]["content"], re.S | re.M)
    if not m:
        return "The provided context does not contain this information."
    first = " ".join(m.group(1).split())[:300]
    return f"(mock model) According to the first passage: {first} [1]"


def chat(messages: list[dict], url: str | None = None, model: str | None = None,
         temperature: float = 0.1, max_tokens: int = 1200) -> str:
    url = url or os.environ.get("KB_LLM_URL", "http://localhost:8000/v1")
    if url == "mock":
        return _mock_reply(messages)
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


def generate(question: str, hits: list[Hit], domain_desc: str, **kw) -> str:
    """The model's raw answer (with [n] citations), no source list appended."""
    system = SYSTEM_PROMPT.format(domain_desc=domain_desc)
    user = f"Context:\n{format_context(hits)}\n\nQuestion: {question}"
    if os.environ.get("KB_LLM_MERGE_SYSTEM"):
        # Some chat templates (e.g. older Gemma) reject a separate system role.
        messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
    else:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return chat(messages, **kw)


def citations(text: str) -> list[int]:
    """Passage numbers cited as [n] or [n, m] in an answer."""
    out = []
    for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        out.extend(int(x) for x in re.split(r"\s*,\s*", grp))
    return out


def answer(question: str, hits: list[Hit], domain_desc: str, **kw) -> str:
    text = generate(question, hits, domain_desc, **kw)
    # List only the passages the answer actually cites, so every source shown backs a claim.
    cited = sorted({n for n in citations(text) if 1 <= n <= len(hits)})
    if not cited:
        return f"{text}\n\n(No sources cited.)"
    refs = "\n".join(f"[{n}] {hits[n - 1].chunk.cite}"
                     + (f" {hits[n - 1].chunk.url}" if hits[n - 1].chunk.url else "") for n in cited)
    return f"{text}\n\nSources:\n{refs}"
