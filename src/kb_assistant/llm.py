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
import time
import urllib.error
import urllib.request

from .store import Hit

SYSTEM_PROMPT = """You are an assistant for {domain_desc}
Answer ONLY from the numbered context passages. Cite every factual claim with its
passage number in square brackets, e.g. [2]; never cite a number that is not in
the context and never invent references. If the passages do not contain the
answer, say you don't know and suggest where to ask. Show shell commands
(create_newcase, xmlchange, case.submit, ...) in code blocks but never claim to
have run them. Mention the E3SM version a passage comes from when it matters."""

MAX_CONTEXT_TOKENS = 3500  # budget for hits before truncation
MAX_HIT_CHARS = 2500


def _estimate_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4


def format_context(hits: list[Hit], max_chars: int = MAX_HIT_CHARS, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    """Token-aware context packing: packs hits until token budget, truncates remainder."""
    blocks: list[str] = []
    used = 0
    for i, h in enumerate(hits, 1):
        c = h.chunk
        # Per-hit char cap
        snippet = c.text[:max_chars]
        if len(c.text) > max_chars:
            snippet += "…"
        block = f"[{i}] {c.title} | {c.cite}\n{snippet}"
        toks = _estimate_tokens(block)
        if used + toks > max_tokens and blocks:
            # Try to fit a truncated version of this hit
            remaining = max_tokens - used
            if remaining < 200:
                break
            # crude truncate by chars proportional to token budget
            budget_chars = remaining * 4
            snippet2 = c.text[: min(max_chars, budget_chars)]
            block2 = f"[{i}] {c.title} | {c.cite}\n{snippet2}…"
            blocks.append(block2)
            break
        blocks.append(block)
        used += toks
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
         temperature: float = 0.1, max_tokens: int = 1200, retries: int = 3) -> str:
    url = url or os.environ.get("KB_LLM_URL", "http://localhost:8000/v1")
    if url == "mock":
        return _mock_reply(messages)
    model = model or os.environ.get("KB_LLM_MODEL", "default")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("KB_LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    payload = json.dumps({"model": model, "messages": messages, "temperature": temperature,
                         "max_tokens": max_tokens}).encode()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url.rstrip("/") + "/chat/completions",
                data=payload,
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            # Retry on 429/5xx
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    raise last_err or RuntimeError("chat failed")


def generate(question: str, hits: list[Hit], domain_desc: str, **kw) -> str:
    """The model's raw answer (with [n] citations), no source list appended."""
    system = SYSTEM_PROMPT.format(domain_desc=domain_desc)
    # Adaptive token budget if caller passes max_context_tokens
    max_toks = int(kw.pop("max_context_tokens", MAX_CONTEXT_TOKENS))
    max_chars = int(kw.pop("max_chars", MAX_HIT_CHARS))
    user = f"Context:\n{format_context(hits, max_chars=max_chars, max_tokens=max_toks)}\n\nQuestion: {question}"
    if os.environ.get("KB_LLM_MERGE_SYSTEM"):
        # Some chat templates (e.g. older Gemma) reject a separate system role.
        messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
    else:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = chat(messages, **kw)
    # Citation hardening: if model produced no citation but hits exist, retry once with stronger nudge
    if hits and not citations(text) and os.environ.get("KB_STRICT_CITATIONS", "1") not in ("0", "false"):
        nudge = user + "\n\nReminder: you MUST cite passage numbers like [1] or [2, 3] for every factual claim."
        messages_nudge = messages[:-1] + [{"role": "user", "content": f"{system}\n\n{nudge}"}] if os.environ.get("KB_LLM_MERGE_SYSTEM") else \
                         [{"role": "system", "content": system}, {"role": "user", "content": nudge}]
        try:
            text2 = chat(messages_nudge, **kw)
            if citations(text2):
                return text2
        except Exception:
            pass
    return text


def citations(text: str) -> list[int]:
    """Passage numbers cited as [n] or [n, m] in an answer."""
    out = []
    for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        out.extend(int(x) for x in re.split(r"\s*,\s*", grp))
    return out


def validate_citations(text: str, k: int) -> tuple[bool, list[int]]:
    """Check all citations are in 1..k. Returns (valid, cited_list)."""
    cited = citations(text)
    valid = bool(cited) and all(1 <= n <= k for n in cited)
    return valid, cited


def answer(question: str, hits: list[Hit], domain_desc: str, **kw) -> str:
    text = generate(question, hits, domain_desc, **kw)
    # List only the passages the answer actually cites, so every source shown backs a claim.
    cited = sorted({n for n in citations(text) if 1 <= n <= len(hits)})
    if not cited:
        return f"{text}\n\n(No sources cited.)"
    refs = "\n".join(f"[{n}] {hits[n - 1].chunk.cite}"
                     + (f" {hits[n - 1].chunk.url}" if hits[n - 1].chunk.url else "") for n in cited)
    return f"{text}\n\nSources:\n{refs}"
