"""Answer a question with retrieved context (`kb ask --mode rag`, `kb eval --answers`).

The model is chosen by the same variables as the agents (agent/backend.py), so
one setting is used everywhere. Every stage of testing (see docs/TESTING.md):
    KB_LLM_URL=mock                                    no model; canned cited answer
    KB_LLM_URL=http://localhost:11434/v1               Ollama on a laptop (gemma3:1b / 4b)
    KB_LLM_URL=https://generativelanguage.googleapis.com/v1beta/openai
                                                       Gemma hosted by Google AI Studio
    KB_LLM_URL=http://gpu-node:8000/v1                 vLLM on a GPU node
    KB_LLM_PROVIDER=alcf (+ ALCF_AI_TOKEN)             ALCF inference service (docs/ALCF_INFERENCE.md)
    KB_LLM_PROVIDER=anthropic | openai                 hosted APIs
with KB_LLM_MODEL naming the model and KB_LLM_API_KEY when an endpoint needs one.
KB_LLM_BASE_URL is the same as KB_LLM_URL.
"""

from __future__ import annotations

import functools

import os
import re

from .store import Hit

SYSTEM_PROMPT = """You are an assistant for {domain_desc}
Answer ONLY from the numbered context passages. Cite every factual claim with its
passage number in square brackets, e.g. [2]; never cite a number that is not in
the context and never invent references. If the passages do not contain the
answer, say you don't know and suggest where to ask. Show shell commands
(create_newcase, xmlchange, case.submit, ...) in code blocks but never claim to
have run them. Mention the E3SM version a passage comes from when it matters."""

@functools.lru_cache(maxsize=1)
def _cl100k():
    """tiktoken's encoding, or None. Loaded once: on a node without internet its first use
    waits for a vocabulary download to fail, which must not repeat on every call."""
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _estimate_tokens(text: str) -> int:
    enc = _cl100k()
    return len(enc.encode(text)) if enc is not None else len(text) // 4


def format_context(hits: list[Hit], max_chars: int | None = None, max_tokens: int | None = None) -> str:
    """Numbered passages for the prompt. Truncation matches the chunker's cap, so a
    chunk that retrieval scored is shown in full; only a chunk made of one over-long
    line, which the chunker cannot split, is cut. An optional token budget stops
    packing passages once it is spent."""
    from .chunking import MAX_CHARS

    max_chars = max_chars or MAX_CHARS
    blocks: list[str] = []
    used = 0
    for i, h in enumerate(hits, 1):
        c = h.chunk
        block = f"[{i}] {c.title} | {c.cite}\n{c.text[:max_chars]}"
        if max_tokens:
            toks = _estimate_tokens(block)
            if used + toks > max_tokens and blocks:
                break
            used += toks
        blocks.append(block)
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
         temperature: float = 0.1, max_tokens: int = 1200, retries: int = 3, provider: str | None = None) -> str:
    """One reply to OpenAI-style messages from the configured model."""
    from .agent.backend import BackendError, backend_from_env, provider_from_env

    url = url or os.environ.get("KB_LLM_BASE_URL") or os.environ.get("KB_LLM_URL")
    if url == "mock":
        return _mock_reply(messages)
    provider = (provider or provider_from_env()).lower()
    if url and provider not in ("chat", "alcf", "openai"):
        provider = "chat"  # an explicit endpoint URL means an OpenAI-compatible server
    try:
        backend = backend_from_env(provider, model)
    except BackendError as e:
        raise RuntimeError(str(e)) from e
    if hasattr(backend, "max_tokens"):  # ChatBackend
        backend.temperature, backend.max_tokens, backend.retries = temperature, max_tokens, retries
        if url and provider == "chat":
            backend.base_url = url.rstrip("/")
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
    try:
        return backend.complete(system, [{"role": "user", "text": user}]).text
    except BackendError as e:
        raise RuntimeError(str(e)) from e


def format_history(history: list[tuple[str, str]]) -> str:
    """Earlier turns of a conversation (`kb chat`), placed before the passages so the model
    can resolve follow-ups ("and in parallel?"); only this turn's passages may be cited."""
    lines = [f"User: {q}\nAssistant: {a}" for q, a in history]
    return ("Earlier in this conversation (background only; cite only the passages below):\n"
            + "\n\n".join(lines) + "\n\n")


def render_messages(question: str, hits: list[Hit], domain_desc: str,
                    history: list[tuple[str, str]] | None = None, max_chars: int | None = None,
                    max_tokens: int | None = None) -> list[dict]:
    """The system and user messages the model sees for a question and its passages. Serving
    (`generate`) and training-data builders (finetune/retriever_raft.py) both use this, so a
    fine-tuned model is trained on exactly the prompt it is served with."""
    system = SYSTEM_PROMPT.format(domain_desc=domain_desc)
    user = (format_history(history) if history else "") + \
        f"Context:\n{format_context(hits, max_chars=max_chars, max_tokens=max_tokens)}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate(question: str, hits: list[Hit], domain_desc: str, history: list[tuple[str, str]] | None = None,
             **kw) -> str:
    """The model's raw answer (with [n] citations), no source list appended. history holds
    earlier (question, answer) pairs of a conversation, oldest first."""
    max_toks = kw.pop("max_context_tokens", None)
    max_chars = kw.pop("max_chars", None)
    system, user = (m["content"] for m in render_messages(question, hits, domain_desc, history,
                                                          max_chars=max_chars, max_tokens=max_toks))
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


def with_sources(text: str, hits: list[Hit]) -> str:
    """The answer followed by the passages it cites."""
    # List only the passages the answer actually cites, so every source shown backs a claim.
    cited = sorted({n for n in citations(text) if 1 <= n <= len(hits)})
    if not cited:
        return f"{text}\n\n(No sources cited.)"
    refs = "\n".join(f"[{n}] {hits[n - 1].chunk.cite}"
                     + (f" {hits[n - 1].chunk.url}" if hits[n - 1].chunk.url else "") for n in cited)
    return f"{text}\n\nSources:\n{refs}"


def answer(question: str, hits: list[Hit], domain_desc: str, **kw) -> str:
    return with_sources(generate(question, hits, domain_desc, **kw), hits)
