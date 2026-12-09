"""A conversation over the index (`kb chat`).

Every turn retrieves fresh passages and answers from them, like `kb ask --mode rag`, so a
small model (or the Sophia fine-tune, trained on that single-turn format) only ever sees
one set of numbered passages. Earlier turns go into the prompt as background, with their
citation numbers removed: those numbers pointed at passages the model no longer sees.

A follow-up ("and in parallel?") makes a poor search query on its own, so before
retrieving, the model rewrites it into a standalone query using the conversation. If the
rewrite fails or looks wrong, the previous question and the new message are searched together.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, TextIO

from . import llm
from .store import Hit, Store

REWRITE_PROMPT = """Rewrite the user's last message as one standalone search query for a
technical knowledge base, using the conversation to fill in what the message refers to.
Keep names, function names, versions and numbers exactly. Reply with the query only."""

_CITE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
HELP = """Commands: /sources  passages retrieved for the last answer
          /reset    forget the conversation
          /quit     leave (or Ctrl-D)"""


@dataclass
class Reply:
    text: str  # the answer with its cited sources listed
    hits: list[Hit]
    query: str  # what was searched


@dataclass
class ChatSession:
    store: Store
    domain_desc: str
    k: int = 8
    embedder: object | None = None
    domain: str | None = None
    acl_groups: list[str] | None = None
    history_turns: int = 4  # earlier (question, answer) pairs kept in the prompt
    rewrite: bool = True
    llm_opts: dict = field(default_factory=dict)  # provider / model for llm.chat
    history: list[tuple[str, str]] = field(default_factory=list)
    last: Reply | None = None

    def reset(self) -> None:
        self.history.clear()
        self.last = None

    def _recent(self) -> list[tuple[str, str]]:
        n = max(self.history_turns, 0)
        return self.history[-n:] if n else []  # history[-0:] would be all of it

    def search_query(self, message: str) -> str:
        if not self.history:
            return message
        fallback = f"{self.history[-1][0]} {message}"
        if not self.rewrite or (os.environ.get("KB_LLM_BASE_URL") or os.environ.get("KB_LLM_URL")) == "mock":
            return fallback
        convo = "\n".join(f"User: {q}\nAssistant: {a[:400]}" for q, a in self.history[-2:])
        try:
            text = llm.chat([{"role": "system", "content": REWRITE_PROMPT},
                             {"role": "user", "content": f"{convo}\n\nLast message: {message}"}],
                            temperature=0.0, max_tokens=200, **self.llm_opts)
        except RuntimeError:
            return fallback
        lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
        query = lines[0].strip("\"'` ").removeprefix("Query:").strip() if lines else ""
        return query if 3 <= len(query) <= 300 else fallback

    def ask(self, message: str) -> Reply:
        """Answer one message. Raises RuntimeError when the model cannot be reached."""
        query = self.search_query(message)
        hits = self.store.search(query, k=self.k, embedder=self.embedder, domain=self.domain,
                                 acl_groups=self.acl_groups)
        raw = llm.generate(message, hits, self.domain_desc, history=self._recent() or None, **self.llm_opts)
        self.history.append((message, _CITE.sub("", raw).strip()[:1500]))
        self.history[:] = self._recent()
        self.last = Reply(llm.with_sources(raw, hits), hits, query)
        return self.last


def repl(session: ChatSession, read: Callable[[str], str] | None = None, out: TextIO | None = None) -> int:
    """Read messages until /quit or end of input; a model error is reported and the chat goes on."""
    read, out = read or input, out or sys.stdout
    print("Ask about the indexed projects; /help for commands.", file=out)
    while True:
        try:
            message = read("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=out)
            return 0
        if not message:
            continue
        if message in ("/quit", "/exit"):
            return 0
        if message == "/help":
            print(HELP, file=out)
        elif message == "/reset":
            session.reset()
            print("(conversation cleared)", file=out)
        elif message == "/sources":
            if not session.last:
                print("(nothing asked yet)", file=out)
                continue
            print(f"searched: {session.last.query}", file=out)
            for n, h in enumerate(session.last.hits, 1):
                print(f"[{n}] {h.chunk.title} | {h.chunk.cite}" + (f" {h.chunk.url}" if h.chunk.url else ""),
                      file=out)
        elif message.startswith("/"):
            print(f"unknown command {message}; /help lists them", file=out)
        else:
            try:
                print("\n" + session.ask(message).text, file=out)
            except RuntimeError as e:
                print(f"error: {e}", file=out)
