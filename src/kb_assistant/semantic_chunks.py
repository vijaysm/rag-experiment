"""Prose chunking by sentences and topic shifts, for sections too long to be one chunk.

A long section is first cut into *units*: sentences (split at sentence punctuation), and
blocks that must stay whole: fenced code, tables, list items, headings, display math.
Units are then grouped into chunks of MIN_CHARS..MAX_CHARS characters, and the cut is
placed where the text on either side is least alike (TextTiling: compare a window of units
before each gap with a window after it). Similarity is lexical by default (cosine of
content-word counts: no model, deterministic, fast); `set_embedder` switches it to
sentence-embedding cosine, the usual "semantic chunking", at the cost of embedding every
unit during ingest.

Chunks keep exact 1-based line ranges for citations. When a sentence boundary falls inside
a line, the line belongs to both neighbouring chunks' ranges, and each chunk carries its
own text (`Span.text`) so the shared line's sentences are not duplicated.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable

MIN_CHARS = 400  # a chunk smaller than this is merged with its neighbour unless it is the last
WINDOW = 2  # units compared on each side of a gap

# A sentence ends at . ! ? (optionally followed by a closing quote or bracket) and whitespace,
# with the next sentence starting with an upper-case letter, digit, quote, bracket or backtick.
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[`*_])")
# Tokens before a period that do not end a sentence.
_ABBREV = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|cf|al|Fig|Figs|Eq|Eqs|Sec|Ref|Refs|No|approx|resp|Dr|Mr|Ms|Prof|"
    r"St|Jr|Sr|Inc|Ltd|Co|Corp|viz|ca|pp|Vol|ch)|\b[A-Z])\.$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE = re.compile(r"^\s*\|")
_HEADING = re.compile(r"^\s*#{1,6}\s")
_MATH = re.compile(r"^\s*\$\$")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_STOP = frozenset("""the and for are but not you all any can had her was one our out has have
this that with from they will would there their what about which when your were been into
than then them these those such also only more most some other its may each over used use
how does where while within onto upon just very via per""".split())


@dataclass
class Unit:
    start: int  # 1-based line of its first character
    end: int  # 1-based line of its last character
    text: str
    whole: bool = False  # a block that stays whole (code, table, list item...)


def _split_sentences(text: str) -> list[str]:
    """Sentences of one paragraph; the pieces concatenate back to the paragraph."""
    out, last = [], 0
    for m in _SENT_END.finditer(text):
        head = text[last:m.start()]
        if _ABBREV.search(head.rstrip("\"')]")):
            continue
        out.append(text[last:m.end()])
        last = m.end()
    out.append(text[last:])
    return [s for s in out if s.strip()]


def units(lines: list[str], start: int, end: int) -> list[Unit]:
    """Units of lines[start..end] (1-based, inclusive). Blank lines separate paragraphs."""
    res: list[Unit] = []
    i = start
    while i <= end:
        line = lines[i - 1]
        if not line.strip():
            i += 1
            continue
        if _FENCE.match(line) or _MATH.match(line):
            closer = _FENCE if _FENCE.match(line) else _MATH
            j = i + 1
            while j <= end and not closer.match(lines[j - 1]):
                j += 1
            j = min(j, end)
            res.append(Unit(i, j, "\n".join(lines[i - 1:j]), True))
            i = j + 1
            continue
        if _TABLE.match(line):
            j = i
            while j + 1 <= end and _TABLE.match(lines[j]):
                j += 1
            res.append(Unit(i, j, "\n".join(lines[i - 1:j]), True))
            i = j + 1
            continue
        if _HEADING.match(line):
            res.append(Unit(i, i, line, True))
            i += 1
            continue
        if _LIST.match(line):
            # A list item with its indented continuation lines.
            j = i
            while (j + 1 <= end and lines[j].strip() and not _LIST.match(lines[j])
                   and (lines[j].startswith((" ", "\t")))):
                j += 1
            res.append(Unit(i, j, "\n".join(lines[i - 1:j]), True))
            i = j + 1
            continue
        # A paragraph: consecutive lines up to a blank line or a block start.
        j = i
        while (j + 1 <= end and lines[j].strip() and not (_FENCE.match(lines[j]) or _TABLE.match(lines[j])
               or _HEADING.match(lines[j]) or _LIST.match(lines[j]) or _MATH.match(lines[j]))):
            j += 1
        res.extend(_paragraph_units(lines, i, j))
        i = j + 1
    return res


def _paragraph_units(lines: list[str], a: int, b: int) -> list[Unit]:
    text = "\n".join(lines[a - 1:b])
    # Line of each character offset, to give every sentence its line range. Count by list
    # element, not by newline: lines converted from HTML may themselves contain newlines.
    line_at = []
    for ln in range(a, b + 1):
        line_at.extend([ln] * (len(lines[ln - 1]) + 1))  # + the joining newline
    out, pos = [], 0
    for sent in _split_sentences(text):
        body = sent.strip()
        lead = len(sent) - len(sent.lstrip())
        s, e = pos + lead, pos + lead + max(len(body) - 1, 0)
        out.append(Unit(line_at[s], line_at[min(e, len(line_at) - 1)], body))
        pos += len(sent)
    return out


# --- similarity ----------------------------------------------------------------------------

def _bag(text: str) -> Counter:
    return Counter(w.lower() for w in _WORD.findall(text) if w.lower() not in _STOP)


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


def lexical_gap_scores(us: list[Unit], window: int = WINDOW) -> list[float]:
    """Similarity across each gap i (between us[i] and us[i+1]), lexical."""
    bags = [_bag(u.text) for u in us]
    out = []
    for i in range(len(us) - 1):
        left = sum(bags[max(0, i - window + 1):i + 1], Counter())
        right = sum(bags[i + 1:i + 1 + window], Counter())
        out.append(_cos(left, right))
    return out


_embedder = None


def set_embedder(embedder) -> None:
    """Use sentence embeddings (an object with .embed(list[str]) -> vectors) for the gap
    similarity; None restores the lexical measure."""
    global _embedder
    _embedder = embedder


def embedding_gap_scores(us: list[Unit], window: int = WINDOW, embed: Callable | None = None) -> list[float]:
    import numpy as np

    embed = embed or _embedder.embed
    vecs = np.asarray(embed([u.text[:2000] for u in us]), dtype=np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    out = []
    for i in range(len(us) - 1):
        left = vecs[max(0, i - window + 1):i + 1].mean(axis=0)
        right = vecs[i + 1:i + 1 + window].mean(axis=0)
        out.append(float(left @ right / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-12)))
    return out


def gap_scores(us: list[Unit]) -> list[float]:
    if _embedder is not None and len(us) > 1:
        try:
            return embedding_gap_scores(us)
        except Exception:  # a failing model must not stop ingest: fall back to words
            pass
    return lexical_gap_scores(us)


# --- grouping ------------------------------------------------------------------------------

def group(us: list[Unit], max_chars: int, min_chars: int = MIN_CHARS,
          scores: list[float] | None = None) -> list[list[Unit]]:
    """Consecutive groups of units, each at most max_chars where possible, cut at the
    least-similar gap among those that keep the group between min_chars and max_chars."""
    if not us:
        return []
    scores = gap_scores(us) if scores is None else scores
    size = [len(u.text) + 1 for u in us]
    groups, a, n = [], 0, len(us)
    while a < n:
        total, b = 0, a
        while b < n and total + size[b] <= max_chars:
            total += size[b]
            b += 1
        if b >= n:  # the rest fits
            groups.append(us[a:n])
            break
        if b == a:  # one unit larger than max_chars: on its own
            groups.append(us[a:a + 1])
            a += 1
            continue
        # Candidate cuts after unit c (a <= c < b) leaving at least min_chars before it.
        run, cands = 0, []
        for c in range(a, b):
            run += size[c]
            if run >= min_chars:
                cands.append(c)
        if not cands:
            cands = [b - 1]
        # Lowest similarity wins; on ties the later cut (a fuller chunk).
        cut = min(cands, key=lambda c: (scores[c], -c))
        groups.append(us[a:cut + 1])
        a = cut + 1
    return groups


def mode() -> str:
    """KB_PROSE_CHUNKING=semantic turns this on for long prose sections; the default, lines,
    keeps fixed line windows. Opt-in until measured on the whole prose corpus: on the MOAB
    docs alone (98 re-chunked sections, 2026-12-11) moab_seed recall was unchanged (24/32)
    and confluence_seed lost one item (9/12 -> 8/12)."""
    return os.environ.get("KB_PROSE_CHUNKING", "lines").strip().lower()
