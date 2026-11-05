"""Split documents and source files into retrievable chunks with line ranges."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

MAX_LINES = 120  # hard cap per chunk; long sections are windowed
OVERLAP = 10
MAX_TOKENS = 600  # target token budget per chunk when tokenizer available
TOKEN_OVERLAP = 50


@dataclass
class Chunk:
    domain: str
    source: str
    kind: str  # doc | code | config | paper | fact
    path: str
    title: str
    text: str
    start_line: int = 1
    end_line: int = 1
    url: str = ""
    version: str = ""
    acl_group: str = "public"
    meta: dict = field(default_factory=dict)

    @property
    def cite(self) -> str:
        """Human-readable citation: the paper reference, or repo path + lines + version."""
        if self.meta.get("citation"):
            page = f", p.{self.meta['page']}" if self.meta.get("page") else ""
            return self.meta["citation"] + page
        lines = f" L{self.start_line}-{self.end_line}" if self.end_line > self.start_line else f" L{self.start_line}"
        ver = f" @ {self.version}" if self.version else ""
        return f"{self.source}: {self.path}{lines}{ver}"

    @property
    def id(self) -> str:
        key = f"{self.domain}|{self.source}|{self.path}|{self.start_line}|{self.title}"
        return hashlib.sha1(key.encode()).hexdigest()[:16]


@dataclass
class Span:
    title: str
    start: int  # 1-based inclusive
    end: int  # 1-based inclusive


def _window(start: int, end: int, title: str) -> list[Span]:
    """Break [start, end] into MAX_LINES windows with OVERLAP."""
    if end - start + 1 <= MAX_LINES:
        return [Span(title, start, end)]
    spans, s, part = [], start, 1
    while s <= end:
        e = min(s + MAX_LINES - 1, end)
        spans.append(Span(f"{title} (part {part})", s, e))
        if e == end:
            break
        s, part = e - OVERLAP + 1, part + 1
    return spans


def _token_window(lines: list[str], start: int, end: int, title: str) -> list[Span]:
    """Token-aware window if tiktoken available, else line-based fallback."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        # If segment is small, keep as one
        total_tokens = sum(len(enc.encode(l)) for l in lines[start-1:end])
        if total_tokens <= MAX_TOKENS:
            return [Span(title, start, end)]
        spans: list[Span] = []
        s = start
        part = 1
        while s <= end:
            tok_count = 0
            e = s
            while e <= end and tok_count + len(enc.encode(lines[e-1])) <= MAX_TOKENS:
                tok_count += len(enc.encode(lines[e-1]))
                e += 1
            if e == s:  # single long line
                e = s + 1
            e = min(e - 1, end) if e > s else s
            if e < s:
                e = s
            t = title if part == 1 else f"{title} (part {part})"
            spans.append(Span(t, s, e))
            if e >= end:
                break
            # overlap in tokens: walk back
            ov = 0
            back = e
            while back > s and ov < TOKEN_OVERLAP:
                ov += len(enc.encode(lines[back-1]))
                back -= 1
            s = max(s + 1, back)
            part += 1
            if s > end:
                break
        return spans
    except Exception:
        return _window(start, end, title)


_MD_HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def split_markdown(lines: list[str], doc_title: str) -> list[Span]:
    """One span per heading section, carrying the heading path as its title."""
    heads: list[tuple[int, int, str]] = []  # (line_no, level, text)
    in_fence = False
    fence_char = ""
    for i, line in enumerate(lines, 1):
        m_fence = _FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
        m = None if in_fence else _MD_HEADING.match(line)
        if m:
            heads.append((i, len(m.group(1)), m.group(2)))
    if not heads or heads[0][0] != 1:
        heads.insert(0, (1, 0, doc_title))
    spans: list[Span] = []
    stack: list[tuple[int, str]] = []
    for idx, (ln, level, text) in enumerate(heads):
        while stack and stack[-1][0] >= level and level > 0:
            stack.pop()
        stack.append((level, text))
        end = heads[idx + 1][0] - 1 if idx + 1 < len(heads) else len(lines)
        if end < ln:
            continue
        path = " > ".join(t for _, t in stack)
        # Use token-aware windowing for long sections
        spans.extend(_token_window(lines, ln, end, path))
    return spans


# Fortran program units and C++/Python top-level definitions.
# Extended to cover interface, type, submodule, etc.
_FORTRAN_UNIT = re.compile(
    r"^\s*(?:(?:pure|elemental|recursive|impure|module|non_overridable|generic)\s+)*"
    r"(?:(?:integer|real|logical|character|type\s*\([^)]*\)|double\s+precision|class\s*\([^)]*\))[^!]*?\s+)?"
    r"(subroutine|function|module|program|interface|type|submodule)\s+(\w+)",
    re.IGNORECASE,
)
_FORTRAN_NOT_UNIT = re.compile(r"^\s*(end\s+(interface|type|submodule)\b|module\s+procedure\b)", re.IGNORECASE)
_PY_DEF = re.compile(r"^(?:async\s+)?(def|class)\s+(\w+)")
_CPP_DEF = re.compile(r"^[A-Za-z_][\w:<>,\s\*&]*?\b(\w+)\s*\([^;]*\)\s*(?:const)?\s*\{?\s*$")


def split_code(lines: list[str], lang: str, file_title: str) -> list[Span]:
    """Split at program-unit boundaries; fall back to fixed windows."""
    starts: list[tuple[int, str]] = []
    for i, line in enumerate(lines, 1):
        if lang == "fortran":
            if _FORTRAN_NOT_UNIT.match(line):
                continue
            m = _FORTRAN_UNIT.match(line)
            if m:
                kind = m.group(1).lower()
                # Skip ambiguous "type(" declarations that aren't definitions
                if kind == "type" and "(" in line and "type(" in line.lower().split(kind, 1)[0]:
                    continue
                starts.append((i, f"{kind} {m.group(2)}"))
        elif lang == "python":
            m = _PY_DEF.match(line)
            if m:
                starts.append((i, f"{m.group(1)} {m.group(2)}"))
        elif lang == "cpp":
            m = _CPP_DEF.match(line)
            if m and not line.startswith((" ", "\t", "#")):
                starts.append((i, m.group(1)))
    if not starts:
        return _token_window(lines, 1, len(lines), file_title)
    spans: list[Span] = []
    if starts[0][0] > 1:
        spans.extend(_token_window(lines, 1, starts[0][0] - 1, f"{file_title} (header)"))
    for idx, (ln, name) in enumerate(starts):
        end = starts[idx + 1][0] - 1 if idx + 1 < len(starts) else len(lines)
        spans.extend(_token_window(lines, ln, end, f"{file_title}: {name}"))
    return spans


def language_of(path: str) -> str:
    p = path.lower()
    if p.endswith((".f90", ".f", ".f95", ".f03", ".f08", ".ftn")):
        return "fortran"
    if p.endswith(".py"):
        return "python"
    if p.endswith((".cpp", ".hpp", ".cc", ".h", ".cxx", ".hh")):
        return "cpp"
    if p.endswith((".h", ".c")):
        return "cpp"
    if p.endswith(".md"):
        return "markdown"
    if p.endswith(".xml"):
        return "xml"
    return "text"


def split_file(lines: list[str], path: str, title: str) -> tuple[str, list[Span]]:
    """Return (kind, spans) for a repository file."""
    lang = language_of(path)
    if lang == "markdown":
        return "doc", split_markdown(lines, title)
    if lang in ("fortran", "python", "cpp"):
        return "code", split_code(lines, lang, title)
    if lang == "xml":
        return "config", _window(1, len(lines), title)
    return "code", _window(1, len(lines), title)


def enrich_text(path: str, title: str, body: str) -> str:
    """Prepend file path context to chunk body for better retrieval.
    Keeps body intact for citation but adds breadcrumb for embedders."""
    # Only for non-fact kinds where title alone is ambiguous
    if title and title != path:
        return f"File: {path} | Section: {title}\n{body}"
    return body
