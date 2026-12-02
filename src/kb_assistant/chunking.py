"""Split documents and source files into retrievable chunks with line ranges."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

MAX_LINES = 120  # hard cap per chunk; long sections are windowed
OVERLAP = 10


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
    def id(self) -> str:
        key = f"{self.domain}|{self.source}|{self.path}|{self.start_line}|{self.title}"
        return hashlib.sha1(key.encode()).hexdigest()[:16]


@dataclass
class Span:
    title: str
    start: int  # 1-based inclusive
    end: int  # 1-based inclusive
    meta: dict = field(default_factory=dict)  # copied into Chunk.meta


def _window(start: int, end: int, title: str, meta: dict | None = None) -> list[Span]:
    """Break [start, end] into MAX_LINES windows with OVERLAP."""
    meta = meta or {}
    if end - start + 1 <= MAX_LINES:
        return [Span(title, start, end, dict(meta))]
    spans, s, part = [], start, 1
    while s <= end:
        e = min(s + MAX_LINES - 1, end)
        spans.append(Span(f"{title} (part {part})", s, e, dict(meta)))
        if e == end:
            break
        s, part = e - OVERLAP + 1, part + 1
    return spans


_MD_HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")


def split_markdown(lines: list[str], doc_title: str) -> list[Span]:
    """One span per heading section, carrying the heading path as its title."""
    heads: list[tuple[int, int, str]] = []  # (line_no, level, text)
    in_fence = False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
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
        spans.extend(_window(ln, end, path))
    return spans


_DOX_HEADING = re.compile(r"^[\s/*!]*[\\@](page|section|subsection|subsubsection)\s+(\S+)[ \t]*(.*?)\s*$")
_DOX_PAGE = re.compile(r"[\\@]page\s")
_DOX_LEVEL = {"page": 0, "section": 1, "subsection": 2, "subsubsection": 3}


def split_doxygen_guide(text: str) -> list[Span]:
    """One span per \\page, \\section, \\subsection and \\subsubsection of a Doxygen guide file.

    Each span's meta holds the page id and the heading's anchor ("" for the page itself),
    which together locate the section in the published documentation.
    """
    lines = text.splitlines()
    heads: list[tuple[int, int, str, str]] = []  # (line_no, level, id, title)
    for i, line in enumerate(lines, 1):
        m = _DOX_HEADING.match(line)
        if m:
            heads.append((i, _DOX_LEVEL[m.group(1)], m.group(2), m.group(3) or m.group(2)))
    spans: list[Span] = []
    if heads and heads[0][0] > 1:
        spans.extend(_window(1, heads[0][0] - 1, "(preamble)"))
    stack: list[tuple[int, str]] = []
    page = ""
    for idx, (ln, level, ident, title) in enumerate(heads):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        if level == 0:
            page = ident
        end = heads[idx + 1][0] - 1 if idx + 1 < len(heads) else len(lines)
        meta = {"page": page, "anchor": "" if level == 0 else ident}
        spans.extend(_window(ln, end, " > ".join(t for _, t in stack), meta))
    return spans


# Fortran program units and C++/Python top-level definitions.
_FORTRAN_UNIT = re.compile(
    r"^\s*(?:(?:pure|elemental|recursive|impure|module)\s+)*"
    r"(?:(?:integer|real|logical|character|type\s*\([^)]*\)|double\s+precision)[^!]*?\s+)?"
    r"(subroutine|function|module|program)\s+(\w+)",
    re.IGNORECASE,
)
_FORTRAN_NOT_UNIT = re.compile(r"^\s*(end\b|module\s+procedure\b)", re.IGNORECASE)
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
                starts.append((i, f"{m.group(1).lower()} {m.group(2)}"))
        elif lang == "python":
            m = _PY_DEF.match(line)
            if m:
                starts.append((i, f"{m.group(1)} {m.group(2)}"))
        elif lang == "cpp":
            m = _CPP_DEF.match(line)
            if m and not line.startswith((" ", "\t", "#")):
                starts.append((i, m.group(1)))
    if not starts:
        return _window(1, len(lines), file_title)
    spans: list[Span] = []
    if starts[0][0] > 1:
        spans.extend(_window(1, starts[0][0] - 1, f"{file_title} (header)"))
    for idx, (ln, name) in enumerate(starts):
        end = starts[idx + 1][0] - 1 if idx + 1 < len(starts) else len(lines)
        spans.extend(_window(ln, end, f"{file_title}: {name}"))
    return spans


def language_of(path: str) -> str:
    p = path.lower()
    if p.endswith((".f90", ".f", ".f95", ".f03")):
        return "fortran"
    if p.endswith(".py"):
        return "python"
    if p.endswith((".cpp", ".hpp", ".cc", ".h", ".cxx", ".c")):
        return "cpp"
    if p.endswith(".dox"):
        return "doxygen"
    if p.endswith(".md"):
        return "markdown"
    if p.endswith(".xml"):
        return "xml"
    return "text"


def split_file(lines: list[str], path: str, title: str) -> tuple[str, list[Span]]:
    """Return (kind, spans) for a repository file."""
    lang = language_of(path)
    if (lang == "doxygen" or path.lower().endswith(".h")) and any(_DOX_PAGE.search(line) for line in lines):
        return "doc", split_doxygen_guide("\n".join(lines))
    if lang == "markdown":
        return "doc", split_markdown(lines, title)
    if lang in ("fortran", "python", "cpp"):
        return "code", split_code(lines, lang, title)
    if lang == "xml":
        return "config", _window(1, len(lines), title)
    return "code", _window(1, len(lines), title)
