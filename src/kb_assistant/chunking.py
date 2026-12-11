"""Split documents and source files into retrievable chunks with line ranges."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

MAX_LINES = 120  # hard cap per chunk; long sections are windowed
MAX_CHARS = 2400  # and a character cap, for files with long lines (XML, tables); see llm.format_context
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
    def cite(self) -> str:
        """Human-readable citation: the paper reference, or repo path + lines + version."""
        if self.meta.get("citation"):
            page = (f", p.{self.meta['page']}" if self.meta.get("page")
                    else f", part {self.meta['part']}" if self.meta.get("part") else "")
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
    meta: dict = field(default_factory=dict)  # copied into Chunk.meta
    text: str | None = None  # set when the span starts or ends inside a line (sentence chunks)


def span_body(lines: list[str], sp: Span) -> str:
    """The text of a span: its own text when it splits a line, else its lines."""
    return sp.text if sp.text is not None else "\n".join(lines[sp.start - 1 : sp.end])


def _window(start: int, end: int, title: str, lines: list[str] | None = None,
            meta: dict | None = None) -> list[Span]:
    """Break [start, end] into windows of at most MAX_LINES lines and, when the
    text is given, at most MAX_CHARS characters. Windows end on line boundaries so
    line citations stay exact; a single line longer than MAX_CHARS is kept whole.
    Consecutive windows overlap by up to OVERLAP lines (less for short windows)."""
    def size(a: int, b: int) -> int:
        return sum(len(x) + 1 for x in lines[a - 1 : b]) if lines is not None else 0

    if end - start + 1 <= MAX_LINES and size(start, end) <= MAX_CHARS:
        return [Span(title, start, end, dict(meta or {}))]
    spans, s, part = [], start, 1
    while s <= end:
        e = min(s + MAX_LINES - 1, end)
        if lines is not None:
            budget, e = 0, s - 1
            while e < min(s + MAX_LINES - 1, end):
                budget += len(lines[e]) + 1
                if budget > MAX_CHARS and e >= s:
                    break
                e += 1
            e = max(e, s)  # a single over-long line is its own window
        spans.append(Span(f"{title} (part {part})", s, e, dict(meta or {})))
        if e == end:
            break
        overlap = min(OVERLAP, (e - s + 1) // 4)
        nxt = max(e - overlap + 1, s + 1)
        if lines is not None and size(nxt, e + 1) > MAX_CHARS:
            nxt = e + 1  # the next line does not fit after the overlap: start fresh
        s, part = nxt, part + 1
    return spans


def _prose_window(start: int, end: int, title: str, lines: list[str]) -> list[Span]:
    """A prose section as one span when it fits; else, with KB_PROSE_CHUNKING=semantic,
    chunks of whole sentences and blocks cut at topic shifts (see semantic_chunks), and by
    default _window's fixed line windows."""
    from . import semantic_chunks as sc

    size = sum(len(x) + 1 for x in lines[start - 1 : end])
    if sc.mode() != "semantic" or (end - start + 1 <= MAX_LINES and size <= MAX_CHARS):
        return _window(start, end, title, lines)
    us = sc.units(lines, start, end)
    groups = sc.group(us, MAX_CHARS)
    if len(groups) < 2:
        return _window(start, end, title, lines)
    spans: list[Span] = []
    for i, g in enumerate(groups, 1):
        name = f"{title} (part {i})"
        if len(g) == 1 and len(g[0].text) > MAX_CHARS:
            # One block too large for a chunk (a long code listing or table): line windows.
            for k, sp in enumerate(_window(g[0].start, g[0].end, name, lines), 1):
                sp.title = f"{name}.{k}" if sp.title != name else name
                spans.append(sp)
            continue
        spans.append(Span(name, g[0].start, g[-1].end))
    # Where a sentence boundary falls inside a line, the two chunks share that line; give
    # both their own text so the line's sentences are not repeated.
    for a, b, ga, gb in zip(spans, spans[1:], groups, groups[1:]):
        if a.end == b.start:
            a.text = _units_text(ga)
            b.text = _units_text(gb)
    return spans


def _units_text(units) -> str:
    out = []
    for prev, u in zip([None, *units], units):
        out.append(u.text if prev is None else ((" " if prev.end == u.start else "\n") + u.text))
    return "".join(out)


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
        spans.extend(_prose_window(ln, end, path, lines))
    return spans


_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+:.])\1{2,}\s*$")


def split_rst(lines: list[str], doc_title: str) -> list[Span]:
    """reStructuredText (CIME's docs): a heading is a text line underlined with a
    repeated punctuation character; levels follow the order characters first appear."""
    levels: dict[str, int] = {}
    heads: list[tuple[int, int, str]] = []
    for i in range(1, len(lines)):
        text, under = lines[i - 1].rstrip(), lines[i].rstrip()
        m = _RST_UNDERLINE.match(under)
        if not m or not text.strip() or _RST_UNDERLINE.match(text) or len(under) < len(text.strip()):
            continue
        level = levels.setdefault(m.group(1), len(levels) + 1)
        # An overline above the title shares the heading's character.
        start = i - 1 if i >= 2 and lines[i - 2].rstrip() == under else i
        heads.append((start, level, text.strip()))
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
        spans.extend(_prose_window(ln, end, " > ".join(t for _, t in stack), lines))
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
        spans.extend(_window(1, heads[0][0] - 1, "(preamble)", lines))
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
        spans.extend(_window(ln, end, " > ".join(t for _, t in stack), lines, meta))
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
        return _window(1, len(lines), file_title, lines)
    spans: list[Span] = []
    if starts[0][0] > 1:
        spans.extend(_window(1, starts[0][0] - 1, f"{file_title} (header)", lines))
    for idx, (ln, name) in enumerate(starts):
        end = starts[idx + 1][0] - 1 if idx + 1 < len(starts) else len(lines)
        spans.extend(_window(ln, end, f"{file_title}: {name}", lines))
    return spans


def language_of(path: str) -> str:
    p = path.lower()
    if p.endswith((".f90", ".f", ".f95", ".f03", ".f08", ".ftn")):
        return "fortran"
    if p.endswith((".py", ".pyx")):
        return "python"
    if p.endswith((".cpp", ".hpp", ".cc", ".h", ".cxx", ".c", ".hxx", ".cu", ".hh")):
        return "cpp"
    if p.endswith(".dox"):
        return "doxygen"
    if p.endswith(".md"):
        return "markdown"
    if p.endswith(".rst"):
        return "rst"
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
    if lang == "rst":
        return "doc", split_rst(lines, title)
    if lang in ("fortran", "python", "cpp"):
        return "code", split_code(lines, lang, title)
    if lang == "xml":
        return "config", _window(1, len(lines), title, lines)
    return "code", _window(1, len(lines), title, lines)
def enrich_text(path: str, title: str, body: str) -> str:
    """Prepend file path context to chunk body for better retrieval.
    Keeps body intact for citation but adds breadcrumb for embedders."""
    # Only for non-fact kinds where title alone is ambiguous
    if title and title != path:
        return f"File: {path} | Section: {title}\n{body}"
    return body
