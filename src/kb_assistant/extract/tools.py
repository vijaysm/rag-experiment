"""Command-line tools: MOAB's installed programs and the TempestRemap executables."""

from __future__ import annotations

import re
from pathlib import Path

from ..facts import ExtractContext, Fact, extractor

_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*(\+?=)\s*(.*)$")
_AM_IF = re.compile(r"^\s*if\s+(!?\w+)\s*$")
_MAIN = re.compile(r"\bmain\s*\(")
_PROGOPTIONS = re.compile(r"\bProgOptions\b")
_PROGOPTIONS_CTOR = re.compile(r"\bProgOptions\s+\w+\s*\(")
_ADD_OPT = re.compile(r"\.\s*(addOpt|addRequiredArg)\s*<")
_OPEN_PAREN = re.compile(r"\s*\(")
_DOC_TITLE = re.compile(r"^#\s+(.*?)\s*(?:\{#([\w-]+)\})?\s*$")
_BEGIN_CL = re.compile(r"\bBeginCommandLine\s*\(")
_END_CL = re.compile(r"\bEndCommandLine\s*\(")
_CL_OPT = re.compile(r"\bCommandLine(String|Int|Double|Bool)(D?)\s*\(")
_ESCAPES = {"n": " ", "t": " "}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """(first line number, text) per Makefile line, with comments dropped and continuations joined."""
    out: list[tuple[int, str]] = []
    start, buf = 0, ""
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].rstrip()
        if not buf:
            start = no
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        buf += line
        if buf.strip():
            out.append((start, buf))
        buf = ""
    if buf.strip():
        out.append((start, buf))
    return out


def _strip_comments(text: str) -> str:
    """C/C++ text with comments blanked; string literals and line breaks are kept."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:end]))
            i = end
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(text[i : j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _call_args(text: str, start: int) -> list[str]:
    """Top-level arguments of the call whose opening parenthesis ends at `start` (comment-free text)."""
    args, depth, buf, i, n = [], 0, [], start, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            buf.append(text[i : j + 1])
            i = j + 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif c == "," and depth == 0:
            args.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(c)
        i += 1
    last = "".join(buf).strip()
    if last or args:
        args.append(last)
    return args


def _literal(arg: str) -> str | None:
    """Value of an argument made only of adjacent string literals, else None."""
    parts, i, n = [], 0, len(arg)
    while i < n:
        if arg[i].isspace():
            i += 1
            continue
        if arg[i] != '"':
            return None
        i += 1
        while i < n and arg[i] != '"':
            if arg[i] == "\\" and i + 1 < n:
                parts.append(_ESCAPES.get(arg[i + 1], arg[i + 1]))
                i += 2
            else:
                parts.append(arg[i])
                i += 1
        i += 1
    return "".join(parts) if arg.strip() else None


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _template_end(text: str, pos: int) -> int:
    """Index of the `>` closing the template argument list opened just before pos; -1 if none."""
    depth = 1
    for i in range(pos, len(text)):
        if text[i] == "<":
            depth += 1
        elif text[i] == ">":
            depth -= 1
            if not depth:
                return i
        elif text[i] in ";{}":
            break
    return -1


def _progoptions(text: str) -> tuple[str, list[dict]]:
    """(description, options) declared through ProgOptions in comment-free C++ text."""
    description = ""
    ctor = _PROGOPTIONS_CTOR.search(text)
    if ctor:
        args = _call_args(text, ctor.end())
        description = (_literal(args[0]) if args else None) or ""
    options = []
    for m in _ADD_OPT.finditer(text):
        close = _template_end(text, m.end())
        paren = _OPEN_PAREN.match(text, close + 1) if close >= 0 else None
        if not paren:
            continue
        args = _call_args(text, paren.end())
        name = _literal(args[0]) if args else None
        if not name:
            continue
        help_text = (_literal(args[1]) if len(args) > 1 else None) or ""
        ctype = " ".join(text[m.end() : close].split())
        ctype = "flag" if ctype == "void" else ctype
        if m.group(1) == "addRequiredArg":
            options.append(
                {"flag": name, "short": "", "type": ctype, "help": help_text, "required": True, "positional": True}
            )
            continue
        long_name, _, short = name.partition(",")
        short = f"-{short.strip()}" if short.strip() else ""
        flag = f"--{long_name.strip()}" if long_name.strip() else short
        options.append(
            {"flag": flag, "short": short, "type": ctype, "help": help_text, "required": False, "positional": False}
        )
    return description, options


def _doc_page(root: Path, docs_dir: str, stems: list[str]) -> tuple[str, str, str, str]:
    """(relative path, title, page id, summary) of the first existing docs_dir/<stem>.md.

    The summary is the paragraph that directly follows the title, when there is one.
    """
    for stem in stems:
        path = root / docs_dir / f"{stem}.md"
        if not stem or not path.is_file():
            continue
        lines = path.read_text(errors="replace").splitlines()
        m = _DOC_TITLE.match(lines[0]) if lines else None
        rest = [line.strip() for line in lines[1:]]
        while rest and not rest[0]:
            rest.pop(0)
        paragraph = []
        for line in rest:
            if not line or line.startswith(("#", "```", "~~~")):
                break
            paragraph.append(line)
        return (f"{docs_dir}/{stem}.md", (m.group(1) if m else ""), ((m.group(2) or "") if m else ""),
                " ".join(" ".join(paragraph).split()))
    return "", "", "", ""


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))


@extractor("moab_tools")
def moab_tools(ctx: ExtractContext, spec: dict) -> list[Fact]:
    source = spec["source"]
    root = ctx.root(source)
    makefiles = spec.get("makefile", "tools/Makefile.am")
    makefiles = [makefiles] if isinstance(makefiles, str) else list(makefiles)
    docs_dir = str(spec.get("docs_dir", "tools/docs")).strip("/")
    facts: list[Fact] = []
    for makefile in makefiles:
        path = root / makefile
        if not path.is_file():
            ctx.fail(makefile, "makefile not found")
            continue
        base = Path(makefile).parent
        programs: dict[str, dict] = {}  # name -> {line, conditions}
        sources: dict[str, list[str]] = {}
        stack: list[str] = []
        for no, line in _logical_lines(path.read_text(errors="replace")):
            m = _AM_IF.match(line)
            if m:
                stack.append(m.group(1))
            elif line.strip() == "else" and stack:
                stack[-1] = stack[-1][1:] if stack[-1].startswith("!") else f"!{stack[-1]}"
            elif line.strip().startswith("endif") and stack:
                stack.pop()
            elif m := _ASSIGN.match(line):
                var, tokens = m.group(1), [t for t in m.group(3).split() if not t.startswith("$")]
                if var == "bin_PROGRAMS":
                    for name in tokens:
                        entry = programs.setdefault(name, {"line": no, "conditions": []})
                        entry["conditions"].append(" && ".join(stack))
                elif var.endswith("_SOURCES"):
                    sources.setdefault(var[: -len("_SOURCES")], []).extend(tokens)
        for name, entry in programs.items():
            # automake canonicalises program names: every character outside [A-Za-z0-9_@] becomes "_"
            listed = sources.get(re.sub(r"[^\w@]", "_", name), [])
            rels = _dedupe([(base / s).as_posix() for s in listed])
            texts = {}
            for rel in rels:
                if (root / rel).is_file():
                    texts[rel] = _strip_comments((root / rel).read_text(errors="replace"))
            main = next((r for r in rels if r in texts and _MAIN.search(texts[r])), rels[0] if rels else "")
            if main in texts and (found := _MAIN.search(texts[main])):
                fact_path, fact_line = main, _line_of(texts[main], found.start())
            elif main:
                fact_path, fact_line = main, 1
            else:
                fact_path, fact_line = makefile, entry["line"]
            description, options, parsed = "", [], False
            for rel in rels:
                if rel in texts and _PROGOPTIONS.search(texts[rel]):
                    parsed = True
                    desc, opts = _progoptions(texts[rel])
                    description = description or desc
                    options.extend(opts)
            main_stem = Path(main).stem if main else ""
            doc_path, doc_title, page_id, summary = _doc_page(root, docs_dir, [name, main_stem])
            doc_url, reason = (ctx.apidocs.resolve(page_id, "page") if page_id else (None, "no documentation page"))
            conditions = _dedupe(entry["conditions"]) if all(entry["conditions"]) else []
            facts.append(
                Fact(
                    kind="tool",
                    key=name,
                    path=fact_path,
                    line=fact_line,
                    data={
                        "suite": "moab",
                        "sources": rels,
                        "condition": " || ".join(conditions),
                        "description": description or summary,
                        "options": options,
                        "options_parsed": parsed,
                        "doc_path": doc_path,
                        "doc_title": doc_title,
                        "doc_url_reason": "" if doc_url else reason,
                    },
                    url=ctx.url(source, fact_path, fact_line, fact_line),
                    doc_url=doc_url or "",
                    extra_keys=_dedupe([name.lower(), Path(doc_path).stem.lower(), main_stem.lower()]),
                    source=source,
                )
            )
    return facts


def _command_line(text: str) -> tuple[int, list[dict]]:
    """(line of the first BeginCommandLine, options) in comment-free C++ text; line 0 when absent."""
    first, options = 0, []
    for begin in _BEGIN_CL.finditer(text):
        first = first or _line_of(text, begin.start())
        end = _END_CL.search(text, begin.end())
        for m in _CL_OPT.finditer(text, begin.end(), end.start() if end else len(text)):
            args = _call_args(text, m.end())
            name = _literal(args[1]) if len(args) > 1 else None
            if not name:
                continue
            kind, described = m.group(1).lower(), bool(m.group(2))
            rest = args[2:]
            help_text = (_literal(rest.pop()) or "") if described and rest else ""
            if kind == "bool":
                default = "false"
            else:
                raw = rest[0] if rest else ""
                value = _literal(raw)
                default = raw if value is None else value
            options.append({"flag": f"--{name}", "type": kind, "default": default, "help": help_text})
    return first, options


@extractor("tempest_cli")
def tempest_cli(ctx: ExtractContext, spec: dict) -> list[Fact]:
    source = spec["source"]
    root = ctx.root(source)
    makefile = str(spec.get("makefile", "src/Makefile.gmake"))
    base = Path(makefile).parent
    executables: dict[str, list[str]] = {}  # name -> source files relative to the checkout
    targets: set[str] | None = None
    if (root / makefile).is_file():
        for _, line in _logical_lines((root / makefile).read_text(errors="replace")):
            m = _ASSIGN.match(line)
            if m and m.group(1).endswith("_FILES"):
                executables[m.group(1)[: -len("_FILES")]] = [(base / t).as_posix() for t in m.group(3).split()]
            elif m and m.group(1) == "EXEC_TARGETS":
                targets = set(m.group(3).split())
    else:
        ctx.fail(makefile, "makefile not found")
    listed = {rel for rels in executables.values() for rel in rels}
    if targets is not None:  # other <X>_FILES lists (UTIL_FILES) are library sources
        executables = {name: rels for name, rels in executables.items() if name in targets}
    for path in sorted((root / base).glob("*.cpp")):
        rel = ctx.rel(source, path)
        if rel not in listed:
            executables[re.sub(r"Exe$", "", path.stem)] = [rel]
    facts: list[Fact] = []
    for name, rels in executables.items():
        for rel in rels:
            if not (root / rel).is_file():
                continue
            line, options = _command_line(_strip_comments((root / rel).read_text(errors="replace")))
            if not line:
                continue
            facts.append(
                Fact(
                    kind="tool",
                    key=name,
                    path=rel,
                    line=line,
                    data={"suite": "tempestremap", "sources": rels, "options": options, "options_parsed": True},
                    url=ctx.url(source, rel, line, line),
                    extra_keys=_dedupe([name.lower(), Path(rel).stem.lower()]),
                    source=source,
                )
            )
            break
    return facts
