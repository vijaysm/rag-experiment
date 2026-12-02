"""iMOAB API declarations (iMOAB.h) and iMOAB call sites in Fortran and C/C++ sources."""

from __future__ import annotations

import re
from pathlib import Path

from ..facts import ExtractContext, Fact, extractor

HEADER = "src/moab/iMOAB.h"
# Declarations and Fortran interface blocks, never call sites.
INTERFACE_FILES = (HEADER, "src/iMOABF.F90")

_DECL = re.compile(r"^\s*ErrCode\s+(iMOAB_\w+)\s*\(")
_CALL = re.compile(r"\b(iMOAB_\w+)\s*\(")  # C is case-sensitive: IMOAB_ASSERT( is a macro
_CALL_FORTRAN = re.compile(_CALL.pattern, re.I)
_C_DEF = re.compile(r"\bErrCode\s+$")
_PARAM = re.compile(r"[\\@]param\s*(?:\[\s*([a-z,/ ]+?)\s*\])?\s+(\w+)\s*(.*)", re.S)
_PARAM_TYPE = re.compile(r"^\(([^()]*)\)\s*(.*)", re.S)
_OPERATIONS = re.compile(r"Operations:\s*(?:</B>)?\s*(not\s+)?collective", re.I)
_TAG = re.compile(r"^[\\@](\w+)")

_FORTRAN_EXT = (".f90", ".f", ".f95", ".f03")
_C_EXT = (".c", ".cpp", ".cc", ".cxx", ".h", ".hpp")
_F_START = re.compile(
    r"^\s*(?:[\w()=*,\s]+?\s+)?(subroutine|function|program)\s+(\w+)", re.I
)
_F_END = re.compile(r"^\s*end\s*(subroutine|function|program)\b", re.I)
_F_END_ANY = re.compile(r"^\s*end\b", re.I)
_F_INTERFACE = re.compile(r"^\s*(abstract\s+)?interface\b", re.I)
_F_END_INTERFACE = re.compile(r"^\s*end\s*interface\b", re.I)
_F_USE = re.compile(r"^\s*use\b", re.I)
_C_FUNC = re.compile(r"^[A-Za-z_][\w:<>,\s\*&~]*?\b([\w:~]+)\s*\(")
_C_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "else", "do", "catch"}


# ---- iMOAB.h ---------------------------------------------------------------


def _comment_before(lines: list[str], decl: int) -> list[str]:
    """Doc-comment lines (markers stripped) of the /** ... */ block ending just above lines[decl]."""
    i = decl - 1
    # blank lines, preprocessor lines and plain one-line /* notes */ may sit in between
    while i >= 0 and (
        not lines[i].strip()
        or lines[i].lstrip().startswith("#")
        or re.match(r"\s*/\*[^*!].*\*/\s*$", lines[i])
    ):
        i -= 1
    if i < 0 or not lines[i].rstrip().endswith("*/"):
        return []
    end = i
    while i >= 0 and "/*" not in lines[i]:
        i -= 1
    if i < 0:
        return []
    out = []
    for raw in lines[i : end + 1]:
        s = raw.strip()
        s = re.sub(r"^/\*+!?", "", s)
        s = re.sub(r"\*+/$", "", s)
        s = re.sub(r"^\*\s?", "", s.strip())
        out.append(s.rstrip())
    while out and not out[0]:
        out.pop(0)
    while out and not out[-1]:
        out.pop()
    return out


def _blocks(doc: list[str]) -> list[tuple[str, str]]:
    """Split a doc comment into (tag, text) blocks; a blank line or a new tag ends a block."""
    blocks: list[tuple[str, list[str]]] = []
    open_block = False
    for line in doc:
        s = line.strip()
        m = _TAG.match(s)
        if m:
            blocks.append((m.group(1), [s]))
            open_block = True
        elif not s:
            open_block = False
        elif open_block:
            blocks[-1][1].append(s)
        else:
            blocks.append(("", [s]))
            open_block = True
    return [(tag, " ".join(text)) for tag, text in blocks]


def _split_params(arglist: str) -> list[tuple[str, str]]:
    """[(type, name)] from the text between a declaration's parentheses."""
    out = []
    for part in arglist.split(","):
        part = " ".join(part.split())
        m = re.match(r"^(.*?)(\w+)\s*(\[\s*\])?$", part)
        if not m or not m.group(1).strip():
            continue  # "void" or empty
        out.append((m.group(1).strip() + (m.group(3) or ""), m.group(2)))
    return out


def parse_header(lines: list[str]) -> list[dict]:
    """One dict per `ErrCode iMOAB_*(...)` declaration: name, line, signature, doc fields."""
    found = []
    code = _blank_c(lines)  # comments inside a declaration are not part of its signature
    i = 0
    while i < len(lines):
        m = _DECL.match(code[i])
        if not m:
            i += 1
            continue
        start, body, conditional, depth = i, [], [], 0
        while i < len(lines):
            s = code[i].strip()
            if s.startswith("#"):
                if re.match(r"#\s*if", s):
                    depth += 1
                elif re.match(r"#\s*endif", s):
                    depth = max(0, depth - 1)
            else:
                body.append(s)
                if depth and i > start:
                    conditional.extend(" ".join(p.split()) for p in s.rstrip(",").split(",") if p.strip())
                if ";" in s:
                    break
            i += 1
        i += 1
        signature = " ".join(" ".join(body).split())
        signature = signature[: signature.index(";") + 1] if ";" in signature else signature
        args = signature[signature.index("(") + 1 : signature.rindex(")")] if ")" in signature else ""
        types = {name: typ for typ, name in _split_params(args)}

        doc = _comment_before(lines, start)
        text = "\n".join(doc)
        brief, params = "", []
        for tag, body_text in _blocks(doc):
            if tag == "brief" and not brief:
                brief = re.sub(r"^[\\@]brief\s*", "", body_text).strip()
            elif tag == "param":
                pm = _PARAM.match(body_text)
                if not pm:
                    continue
                direction = (pm.group(1) or "").replace("/", "").replace(",", "").replace(" ", "")
                rest = pm.group(3).strip()
                doc_type = ""
                tm = _PARAM_TYPE.match(rest)
                if tm:
                    doc_type, rest = tm.group(1).strip(), tm.group(2).strip()
                params.append({
                    "name": pm.group(2),
                    "direction": direction,
                    "type": types.get(pm.group(2), doc_type),
                    "text": rest,
                })
        om = _OPERATIONS.search(text)
        entry = {
            "name": m.group(1),
            "line": start + 1,
            "signature": signature,
            "params": params,
            "operations": "" if not om else ("Not Collective" if om.group(1) else "Collective"),
            "brief": brief,
            "doc": text,
        }
        if conditional:
            entry["conditional_params"] = conditional
        found.append(entry)
    return found


def _header_names(ctx: ExtractContext, source: str, header: str) -> dict[str, str]:
    """lower-case name -> name as declared; empty when the header is not available."""
    if source not in ctx.sources:
        return {}
    path = ctx.root(source) / header
    if not path.is_file():
        return {}
    return {d["name"].lower(): d["name"] for d in parse_header(path.read_text(errors="replace").splitlines())}


@extractor("imoab_api")
def imoab_api(ctx: ExtractContext, spec: dict) -> list[Fact]:
    source = spec["source"]
    header = spec.get("header", HEADER)
    lines = (ctx.root(source) / header).read_text(errors="replace").splitlines()
    facts = []
    for d in parse_header(lines):
        name, line = d.pop("name"), d.pop("line")
        doc_url, reason = ctx.apidocs.resolve(name, "imoab_c")
        d["fortran_doc_url"] = ctx.apidocs.resolve(name, "imoab_fortran")[0] or ""
        if not doc_url:
            d["doc_url_reason"] = reason
        facts.append(Fact(
            kind="imoab_function", key=name, path=header, line=line, data=d,
            url=ctx.url(source, header, line, line), doc_url=doc_url or "",
            extra_keys=[name.lower()], source=source,
        ))
    return facts


# ---- call sites ------------------------------------------------------------


def _blank_fortran(line: str, fixed_form: bool) -> str:
    """The line with comment text and string-literal contents replaced by spaces."""
    if fixed_form and (line[:1] in ("*", "!") or (line[:1] in ("c", "C") and not line[1:2].isalnum())):
        return ""  # column-1 comment; `call ...` at column 1 is free-form code, not a comment
    out, quote = [], ""
    for ch in line:
        if quote:
            if ch == quote:
                quote = ""
            out.append(" ")
        elif ch in "'\"":
            quote = ch
            out.append(" ")
        elif ch == "!":
            break
        else:
            out.append(ch)
    return "".join(out)


def _fortran_calls(lines: list[str], fixed_form: bool):
    """Yield (line_no, name_as_written, routine) for each iMOAB call."""
    stack: list[str] = []
    in_interface = in_use = False
    for no, raw in enumerate(lines, 1):
        if raw.lstrip().startswith("#"):
            continue
        code = _blank_fortran(raw, fixed_form)
        if not code.strip():
            continue
        continued = code.rstrip().endswith("&")
        if in_use or _F_USE.match(code):
            in_use = continued  # a `use ..., only:` list names functions without calling them
            continue
        if _F_END_INTERFACE.match(code):
            in_interface = False
            continue
        if in_interface or _F_INTERFACE.match(code):
            in_interface = True
            continue
        if _F_END.match(code):
            if stack:
                stack.pop()
            continue
        if not _F_END_ANY.match(code):
            m = _F_START.match(code)
            if m:
                stack.append(m.group(2))
                continue
        for m in _CALL_FORTRAN.finditer(code):
            yield no, m.group(1), stack[-1] if stack else ""


def _blank_c(lines: list[str]) -> list[str]:
    """Lines with comments and string/char literal contents replaced by spaces."""
    out, in_block = [], False
    for line in lines:
        buf, i, n = [], 0, len(line)
        while i < n:
            if in_block:
                if line.startswith("*/", i):
                    in_block = False
                    i += 2
                else:
                    i += 1
                buf.append(" ")
            elif line.startswith("//", i):
                break
            elif line.startswith("/*", i):
                in_block = True
                i += 2
                buf.append(" ")
            elif line[i] in "\"'":
                quote = line[i]
                i += 1
                while i < n and line[i] != quote:
                    i += 2 if line[i] == "\\" else 1
                i += 1
                buf.append(" ")
            else:
                buf.append(line[i])
                i += 1
        out.append("".join(buf))
    return out


def _c_calls(lines: list[str]):
    """Yield (line_no, name, routine); a function's own declaration/definition is not a call."""
    routine = ""
    for no, code in enumerate(_blank_c(lines), 1):
        if not code.strip() or code.lstrip().startswith("#"):
            continue
        if code[0] == "}":
            routine = ""  # end of a top-level body: unknown beats a stale name
        elif not code[0].isspace() and ";" not in code:
            m = _C_FUNC.match(code)
            if m and m.group(1) not in _C_KEYWORDS:
                routine = m.group(1)
        for m in _CALL.finditer(code):
            if _C_DEF.search(code[: m.start()]):
                continue
            yield no, m.group(1), routine


@extractor("imoab_calls")
def imoab_calls(ctx: ExtractContext, spec: dict) -> list[Fact]:
    names = _header_names(ctx, spec.get("api_source", "moab"), spec.get("header", HEADER))
    facts = []
    for source in spec["sources"]:
        if source not in ctx.sources:
            ctx.fail(source, "source checkout missing")
            continue
        for path in ctx.files[source]:
            rel = ctx.rel(source, path)
            ext = Path(rel).suffix.lower()
            if rel in INTERFACE_FILES or ext not in _FORTRAN_EXT + _C_EXT:
                continue
            try:
                lines = path.read_text(errors="replace").splitlines()
                if ext in _FORTRAN_EXT:
                    language, found = "fortran", list(_fortran_calls(lines, ext == ".f"))
                else:
                    language, found = "c", list(_c_calls(lines))
            except Exception as exc:
                ctx.fail(f"{source}:{rel}", f"{type(exc).__name__}: {exc}")
                continue
            for no, written, routine in found:
                name = names.get(written.lower(), written)
                facts.append(Fact(
                    kind="imoab_call", key=name, path=rel, line=no,
                    data={"language": language, "routine": routine, "text": lines[no - 1].strip()[:240]},
                    url=ctx.url(source, rel, no, no),
                    doc_url=ctx.apidocs.resolve(name, "imoab_c")[0] or "",
                    extra_keys=[name.lower()], source=source,
                ))
    return facts
