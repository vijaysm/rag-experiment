"""Exact facts parsed from source code: command-line options and documented C APIs.

* parse_tool_options: `opts.addOpt<T>("long,s", "description", ...)` calls
  (MOAB's ProgOptions), e.g. every `mbtempest` flag with its help text.
* parse_c_api: Doxygen-documented `ErrCode iMOAB_*(...)` declarations, e.g. the
  iMOAB coupling API used by the E3SM MOAB driver.
"""

from __future__ import annotations

import re
from pathlib import Path

from .cime_xml import Fact

_ADD_OPT = re.compile(r"addOpt\s*<\s*([^>]*?)\s*>\s*\(", re.S)
_STR = re.compile(r'"((?:[^"\\]|\\.)*)"')


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _call_args(text: str, start: int) -> str:
    """Return the text of a call's argument list starting just after '('."""
    depth, i, in_str = 1, start, False
    while i < len(text) and depth:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 1
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    return text[start : i - 1]


def _split_top_level(args: str) -> list[str]:
    parts, depth, cur, in_str, i = [], 0, [], False, 0
    while i < len(args):
        ch = args[i]
        cur.append(ch)
        if in_str:
            if ch == "\\" and i + 1 < len(args):
                cur.append(args[i + 1])
                i += 1
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "(<{[":
            depth += 1
        elif ch in ")>}]":
            depth -= 1
        elif ch == "," and depth == 0:
            cur.pop()
            parts.append("".join(cur).strip())
            cur = []
        i += 1
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _concat_strings(expr: str) -> str:
    """Join adjacent C string literals ("a " "b") into one Python string."""
    return "".join(m.group(1) for m in _STR.finditer(expr)).replace('\\"', '"').replace("\\n", " ")


def parse_tool_options(path: Path, rel: str) -> list[Fact]:
    text = path.read_text(errors="replace")
    if "addOpt" not in text:
        return []
    tool = path.stem
    facts = []
    for m in _ADD_OPT.finditer(text):
        args = _split_top_level(_call_args(text, m.end()))
        if len(args) < 2:
            continue
        names = _concat_strings(args[0])
        if not names:
            continue
        long_name, _, short = names.partition(",")
        flags = f"--{long_name}" + (f", -{short}" if short else "")
        data = {
            "tool": tool,
            "option": long_name,
            "flags": flags,
            "type": m.group(1).strip(),
            "desc": " ".join(_concat_strings(args[1]).split()),
        }
        facts.append(Fact("tool_option", f"{tool} --{long_name}", rel, _line_of(text, m.start()),
                          data, extra_keys=[long_name, short] if short else [long_name]))
    return facts


_API_DECL = re.compile(r"/\*\*(?P<doc>(?:(?!\*/).)*?)\*/\s*(?P<sig>ErrCode\s+(?P<name>\w+)\s*\([^;{]*\))\s*;",
                       re.S)


def _clean_doc(doc: str) -> list[str]:
    return [re.sub(r"^\s*\*\s?", "", ln).rstrip() for ln in doc.splitlines()]


def parse_c_api(path: Path, rel: str) -> list[Fact]:
    text = path.read_text(errors="replace")
    facts = []
    for m in _API_DECL.finditer(text):
        lines = _clean_doc(m.group("doc"))
        brief, params, ops, body = "", [], "", []
        for ln in lines:
            s = ln.strip()
            if s.startswith(("\\brief", "@brief")):
                brief = s.split(None, 1)[1] if " " in s else ""
            elif s.startswith(("\\param", "@param")):
                params.append(" ".join(s.split()[1:]))
            elif "<B>Operations:</B>" in s:
                ops = s.replace("<B>Operations:</B>", "").strip()
            elif s and not s.startswith(("\\return", "@return")):
                body.append(s)
        data = {
            "brief": brief,
            "details": " ".join(body)[:1500],
            "operations": ops,
            "params": params,
            # Drop preprocessor lines (#ifdef MOAB_HAVE_MPI ...) from the signature.
            "signature": " ".join(re.sub(r"^\s*#.*$", "", m.group("sig"), flags=re.M).split()),
        }
        facts.append(Fact("api", m.group("name"), rel, _line_of(text, m.start("sig")), data))
    return facts
