"""Parse CIME XML (compsets, grids, machines, namelist definitions) into exact facts.

Fuzzy text search is poor at answering "what is the long name of WCYCL1850" or
"how many MPI tasks per node on pm-cpu"; these tables answer them exactly and
cite the XML line they came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from ..chunking import Chunk
from ..config import SourceConfig
from . import _glob_regex
from .git_repo import blob_url, repo_revision

_PARSER = etree.XMLParser(recover=True, remove_comments=True, resolve_entities=False)

MACHINE_FIELDS = [
    "DESC", "NODENAME_REGEX", "OS", "COMPILERS", "MPILIBS", "PROJECT",
    "CIME_OUTPUT_ROOT", "DIN_LOC_ROOT", "DOUT_S_ROOT", "BASELINE_ROOT",
    "BATCH_SYSTEM", "SUPPORTED_BY", "MAX_TASKS_PER_NODE", "MAX_MPITASKS_PER_NODE",
    "MAX_GPUS_PER_NODE", "GMAKE_J",
]


@dataclass
class Fact:
    kind: str  # compset | grid | grid_domain | machine | namelist | tool_option | api
    key: str
    path: str
    line: int
    data: dict
    url: str = ""
    extra_keys: list[str] = field(default_factory=list)  # e.g. compset long name

    def summary(self) -> str:
        d = self.data
        if self.kind == "compset":
            return f"Compset {self.key}: long name {d['lname']}."
        if self.kind == "grid":
            comps = ", ".join(f"{k}={v}" for k, v in d["grids"].items())
            s = f"Grid alias {self.key}: {comps}."
            if d.get("mask"):
                s += f" Mask: {d['mask']}."
            if d.get("compset"):
                s += f" Valid for compsets matching {d['compset']}."
            return s
        if self.kind == "grid_domain":
            return f"Grid {self.key}: nx={d.get('nx')}, ny={d.get('ny')}. {d.get('desc', '')}".strip()
        if self.kind == "machine":
            parts = [f"{k}: {v}" for k, v in d.items() if v]
            return f"Machine {self.key}. " + "; ".join(parts)
        if self.kind == "namelist":
            return (
                f"Namelist variable {self.key} ({d.get('component')}, group {d.get('group')}, "
                f"type {d.get('type')}): {d.get('desc', '')}"
            )
        if self.kind == "tool_option":
            return (f"{d['tool']} option {d['flags']} ({d.get('type')}): {d.get('desc', '')}").strip()
        if self.kind == "api":
            s = f"{self.key}: {d.get('brief', '')}"
            if d.get("operations"):
                s += f" Operations: {d['operations']}."
            if d.get("params"):
                s += " Parameters: " + "; ".join(d["params"])
            return f"{s}\nSignature: {d.get('signature', '')}"
        return f"{self.kind} {self.key}"


def _start_line(el, src_lines: list[str]) -> int:
    """lxml reports where a start tag ends; walk back to the line where it opens."""
    ln = el.sourceline or 1
    tag = f"<{el.tag}"
    while ln > 1 and tag not in src_lines[ln - 1]:
        ln -= 1
    return ln


def _text(el) -> str:
    return re.sub(r"\s+", " ", (el.text or "")).strip() if el is not None else ""


def _expand(root: Path, patterns) -> list[Path]:
    if isinstance(patterns, str):
        patterns = [patterns]
    out = []
    for pat in patterns:
        rx = _glob_regex(pat)
        # Only walk the fixed prefix of the pattern, not the whole repo.
        prefix = pat.split("*", 1)[0].rsplit("/", 1)[0]
        base = root / prefix if prefix else root
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if rx.match(p.relative_to(root).as_posix()):
                out.append(p)
    return out


def parse_compsets(path: Path, rel: str) -> list[Fact]:
    tree = etree.parse(str(path), _PARSER)
    src = path.read_text(errors="replace").splitlines()
    facts = []
    for c in tree.iter("compset"):
        alias, lname = _text(c.find("alias")), _text(c.find("lname"))
        if alias and lname:
            facts.append(Fact("compset", alias, rel, _start_line(c, src), {"lname": lname}, extra_keys=[lname]))
    return facts


def parse_grids(path: Path, rel: str) -> list[Fact]:
    tree = etree.parse(str(path), _PARSER)
    src = path.read_text(errors="replace").splitlines()
    facts = []
    for g in tree.iter("model_grid"):
        alias = g.get("alias")
        if not alias:
            continue
        grids = {e.get("name"): _text(e) for e in g.findall("grid")}
        data = {"grids": grids, "mask": _text(g.find("mask")), "compset": g.get("compset") or ""}
        facts.append(Fact("grid", alias, rel, _start_line(g, src), data))
    for d in tree.iter("domain"):
        name = d.get("name")
        if name:
            data = {"nx": _text(d.find("nx")), "ny": _text(d.find("ny")), "desc": _text(d.find("desc"))}
            facts.append(Fact("grid_domain", name, rel, _start_line(d, src), data))
    return facts


def parse_machines(path: Path, rel: str) -> list[Fact]:
    tree = etree.parse(str(path), _PARSER)
    src = path.read_text(errors="replace").splitlines()
    facts = []
    for m in tree.iter("machine"):
        name = m.get("MACH")
        if not name:
            continue
        data = {}
        for f in MACHINE_FIELDS:
            # Prefer the attribute-free default when several variants exist.
            els = m.findall(f)
            el = next((e for e in els if not e.attrib), els[0] if els else None)
            data[f] = _text(el)
        facts.append(Fact("machine", name, rel, _start_line(m, src), data))
    return facts


def _own_text(entry) -> str:
    """Text of an <entry>, leaving out any nested <entry>. In recover mode lxml nests
    every following entry inside one whose </entry> is missing (E3SM's EAM
    namelist_definition.xml has one), and itertext() would then take all their text."""
    parts = [entry.text or ""]
    for child in entry:
        if child.tag != "entry":
            parts.append("".join(child.itertext()))
        parts.append(child.tail or "" if child.tag != "entry" else "")
    return " ".join("".join(parts).split())


def parse_namelist(path: Path, rel: str) -> list[Fact]:
    tree = etree.parse(str(path), _PARSER)
    src = path.read_text(errors="replace").splitlines()
    component = rel.split("/")[1] if rel.startswith("components/") else ""
    facts = []
    for e in tree.iter("entry"):
        vid = e.get("id")
        if not vid:
            continue
        data = {
            "component": component,
            "type": e.get("type", ""),
            "category": e.get("category", ""),
            "group": e.get("group", ""),
            "valid_values": e.get("valid_values", ""),
            "desc": _own_text(e),
        }
        facts.append(Fact("namelist", vid, rel, _start_line(e, src), data))
    return facts


def ingest_structured(structured: dict, src: SourceConfig, domain: str):
    """Return (facts, chunks, version) for the structured section of a domain config.

    Keys select parsers: CIME XML (compsets, grids, machines, namelists) and
    source-code facts (tool_options from ProgOptions::addOpt calls, c_api from
    documented C headers such as iMOAB.h).
    """
    from .source_facts import parse_c_api, parse_tool_options

    root = src.local_path
    sha, version = repo_revision(root)
    jobs = [
        ("compsets", parse_compsets),
        ("grids", parse_grids),
        ("machines", parse_machines),
        ("namelists", parse_namelist),
        ("tool_options", parse_tool_options),
        ("c_api", parse_c_api),
    ]
    facts: list[Fact] = []
    for key, fn in jobs:
        for p in _expand(root, structured.get(key, [])):
            rel = p.relative_to(root).as_posix()
            if not p.is_file():
                continue
            for f in fn(p, rel):
                f.url = blob_url(src.url, sha, rel, f.line, f.line)
                facts.append(f)
    chunks = [
        Chunk(
            domain=domain,
            source=src.name,
            kind="fact",
            path=f.path,
            title=f"{f.kind} {f.key}",
            text=f.summary(),
            start_line=f.line,
            end_line=f.line,
            url=f.url,
            version=version,
            acl_group=src.acl_group,
            meta={"fact_kind": f.kind},
        )
        for f in facts
    ]
    return facts, chunks, version


ingest_cime_xml = ingest_structured  # backwards-compatible name
