"""MCP server exposing the knowledge base as tools.

Run over stdio (for Claude Desktop / Claude Code / IDEs on the same machine):
    kb serve --db data/moab.db --domain config/domains/moab.yaml
or over HTTP on a GPU/login node:
    kb serve --transport streamable-http --port 8765 ...

Environment:
    KB_ACL_GROUPS   comma list of groups this server may return (default: public)
    KB_EMBED_MODEL / KB_EMBED_URL   enable hybrid search (see embeddings.py)
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path
from typing import Callable

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .config import DomainConfig
from .embeddings import embedder_from_env
from .ingest.git_repo import blob_url, repo_revision
from .store import Store

MAX_READ_LINES = 400
SNIPPET_CHARS = 1500
MAX_HITS = 25
MAX_CALLS = 200
APIDOCS = "apidocs"  # name the published API docs are recorded under in the sources table

INSTRUCTIONS = """Knowledge base for MOAB, its iMOAB coupling interface, the MOAB and
TempestRemap command line tools, MCT, and the E3SM MOAB and MCT coupler drivers.

Use `search` for free-text questions; `lookup_imoab_function`, `find_imoab_calls`,
`lookup_tool`, `list_tools`, `compare_drivers` and `lookup_api_doc` for exact facts;
`read_file` to open more of a file a result points to.

Every result carries up to two links. Cite `doc_url` (the published MOAB API
documentation) when explaining how an API or tool is used, and `url` (the source at
the indexed revision) when describing an implementation. When `doc_url` is null, say
that the item is not in the published documentation rather than inventing a link."""


def build_tools(store: Store, cfg: DomainConfig, embedder=None, acl: list[str] | None = None) -> dict[str, Callable]:
    """The MCP tools as plain functions, keyed by tool name. acl=None returns every source."""
    domain = cfg.name
    visible = {s.name: s for s in cfg.sources if acl is None or s.acl_group in acl}
    roots = {name: s.local_path.resolve() for name, s in visible.items() if s.type == "git_repo"}
    shas: dict[str, str] = {}

    def unknown_source(source):
        return {"error": "unknown source", "sources": sorted(visible)}

    def facts(kind, key, **kw):
        return [f for f in store.lookup(domain, kind, key, **kw) if f["source"] in visible]

    def suggest(kind, name):
        keys = {f["key"].lower(): f["key"] for f in store.list_facts(domain, kind) if f["source"] in visible}
        return [keys[m] for m in difflib.get_close_matches(name.lower(), keys, n=5)]

    def docs_version():
        rows = [s for s in store.stats()["sources"] if s["domain"] == domain and s["source"] == APIDOCS]
        return rows[0]["version"] if rows else None

    def search(query: str, k: int = 8, source: str | None = None) -> list[dict] | dict:
        """Hybrid search over docs, code, examples, papers and extracted facts.

        source: optional source name from `list_sources`, e.g. "moab", "tempestremap", "mct", "e3sm".
        """
        if source is not None and source not in visible:
            return unknown_source(source)
        hits = store.search(domain, query, k=min(max(k, 1), MAX_HITS), embedder=embedder, source=source,
                            acl_groups=acl)
        return [{
            "title": h["title"], "path": h["path"], "source": h["source"], "kind": h["kind"],
            "start_line": h["start_line"], "end_line": h["end_line"], "url": h["url"],
            "doc_url": h["doc_url"] or None,
            "text": h["text"][:SNIPPET_CHARS] + ("…" if len(h["text"]) > SNIPPET_CHARS else ""),
        } for h in hits]

    def lookup_imoab_function(name: str) -> dict:
        """An iMOAB function (case-insensitive): signature, parameters, whether it is
        collective, its documentation, and how many call sites each source has."""
        rows = facts("imoab_function", name)
        if not rows:
            return {"error": "unknown iMOAB function", "suggestions": suggest("imoab_function", name)}
        f, d = rows[0], rows[0]["data"]
        out = {
            "name": f["key"], "signature": d.get("signature", ""), "params": d.get("params", []),
            "operations": d.get("operations", ""), "brief": d.get("brief", ""), "doc": d.get("doc", ""),
            "url": f["url"], "doc_url": f["doc_url"] or None,
            "fortran_doc_url": d.get("fortran_doc_url") or None,
            "call_sites": {s: n for s, n in store.count_facts(domain, "imoab_call", f["key"]).items()
                           if s in visible},
        }
        if d.get("conditional_params"):
            out["conditional_params"] = d["conditional_params"]
        if not f["doc_url"]:
            out["doc_url_reason"] = d.get("doc_url_reason", "")
        return out

    def find_imoab_calls(function: str, source: str | None = None, limit: int = 50) -> dict:
        """Call sites of an iMOAB function in MOAB and in the E3SM drivers and components.

        source: optional source name, e.g. "e3sm". limit: at most 200 calls are returned;
        `total` counts all of them.
        """
        if source is not None and source not in visible:
            return unknown_source(source)
        known = facts("imoab_function", function)
        name = known[0]["key"] if known else function
        counts = {s: n for s, n in store.count_facts(domain, "imoab_call", name).items()
                  if s in visible and source in (None, s)}
        if not known and not counts:
            return {"error": "unknown iMOAB function", "suggestions": suggest("imoab_function", function)}
        rows = facts("imoab_call", name, limit=min(max(limit, 1), MAX_CALLS), source=source) if counts else []
        return {
            "function": name, "total": sum(counts.values()),
            "calls": [{"source": f["source"], "path": f["path"], "line": f["line"],
                       "routine": f["data"].get("routine", ""), "language": f["data"].get("language", ""),
                       "text": f["data"].get("text", ""), "url": f["url"]} for f in rows],
        }

    def lookup_tool(name: str) -> dict:
        """A MOAB or TempestRemap command line tool (e.g. mbsize, mbconvert, mbtempest,
        GenerateOfflineMap): what it does, its options, and where it is implemented."""
        rows = facts("tool", name)
        if not rows:
            return {"error": "unknown tool", "suggestions": suggest("tool", name)}
        f, d = rows[0], rows[0]["data"]
        out = {
            "name": f["key"], "suite": d.get("suite", ""), "source": f["source"],
            "description": d.get("description", ""), "options": d.get("options", []),
            "options_parsed": bool(d.get("options_parsed")), "sources": d.get("sources", []),
            "condition": d.get("condition", ""), "path": f["path"], "line": f["line"],
            "url": f["url"], "doc_url": f["doc_url"] or None,
        }
        if not f["doc_url"] and d.get("doc_url_reason"):
            out["doc_url_reason"] = d["doc_url_reason"]
        return out

    def list_tools(source: str | None = None) -> list[dict] | dict:
        """Every indexed command line tool. source: optional, "moab" or "tempestremap"."""
        if source is not None and source not in visible:
            return unknown_source(source)
        return [{"name": f["key"], "suite": f["data"].get("suite", ""),
                 "description": f["data"].get("description", ""),
                 "options_parsed": bool(f["data"].get("options_parsed")), "url": f["url"],
                 "doc_url": f["doc_url"] or None}
                for f in store.list_facts(domain, "tool", source) if f["source"] in visible]

    def compare_drivers(name: str) -> dict:
        """Compare an E3SM coupler file in driver-moab with its driver-mct counterpart:
        which routines are shared or unique, sizes, and the number of iMOAB calls.

        name: a file stem (e.g. cplcomp_exchange_mod) or a path in either driver. When a stem
        names several files, other_matches lists the paths of the ones not returned.
        """
        rows = facts("driver_pair", name)
        if not rows:
            want = name.strip("/")
            rows = [f for f in store.list_facts(domain, "driver_pair") if f["source"] in visible and any(
                p and (p == want or p.endswith("/" + want)) for p in (f["data"].get("moab_path"),
                                                                       f["data"].get("mct_path")))]
        if not rows:
            return {"error": "unknown driver file", "suggestions": suggest("driver_pair", Path(name).stem)}
        # A stem can name several files (a stub next to the real module): the pair present in
        # both drivers answers, the rest are listed so a path can reach them.
        rank = {"both": 0, "moab_only": 1}
        rows = sorted(rows, key=lambda f: rank.get(f["data"].get("status"), 2))
        out = {"name": rows[0]["key"], **rows[0]["data"]}
        if len(rows) > 1:
            out["other_matches"] = [{"path": f["data"].get("moab_path") or f["data"].get("mct_path"),
                                     "status": f["data"].get("status")} for f in rows[1:]]
        return out

    def lookup_api_doc(symbol: str) -> dict:
        """Published MOAB API documentation pages for a class, member, function, file or
        page name (e.g. Core, load_file, iMOAB_GetMeshInfo)."""
        version = docs_version()
        matches = [{"symbol": f["key"], "section": f["data"].get("section", ""),
                    "scope": f["data"].get("scope", ""), "url": f["doc_url"]}
                   for f in facts("api_doc", symbol)]
        out = {"symbol": symbol, "docs_version": version, "matches": matches}
        if not matches:
            out["reason"] = f"not in published docs {version}" if version else "api docs cache missing"
        return out

    def read_file(path: str, start_line: int = 1, end_line: int = 200, source: str = "moab") -> dict:
        """Read lines of a file from an indexed checkout (at most 400 lines per call).

        path is relative to the source root, as in search results.
        """
        root = roots.get(source)
        if root is None:
            return {"error": "unknown source", "sources": sorted(roots)}
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            return {"error": "path escapes source root"}
        if ".git" in target.relative_to(root).parts:
            return {"error": "not an indexed file"}
        if not target.is_file():
            return {"error": "not a file"}
        lines = target.read_text(errors="replace").splitlines()
        start = max(1, start_line)
        end = max(start - 1, min(end_line, start + MAX_READ_LINES - 1, len(lines)))
        if source not in shas:
            shas[source] = repo_revision(root)[0]
        rel = target.relative_to(root).as_posix()
        src = visible[source]
        return {"source": source, "path": rel, "start_line": start, "end_line": end, "total_lines": len(lines),
                "url": blob_url(src.url, shas[source], rel, start, max(start, end), src.web_url),
                "text": "\n".join(lines[start - 1 : end])}

    def list_sources() -> list[dict]:
        """What is indexed: each source, the revision it was indexed at, and its size."""
        rows = {s["source"]: s for s in store.stats()["sources"] if s["domain"] == domain}
        out = [{"name": name, "revision": rows[name]["version"] if name in rows else None, "url": s.url,
                "chunks": rows[name]["chunks"] if name in rows else 0} for name, s in visible.items()]
        if cfg.apidocs.get("base_url"):
            out.append({"name": APIDOCS, "revision": docs_version(), "url": cfg.apidocs["base_url"], "chunks": 0})
        return out

    tools = (search, lookup_imoab_function, find_imoab_calls, lookup_tool, list_tools, compare_drivers,
             lookup_api_doc, read_file, list_sources)
    return {fn.__name__: fn for fn in tools}


def acl_from_env() -> list[str]:
    """ACL groups this process may return (KB_ACL_GROUPS, default public)."""
    return [g.strip() for g in os.environ.get("KB_ACL_GROUPS", "public").split(",") if g.strip()]


def build_server(db_path: str | Path, domains: list[DomainConfig]):
    """MCP server over the first domain in `domains`."""
    acl = acl_from_env()
    mcp = _Server("moab-kb", instructions=INSTRUCTIONS)
    for fn in build_tools(Store(db_path), domains[0], embedder_from_env(), acl).values():
        mcp.tool()(fn)
    return mcp
