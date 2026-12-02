"""MCP server exposing the knowledge base as tools.

Run over stdio (for Claude Desktop / Claude Code / IDEs on the same machine):
    kb serve --db data/kb.sqlite --domain config/domains/e3sm.yaml --domain config/domains/moab.yaml
or over HTTP on a GPU/login node:
    kb serve --transport streamable-http --port 8765 ...

Environment:
    KB_ACL_GROUPS   comma list of groups this server may return (default: public)
    KB_EMBED_MODEL / KB_EMBED_URL   enable hybrid search (see embeddings.py)
    KB_RERANK_MODEL cross-encoder model for reranking (optional)
    KB_QUERY_LOG    path to JSONL query log for harvesting eval data
"""

from __future__ import annotations

import difflib
import json
import os
import time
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

INSTRUCTIONS = """Knowledge base for E3SM and MOAB: docs and source code of E3SM,
CIME (at the commit E3SM pins), MOAB, its iMOAB coupling interface, the MOAB and
TempestRemap command line tools, MCT and the E3SM MOAB and MCT coupler drivers;
CIME XML configuration; project wiki pages; and publications.

Use `search` for free-text questions and `read_file` to open more of a file a
result points to. For exact facts use the lookup tools: compsets, grids, machines
and namelist variables (E3SM); `lookup_imoab_function`, `find_imoab_calls`,
`lookup_tool`, `list_tools`, `compare_drivers` and `lookup_api_doc` (MOAB).
If the question names an identifier (e.g. ne30pg2_r05_IcoswISC30E3r5, WCYCL1850,
pm-cpu, iMOAB_LoadMesh, mbtempest), call the matching lookup first, then search
for supporting prose.

Citation rules: every result carries `url` (a permalink at the indexed commit, or
a DOI) and search results also carry `cite` (a readable reference). MOAB results
may carry `doc_url` (the published API documentation): cite it when explaining
how an API or tool is used, and `url` when describing an implementation; when
`doc_url` is null, say the item is not in the published documentation rather than
inventing a link. Every factual statement in your answer must be backed by a
result you retrieved, cited inline as [n] with a numbered source list at the end.
Do not cite anything you did not retrieve. If nothing retrieved supports an
answer, say so. Results carry the version they were indexed from; mention it
when versions may differ."""


def _log_query(query: str, hits: list, latency_ms: int) -> None:
    qlog = os.environ.get("KB_QUERY_LOG")
    if not qlog:
        return
    try:
        rec = {"ts": time.time(), "q": query, "n_hits": len(hits), "latency_ms": latency_ms,
               "top_paths": [h.chunk.path for h in hits[:3]]}
        with open(qlog, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def build_tools(store: Store, domains: DomainConfig | list[DomainConfig], embedder=None,
                acl: list[str] | None = None) -> dict[str, Callable]:
    """The MCP tools as plain functions, keyed by tool name. acl=None returns every source.

    search, read_file and list_sources are always present; the MOAB fact tools when a
    domain runs the fact extractors, the E3SM lookups when a domain parses CIME XML.
    """
    domains = [domains] if isinstance(domains, DomainConfig) else list(domains)
    names = [d.name for d in domains]
    visible: dict[str, object] = {}
    for d in domains:
        for s in d.sources:
            if (acl is None or s.acl_group in acl) and s.name not in visible:
                visible[s.name] = s
    roots = {name: s.local_path.resolve() for name, s in visible.items() if s.type == "git_repo"}
    first = domains[0] if domains else None
    default_repo = (first.apidocs.get("source") if first else "") or next(
        (s.name for s in (first.sources if first else []) if s.type == "git_repo"), "")
    docs_domains = [d for d in domains if d.apidocs]
    shas: dict[str, str] = {}

    def unknown_source(source):
        return {"error": "unknown source", "sources": sorted(visible)}

    def shown(f) -> bool:
        # Facts from indexes built before facts carried a source have source "".
        return f["domain"] in names and (f["source"] in visible or not f["source"])

    def facts(kind, key, **kw):
        return [f for f in store.lookup(kind, key, **kw) if shown(f)]

    def suggest(kind, name):
        keys = {f["key"].lower(): f["key"] for f in store.list_facts(kind) if shown(f)}
        return [keys[m] for m in difflib.get_close_matches(name.lower(), keys, n=5)]

    def docs_version():
        rows = [s for s in store.stats()["sources"]
                if s["source"] == APIDOCS and s["domain"] in {d.name for d in docs_domains}]
        return rows[0]["version"] if rows else None

    def search(query: str, k: int = 8, source: str | None = None, kind: str | None = None,
               domain: str | None = None, rerank: bool | None = None) -> list[dict] | dict:
        """Hybrid keyword + semantic search over docs, code, configs, wiki pages, papers
        and extracted facts.

        source: optional source name from `list_sources`, e.g. "E3SM", "CIME", "moab", "e3sm-papers".
        kind: optional, one of doc | code | config | fact | paper | wiki.
        domain: optional domain name, e.g. "e3sm" or "moab".
        rerank: if true, apply cross-encoder reranking when KB_RERANK_MODEL is set.
        """
        if source is not None and source not in visible:
            return unknown_source(source)
        if domain is not None and domain not in names:
            return {"error": "unknown domain", "domains": names}
        t0 = time.time()
        hits = store.search(query, k=min(max(k, 1), MAX_HITS), embedder=embedder, source=source,
                            kind=kind, domain=domain or (names[0] if len(names) == 1 else None),
                            acl_groups=acl, rerank=rerank)
        hits = [h for h in hits if h.chunk.domain in names]
        _log_query(query, hits, int((time.time() - t0) * 1000))
        return [{
            "title": c.title, "path": c.path, "source": c.source, "kind": c.kind, "domain": c.domain,
            "start_line": c.start_line, "end_line": c.end_line, "version": c.version,
            "url": c.url, "doc_url": c.meta.get("doc_url") or None, "cite": c.cite,
            "text": c.text[:SNIPPET_CHARS] + ("…" if len(c.text) > SNIPPET_CHARS else ""),
        } for c in (h.chunk for h in hits)]

    # ---- E3SM: facts parsed from CIME XML ---------------------------------
    def lookup_compset(name: str) -> list[dict]:
        """Exact compset lookup by alias (e.g. WCYCL1850) or long name."""
        return [f for f in store.lookup("compset", name, fuzzy=True) if shown(f)]

    def lookup_grid(alias: str) -> list[dict]:
        """Model grid alias (e.g. ne30pg2_r05_IcoswISC30E3r5) -> component grids and mask.
        Also resolves single grid names (e.g. ne30np4.pg2) to their nx/ny description."""
        rows = [f for f in store.lookup("grid", alias, fuzzy=True) if shown(f)]
        return rows or [f for f in store.lookup("grid_domain", alias, fuzzy=True) if shown(f)]

    def lookup_machine(name: str) -> list[dict]:
        """Machine settings from config_machines.xml (e.g. pm-cpu, chrysalis, frontier):
        compilers, MPI libs, tasks per node, inputdata and scratch roots, batch system."""
        return [f for f in store.lookup("machine", name, fuzzy=True) if shown(f)]

    def lookup_namelist_variable(name: str, component: str | None = None) -> list[dict]:
        """Namelist variable definition (type, group, valid values, description).
        component: optional, e.g. eam or elm."""
        rows = [f for f in store.lookup("namelist", name, fuzzy=True) if shown(f)]
        if component:
            rows = [r for r in rows if r["data"].get("component") == component]
        return rows

    # ---- MOAB: facts from the extractors ----------------------------------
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
            "call_sites": {s: n for s, n in store.count_facts("imoab_call", f["key"], f["domain"]).items()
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
        counts: dict[str, int] = {}
        for d in names:
            for s, n in store.count_facts("imoab_call", name, d).items():
                if s in visible and source in (None, s):
                    counts[s] = counts.get(s, 0) + n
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
                for f in store.list_facts("tool", source=source) if shown(f)]

    def compare_drivers(name: str) -> dict:
        """Compare an E3SM coupler file in driver-moab with its driver-mct counterpart:
        which routines are shared or unique, sizes, and the number of iMOAB calls.

        name: a file stem (e.g. cplcomp_exchange_mod) or a path in either driver. When a stem
        names several files, other_matches lists the paths of the ones not returned.
        """
        rows = facts("driver_pair", name)
        if not rows:
            want = name.strip("/")
            rows = [f for f in store.list_facts("driver_pair") if shown(f) and any(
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

    # ---- files and sources -------------------------------------------------
    def read_file(path: str, start_line: int = 1, end_line: int = 200, source: str = default_repo) -> dict:
        """Read lines of a file from an indexed checkout (at most 400 lines per call).

        path is relative to the source root, as in search results. source: a repository
        from `list_sources` (default: the first domain's main repository).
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
        """What is indexed: each source, its domain, the revision it was indexed at, and its size."""
        rows = {(s["domain"], s["source"]): s for s in store.stats()["sources"]}
        out = []
        for d in domains:
            for s in d.sources:
                if visible.get(s.name) is s:
                    r = rows.get((d.name, s.name))
                    out.append({"name": s.name, "domain": d.name, "revision": r["version"] if r else None,
                                "url": s.url, "chunks": r["chunks"] if r else 0})
            if d.apidocs.get("base_url"):
                r = rows.get((d.name, APIDOCS))
                out.append({"name": APIDOCS, "domain": d.name, "revision": r["version"] if r else None,
                            "url": d.apidocs["base_url"], "chunks": 0})
        return out

    tools = [search]
    if any(isinstance(d.structured, dict) and d.structured for d in domains):
        tools += [lookup_compset, lookup_grid, lookup_machine, lookup_namelist_variable]
    if any(isinstance(d.structured, list) and d.structured for d in domains):
        tools += [lookup_imoab_function, find_imoab_calls, lookup_tool, list_tools, compare_drivers,
                  lookup_api_doc]
    tools += [read_file, list_sources]
    return {fn.__name__: fn for fn in tools}


def acl_from_env() -> list[str]:
    """ACL groups this process may return (KB_ACL_GROUPS, default public)."""
    return [g.strip() for g in os.environ.get("KB_ACL_GROUPS", "public").split(",") if g.strip()]


def build_server(db_path: str | Path, domains: list[DomainConfig]):
    """MCP server over every domain in `domains`."""
    mcp = _Server("e3sm-moab-kb", instructions=INSTRUCTIONS)
    for fn in build_tools(Store(db_path), domains, embedder_from_env(), acl_from_env()).values():
        mcp.tool()(fn)
    return mcp
