"""MCP server exposing the knowledge base as tools.

Run over stdio (for Claude Desktop / Claude Code / IDEs on the same machine):
    kb serve --db data/kb.sqlite --domain config/domains/e3sm.yaml
or over HTTP on a GPU/login node:
    kb serve --transport streamable-http --port 8765 ...

Environment:
    KB_ACL_GROUPS   comma list of groups this server may return (default: public)
    KB_EMBED_MODEL / KB_EMBED_URL   enable hybrid search (see embeddings.py)
"""

from __future__ import annotations

import os
from pathlib import Path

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

INSTRUCTIONS = """Knowledge base for E3SM and MOAB: docs and source code of
E3SM, CIME (at the commit E3SM pins) and MOAB, CIME XML configuration, MOAB
tools and the iMOAB API, and publications.

Use `search` for free-text questions. Use the `lookup_*` tools for exact facts:
compsets, grids, machines and namelist variables (E3SM); command-line options
of MOAB tools such as mbtempest, and iMOAB API functions (MOAB). Use
`read_file` to open more of a file a result points to.

Citation rules: every result carries `cite` (a readable reference) and `url`
(a permalink at the indexed commit, or a DOI). Every factual statement in your
answer must be backed by a result you retrieved, cited inline as [n] with a
numbered source list of `cite` + `url` at the end. Do not cite anything you did
not retrieve. If nothing retrieved supports an answer, say so. Results carry the
version they were indexed from; mention it when versions may differ."""


def build_server(db_path: str | Path, domains: list[DomainConfig]):
    store = Store(db_path)
    embedder = embedder_from_env()
    acl = [g.strip() for g in os.environ.get("KB_ACL_GROUPS", "public").split(",") if g.strip()]
    repos = {s.name: s for d in domains for s in d.sources if s.type == "git_repo"}
    roots = {name: s.local_path.resolve() for name, s in repos.items()}
    mcp = _Server("e3sm-moab-kb", instructions=INSTRUCTIONS)

    def _hit(n, h):
        c = h.chunk
        return {
            "n": n, "title": c.title, "kind": c.kind, "source": c.source, "path": c.path,
            "lines": f"{c.start_line}-{c.end_line}", "version": c.version, "url": c.url,
            "cite": c.cite, "domain": c.domain,
            **({"repo": c.meta["repo"], "commit": c.meta["commit"]} if c.meta.get("commit") else {}),
            "text": c.text[:SNIPPET_CHARS] + ("…" if len(c.text) > SNIPPET_CHARS else ""),
        }

    @mcp.tool()
    def search(query: str, k: int = 8, kind: str | None = None, source: str | None = None,
               domain: str | None = None) -> list[dict]:
        """Hybrid keyword + semantic search over docs, code, configs and papers.

        kind: optional filter, one of doc | code | config | fact | paper | wiki.
        source: optional source name, e.g. "E3SM", "CIME", "MOAB", "e3sm-papers" or "e3sm-confluence".
        domain: optional domain, "e3sm" or "moab".
        """
        hits = store.search(query, k=min(max(k, 1), 25), embedder=embedder, domain=domain,
                            source=source, kind=kind, acl_groups=acl)
        return [_hit(i, h) for i, h in enumerate(hits, 1)]

    @mcp.tool()
    def lookup_compset(name: str) -> list[dict]:
        """Exact compset lookup by alias (e.g. WCYCL1850) or long name."""
        return store.lookup("compset", name)

    @mcp.tool()
    def lookup_grid(alias: str) -> list[dict]:
        """Model grid alias (e.g. ne30pg2_r05_IcoswISC30E3r5) -> component grids and mask.
        Also resolves single grid names (e.g. ne30np4.pg2) to their nx/ny description."""
        return store.lookup("grid", alias) or store.lookup("grid_domain", alias)

    @mcp.tool()
    def lookup_machine(name: str) -> list[dict]:
        """Machine settings from config_machines.xml (e.g. pm-cpu, chrysalis, frontier):
        compilers, MPI libs, tasks per node, inputdata and scratch roots, batch system."""
        return store.lookup("machine", name)

    @mcp.tool()
    def lookup_namelist_variable(name: str, component: str | None = None) -> list[dict]:
        """Namelist variable definition (type, group, valid values, description).
        component: optional, e.g. eam or elm."""
        rows = store.lookup("namelist", name)
        if component:
            rows = [r for r in rows if r["data"].get("component") == component]
        return rows

    @mcp.tool()
    def lookup_tool_option(tool: str, option: str | None = None) -> list[dict]:
        """Command-line options of a MOAB tool (e.g. tool="mbtempest", option="order"),
        parsed from its source. Omit option to list all options of the tool."""
        if option:
            rows = store.lookup("tool_option", f"{tool} --{option.lstrip('-')}")
            if not rows:
                rows = [r for r in store.lookup("tool_option", option.lstrip("-"))
                        if r["data"].get("tool") == tool]
            return rows
        return store.lookup("tool_option", f"{tool} --", limit=200)

    @mcp.tool()
    def lookup_api(name: str) -> list[dict]:
        """Documented C API function (e.g. iMOAB_LoadMesh, iMOAB_ComputeScalarProjectionWeights):
        brief, parameters, collective/local, and signature."""
        return store.lookup("api", name)

    @mcp.tool()
    def read_file(path: str, start_line: int = 1, end_line: int | None = None,
                  source: str = "E3SM") -> dict:
        """Read lines of a file from an indexed repository: "E3SM", "CIME" or "MOAB"
        (max 400 lines per call). Returns a permalink to cite."""
        root = roots.get(source)
        if root is None:
            return {"error": f"unknown source {source!r}; known: {sorted(roots)}"}
        target = (root / path).resolve()
        if root not in target.parents or not target.is_file():
            return {"error": f"{path} is not a file inside {source}"}
        lines = target.read_text(errors="replace").splitlines()
        start = max(1, start_line)
        end = min(len(lines), end_line or start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1)
        body = "\n".join(f"{i:6d}  {lines[i - 1]}" for i in range(start, end + 1))
        sha, version = repo_revision(root)
        rel = target.relative_to(root).as_posix()
        return {"path": rel, "start_line": start, "end_line": end, "total_lines": len(lines),
                "url": blob_url(repos[source].url, sha, rel, start, end),
                "cite": f"{source}: {rel} L{start}-{end}" + (f" @ {version}" if version else ""),
                "text": body}

    @mcp.tool()
    def list_sources() -> dict:
        """What is indexed: sources, their versions, chunk and fact counts."""
        return store.stats()

    return mcp
