"""Ingest every source of a domain into the store."""

from __future__ import annotations

import logging
from pathlib import Path

from .apidocs import ApiDocIndex
from .chunking import Chunk
from .config import DomainConfig
from .embeddings import Embedder
from .extract.tools import _DOC_TITLE
from .facts import ExtractContext, Fact, run_extractors
from .ingest.git_repo import ingest_git_repo, repo_revision, rev_mismatch
from .ingest.local_docs import ingest_local_docs
from .store import FACT_CHUNK_KINDS, Store

log = logging.getLogger(__name__)

CONNECTORS = {"git_repo": ingest_git_repo, "local_docs": ingest_local_docs}


class _DocLinker:
    """Published API-doc URL for chunks of the source the documentation was built from."""

    def __init__(self, apidocs: ApiDocIndex, source: str, root: Path | None):
        self.apidocs, self.source, self.root = apidocs, source, root
        self.resolved = self.unresolved = 0
        self._page_ids: dict[str, str] = {}

    def _markdown_page(self, rel: str) -> str:
        """Page id from a Markdown file's '# Title {#id}' first line ("" when it has none)."""
        if rel not in self._page_ids:
            try:
                with open(self.root / rel, errors="replace") as fh:
                    m = _DOC_TITLE.match(fh.readline().rstrip("\n"))
            except OSError:
                m = None
            self._page_ids[rel] = (m.group(2) or "") if m else ""
        return self._page_ids[rel]

    def url(self, chunk: Chunk) -> str | None:
        page, anchor = chunk.meta.get("page"), chunk.meta.get("anchor", "")
        if not isinstance(page, str):  # not a Doxygen guide section
            page, anchor = (self._markdown_page(chunk.path) if chunk.path.endswith(".md") else ""), ""
        if page:
            url, _ = self.apidocs.resolve(page, "page")
            return f"{url}#{anchor}" if url and anchor and anchor != page else url
        return self.apidocs.resolve(chunk.path.rsplit("/", 1)[-1], "file")[0]

    def link(self, chunk: Chunk) -> None:
        if chunk.source != self.source or not self.apidocs.available:
            return
        url = self.url(chunk)
        if url:
            chunk.meta["doc_url"] = url
            self.resolved += 1
        else:
            self.unresolved += 1


def _fact_chunk(cfg: DomainConfig, fact: Fact, version: str) -> Chunk:
    return Chunk(
        domain=cfg.name,
        source=f"{fact.source}:facts",
        kind="fact",
        path=fact.path,
        title=f"{fact.kind} {fact.key}",
        text=fact.summary(),
        start_line=fact.line,
        end_line=fact.line,
        url=fact.url,
        version=version,
        acl_group=cfg.source(fact.source).acl_group,
        meta={"doc_url": fact.doc_url} if fact.doc_url else {},
    )


def ingest_domain(cfg: DomainConfig, store: Store, only: list[str] | None = None,
                  embedder: Embedder | None = None) -> dict:
    """Index the domain's sources (all, or those named in `only`) and re-extract its facts.

    Missing checkouts, a missing API-docs cache and failing extractors are reported, not raised.
    """
    apidocs = ApiDocIndex.load(cfg.apidocs.get("cache_dir"))
    ctx = ExtractContext.from_sources(cfg.name, cfg.sources, apidocs)
    doc_source = cfg.apidocs.get("source", "")
    linker = _DocLinker(apidocs, doc_source, ctx.root(doc_source) if doc_source in ctx.sources else None)
    report: dict = {"sources": {}}
    for src in cfg.sources:
        if only and src.name not in only:
            continue
        fn = CONNECTORS.get(src.type)
        if fn is None:
            log.warning("skipping %s: unknown source type %s", src.name, src.type)
            continue
        entry = {"status": "missing", "files": 0, "chunks": 0, "revision": "", "rev_mismatch": None}
        report["sources"][src.name] = entry
        if not src.local_path.exists():
            log.warning("skipping %s: %s does not exist", src.name, src.local_path)
            continue
        store.clear_source(cfg.name, src.name)
        version, kwargs = "", {}
        if src.type == "git_repo":
            entry["revision"], version = repo_revision(src.local_path)
            entry["rev_mismatch"] = rev_mismatch(src.local_path, src.rev)
            kwargs = {"files": ctx.files[src.name]}
        n, batch, paths = 0, [], set()
        for chunk in fn(src, cfg.name, **kwargs):
            linker.link(chunk)
            paths.add(chunk.path)
            batch.append(chunk)
            if len(batch) >= 2000:
                n += store.add_chunks(batch)
                batch = []
        n += store.add_chunks(batch)
        store.record_source(cfg.name, src.name, version, n)
        entry.update(status="ok", files=len(paths), chunks=n)
        log.info("%s: %d chunks", src.name, n)

    # Facts span sources (call sites, driver pairs), so they are always rebuilt as a whole.
    facts, report["extractors"] = run_extractors(ctx, cfg.structured)
    versions = {name: repo_revision(ctx.root(name))[1] for name in ctx.sources}
    store.clear_facts(cfg.name)
    store.add_facts(cfg.name, facts, versions)
    for src in cfg.sources:
        store.clear_source(cfg.name, f"{src.name}:facts")
    store.add_chunks([_fact_chunk(cfg, f, versions.get(f.source, ""))
                      for f in facts if f.kind in FACT_CHUNK_KINDS and f.source in ctx.sources])
    report["apidocs"] = {"available": apidocs.available, "version": apidocs.version}
    # The docs version is kept with the sources so the index can say which docs its links point to.
    store.forget_source(cfg.name, "apidocs")
    if apidocs.available:
        store.record_source(cfg.name, "apidocs", apidocs.version, 0)
    report["tools_unparsed"] = sorted({f.key for f in facts if f.kind == "tool" and not f.data.get("options_parsed")})
    report["doc_url"] = {"resolved": linker.resolved, "unresolved": linker.unresolved}
    store.commit()

    if embedder is not None:
        todo = store.chunks_without_vectors(cfg.name)
        log.info("embedding %d chunks", len(todo))
        for i in range(0, len(todo), 512):
            part = todo[i : i + 512]
            store.add_vectors([p[0] for p in part], embedder.embed([p[1] for p in part]))
            store.commit()
        report["embedded"] = len(todo)
    return report
