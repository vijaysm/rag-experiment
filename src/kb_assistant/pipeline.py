"""Ingest every source of a domain into the store."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .apidocs import ApiDocIndex
from .chunking import Chunk
from .config import DomainConfig
from .embeddings import Embedder
from .extract.tools import _DOC_TITLE
from .facts import ExtractContext, Fact, run_extractors
from .ingest.cime_xml import ingest_structured
from .ingest.confluence import ingest_confluence
from .ingest.confluence_crawl import ingest_confluence_crawl
from .ingest.docs_site import ingest_docs_site
from .ingest.git_repo import ingest_git_repo, repo_revision, rev_mismatch
from .ingest.local_docs import ingest_local_docs
from .ingest.publications import ingest_publications
from .ingest.wordpress import ingest_wordpress
from .store import FACT_CHUNK_KINDS, Store, content_hash

log = logging.getLogger(__name__)

CONNECTORS = {
    "git_repo": ingest_git_repo,
    "local_docs": ingest_local_docs,
    "publications": ingest_publications,
    "docs_site": ingest_docs_site,
    "confluence": ingest_confluence,
    "wordpress": ingest_wordpress,
    "confluence_crawl": ingest_confluence_crawl,
}

# Crawlers create their cache directory on first run, so it need not exist beforehand.
_CRAWLED = ("docs_site", "confluence", "confluence_crawl")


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


def _replace_chunks(store: Store, domain: str, source: str, chunks: list[Chunk], incremental: bool) -> int:
    """Store a source's chunks. Incremental keeps unchanged chunks (and their vectors)
    and deletes only those that disappeared; otherwise the source is cleared first."""
    if incremental:
        # A chunk's id comes from where it is (path, start line, title), not from what it says,
        # so an edited file can keep its ids. Compare content too: a changed chunk loses its
        # vector and is embedded again. Chunks from before text_hash existed compare their text.
        old = {r[0]: r[1] or content_hash(r[2], r[3]) for r in store.db.execute(
            "SELECT id, text_hash, title, text FROM chunks WHERE domain=? AND source=?", (domain, source))}
        changed = [c.id for c in chunks if c.id in old and old[c.id] != content_hash(c.title, c.text)]
        if changed:
            store.db.executemany("DELETE FROM vectors WHERE chunk_id=?", [(i,) for i in changed])
            log.info("%s: %d chunks changed in place; their vectors will be rebuilt", source, len(changed))
        stale = set(old) - {c.id for c in chunks}
        if stale:
            store.delete_fts(stale)
            store.db.executemany("DELETE FROM vectors WHERE chunk_id=?", [(i,) for i in stale])
            store.db.executemany("DELETE FROM chunks WHERE id=?", [(i,) for i in stale])
            log.info("%s: removed %d stale chunks", source, len(stale))
        # Kept chunks are re-added with INSERT OR REPLACE; drop their FTS rows so they are not doubled.
        store.delete_fts(c.id for c in chunks if c.id in old)
    else:
        store.clear_source(domain, source)
    n = 0
    for i in range(0, len(chunks), 2000):
        n += store.add_chunks(chunks[i : i + 2000])
    return n


def unconfigured_sources(cfg: DomainConfig, store: Store) -> list[str]:
    """Sources the index holds for this domain that its YAML no longer names."""
    keep = {n for src in cfg.sources for n in (src.name, f"{src.name}:facts")} | {"apidocs"}
    return sorted(store.indexed_sources(cfg.name) - keep)


def prune_unconfigured(cfg: DomainConfig, store: Store) -> list[str]:
    """Remove the chunks and records of sources no longer in the domain YAML. Reads no
    sources, so unlike a full ingest it is safe on a copied index (`kb prune`)."""
    pruned = unconfigured_sources(cfg, store)
    for name in pruned:
        store.clear_source(cfg.name, name)
        store.forget_source(cfg.name, name)
        log.info("%s: removed (no longer in %s)", name, cfg.name)
    store.commit()
    return pruned


def ingest_domain(cfg: DomainConfig, store: Store, only: list[str] | None = None,
                  embedder: Embedder | None = None, incremental: bool = True) -> dict:
    """Index the domain's sources (all, or those named in `only`) and rebuild its facts.

    Missing checkouts, a missing API-docs cache and failing extractors are reported, not raised.
    """
    extractors = isinstance(cfg.structured, list) and bool(cfg.structured)
    apidocs = ApiDocIndex.load(cfg.apidocs.get("cache_dir"))
    # The extractors need every checkout's file listing; ingest reuses it.
    ctx = ExtractContext.from_sources(cfg.name, cfg.sources, apidocs) if extractors else None
    doc_source = cfg.apidocs.get("source", "")
    doc_root = ctx.root(doc_source) if ctx and doc_source in ctx.sources else None
    linker = _DocLinker(apidocs, doc_source, doc_root)
    report: dict = {"sources": {}}
    # A partial ingest on a machine without the API-docs cache (a copied index, a fresh
    # worktree) keeps the docs facts and version it already has; a full ingest drops them.
    keep_apidocs = bool(only) and bool(cfg.apidocs) and not apidocs.available
    for src in cfg.sources:
        if only and src.name not in only:
            continue
        fn = CONNECTORS.get(src.type)
        if fn is None:
            log.warning("skipping %s: unknown source type %s", src.name, src.type)
            continue
        entry = {"status": "missing", "files": 0, "chunks": 0, "revision": "", "rev_mismatch": None}
        report["sources"][src.name] = entry
        if not src.local_path.exists() and src.type not in _CRAWLED:
            log.warning("skipping %s: %s does not exist", src.name, src.local_path)
            if src.type != "git_repo":
                # A removed catalog/folder must not leave stale, uncitable chunks behind.
                store.clear_source(cfg.name, src.name)
            continue
        version, kwargs = "", {}
        if src.type == "git_repo":
            entry["revision"], version = repo_revision(src.local_path)
            entry["rev_mismatch"] = rev_mismatch(src.local_path, src.rev)
            if ctx and src.name in ctx.files:
                kwargs = {"files": ctx.files[src.name]}
        elif src.type in _CRAWLED:
            version = time.strftime("%Y-%m-%d")
        chunks = []
        for chunk in fn(src, cfg.name, **kwargs):
            linker.link(chunk)
            chunks.append(chunk)
        n = _replace_chunks(store, cfg.name, src.name, chunks, incremental)
        store.record_source(cfg.name, src.name, version, n)
        store.commit()
        entry.update(status="ok", files=len({c.path for c in chunks}), chunks=n)
        log.info("%s: %d chunks", src.name, n)

    if extractors:
        # Facts span sources (call sites, driver pairs), so they are always rebuilt as a whole.
        facts, report["extractors"] = run_extractors(ctx, cfg.structured)
        versions = {name: repo_revision(ctx.root(name))[1] for name in ctx.sources}
        store.clear_facts(cfg.name, keep_kinds=("api_doc",) if keep_apidocs else ())
        if keep_apidocs:
            report["kept"] = "api_doc facts (API-docs cache missing)"
            log.warning("API-docs cache missing: keeping the index's api_doc facts (partial ingest)")
        store.add_facts(cfg.name, facts, versions)
        for src in cfg.sources:
            store.clear_source(cfg.name, f"{src.name}:facts")
        store.add_chunks([_fact_chunk(cfg, f, versions.get(f.source, ""))
                          for f in facts if f.kind in FACT_CHUNK_KINDS and f.source in ctx.sources])
        report["facts"] = len(facts)
        report["tools_unparsed"] = sorted({f.key for f in facts
                                           if f.kind == "tool" and not f.data.get("options_parsed")})
    elif cfg.structured and (not only or cfg.structured.get("repo") in only):
        src = cfg.source(cfg.structured["repo"])
        if src.local_path.exists():
            facts, fact_chunks, version = ingest_structured(cfg.structured, src, cfg.name)
            store.clear_facts(cfg.name)
            store.add_facts(cfg.name, facts, version)
            store.clear_source(cfg.name, f"{src.name}:facts")
            for c in fact_chunks:
                c.source = f"{src.name}:facts"
            store.add_chunks(fact_chunks)
            report["facts"] = len(facts)
            log.info("facts: %d", len(facts))
    # A source removed from (or renamed in) the domain YAML must not leave stale chunks behind.
    unconfigured = unconfigured_sources(cfg, store)
    if only and unconfigured:
        # A partial ingest leaves them, but says so: a renamed source otherwise sits beside its
        # new name as a duplicate (round 1's "MOAB" beside round 2's "moab").
        report["unconfigured"] = unconfigured
        log.warning("not in %s, kept by a partial ingest: %s", cfg.name, ", ".join(unconfigured))
    if not only:
        pruned = prune_unconfigured(cfg, store)
        if pruned:
            report["pruned"] = pruned
    if cfg.apidocs:
        report["apidocs"] = {"available": apidocs.available, "version": apidocs.version}
        report["doc_url"] = {"resolved": linker.resolved, "unresolved": linker.unresolved}
        # The docs version is kept with the sources so the index can say which docs its links point to.
        if not keep_apidocs:
            store.forget_source(cfg.name, "apidocs")
        if apidocs.available:
            store.record_source(cfg.name, "apidocs", apidocs.version, 0)
    store.commit()

    if embedder is not None:
        report["embedded"] = embed_missing(store, cfg.name, embedder)
    return report


def embed_missing(store: Store, domain: str | None, embedder: Embedder, batch: int = 512) -> int:
    """Embed the chunks that have no vector, committing after each batch so an interrupted
    run resumes where it stopped. Reads no sources and changes no chunks or facts, so it is
    safe on an index built elsewhere (`kb embed`)."""
    todo = store.chunks_without_vectors(domain)
    log.info("embedding %d chunks%s", len(todo), f" in {domain}" if domain else "")
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        texts = [p[1] for p in part]
        try:
            vecs = embedder.embed(texts, is_query=False)
        except TypeError:  # embedders without query/document prefixes
            vecs = embedder.embed(texts)
        store.add_vectors([p[0] for p in part], vecs)
        store.commit()
    return len(todo)
