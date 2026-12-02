"""Ingest every source of a domain into the store."""

from __future__ import annotations

import hashlib
import logging
import time

from .config import DomainConfig
from .embeddings import Embedder
from .ingest.cime_xml import ingest_structured
from .ingest.confluence import ingest_confluence
from .ingest.wordpress import ingest_wordpress
from .ingest.confluence_crawl import ingest_confluence_crawl
from .ingest.docs_site import ingest_docs_site
from .ingest.git_repo import ingest_git_repo, repo_revision
from .ingest.local_docs import ingest_local_docs
from .ingest.publications import ingest_publications
from .store import Store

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


def _chunk_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def ingest_domain(cfg: DomainConfig, store: Store, only: list[str] | None = None,
                  embedder: Embedder | None = None, incremental: bool = True) -> dict:
    report = {}
    for src in cfg.sources:
        if only and src.name not in only:
            continue
        fn = CONNECTORS.get(src.type)
        if fn is None:
            log.warning("skipping %s: unknown source type %s", src.name, src.type)
            continue
        # docs_site/confluence_crawl create their cache on crawl, so don't require pre-existing dir
        if not src.local_path.exists() and src.type not in ("docs_site", "confluence", "confluence_crawl"):
            log.warning("skipping %s: %s does not exist", src.name, src.local_path)
            if src.type != "git_repo":
                # A removed catalog/folder must not leave stale, uncitable chunks behind.
                store.clear_source(cfg.name, src.name)
            report[src.name] = "missing"
            continue
        # For publications/local_docs that are missing, still clear stale as before
        if not src.local_path.exists():
            # docs_site will create cache during ingest; other types that are missing
            # have already been handled above
            pass
        # Incremental: keep track of existing IDs to preserve vectors for unchanged chunks
        existing_ids: set[str] = set()
        if incremental:
            rows = store.db.execute("SELECT id FROM chunks WHERE domain=? AND source=?", (cfg.name, src.name)).fetchall()
            existing_ids = {r[0] for r in rows}
        # Collect new chunks first, then diff
        new_chunks = list(fn(src, cfg.name))
        new_ids = {c.id for c in new_chunks}
        # Remove only stale chunks (present before but not in new set)
        if incremental and existing_ids:
            stale = existing_ids - new_ids
            if stale:
                store.db.executemany("DELETE FROM chunks_fts WHERE chunk_id=?", [(i,) for i in stale])
                store.db.executemany("DELETE FROM vectors WHERE chunk_id=?", [(i,) for i in stale])
                placeholders = ",".join("?" for _ in stale)
                store.db.execute(f"DELETE FROM chunks WHERE id IN ({placeholders})", list(stale))
                log.info("%s: removed %d stale chunks", src.name, len(stale))
        else:
            store.clear_source(cfg.name, src.name)
        # Add/replace all new chunks (INSERT OR REPLACE handles updates)
        n, batch = 0, []
        for chunk in new_chunks:
            batch.append(chunk)
            if len(batch) >= 2000:
                n += store.add_chunks(batch)
                batch = []
        n += store.add_chunks(batch)
        if src.type == "git_repo":
            version = repo_revision(src.local_path)[1]
        elif src.type in ("docs_site", "confluence", "confluence_crawl"):
            version = time.strftime("%Y-%m-%d")
        else:
            version = ""
        store.record_source(cfg.name, src.name, version, len(new_ids))
        store.commit()
        report[src.name] = n
        log.info("%s: %d chunks (%d new, %d stale removed)", src.name, len(new_ids), n, len(existing_ids - new_ids) if incremental else 0)

    st = cfg.structured
    if st and (not only or st.get("repo") in only):
        src = cfg.source(st["repo"])
        if src.local_path.exists():
            facts, fact_chunks, version = ingest_structured(st, src, cfg.name)
            store.clear_facts(cfg.name)
            store.add_facts(cfg.name, facts, version)
            store.clear_source(cfg.name, f"{src.name}:facts")
            for c in fact_chunks:
                c.source = f"{src.name}:facts"
            store.add_chunks(fact_chunks)
            report["facts"] = len(facts)
            log.info("facts: %d", len(facts))
    store.commit()

    if embedder is not None:
        todo = store.chunks_without_vectors(cfg.name)
        log.info("embedding %d chunks", len(todo))
        for i in range(0, len(todo), 512):
            part = todo[i : i + 512]
            # embed with doc prefix (is_query=False)
            texts = [p[1] for p in part]
            try:
                vecs = embedder.embed(texts, is_query=False)
            except TypeError:
                vecs = embedder.embed(texts)
            store.add_vectors([p[0] for p in part], vecs)
            store.commit()
        report["embedded"] = len(todo)
    return report
