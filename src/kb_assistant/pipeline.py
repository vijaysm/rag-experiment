"""Ingest every source of a domain into the store."""

from __future__ import annotations

import logging

from .config import DomainConfig
from .embeddings import Embedder
from .ingest.cime_xml import ingest_structured
from .ingest.confluence import ingest_confluence
from .ingest.wordpress import ingest_wordpress
from .ingest.git_repo import ingest_git_repo, repo_revision
from .ingest.local_docs import ingest_local_docs
from .ingest.publications import ingest_publications
from .store import Store

log = logging.getLogger(__name__)

CONNECTORS = {
    "git_repo": ingest_git_repo,
    "local_docs": ingest_local_docs,
    "publications": ingest_publications,
    "confluence": ingest_confluence,
    "wordpress": ingest_wordpress,
}


def ingest_domain(cfg: DomainConfig, store: Store, only: list[str] | None = None,
                  embedder: Embedder | None = None) -> dict:
    report = {}
    for src in cfg.sources:
        if only and src.name not in only:
            continue
        fn = CONNECTORS.get(src.type)
        if fn is None:
            log.warning("skipping %s: unknown source type %s", src.name, src.type)
            continue
        if not src.local_path.exists():
            log.warning("skipping %s: %s does not exist", src.name, src.local_path)
            if src.type != "git_repo":
                # A removed catalog/folder must not leave stale, uncitable chunks behind.
                store.clear_source(cfg.name, src.name)
            report[src.name] = "missing"
            continue
        store.clear_source(cfg.name, src.name)
        n, batch = 0, []
        for chunk in fn(src, cfg.name):
            batch.append(chunk)
            if len(batch) >= 2000:
                n += store.add_chunks(batch)
                batch = []
        n += store.add_chunks(batch)
        version = repo_revision(src.local_path)[1] if src.type == "git_repo" else ""
        store.record_source(cfg.name, src.name, version, n)
        report[src.name] = n
        log.info("%s: %d chunks", src.name, n)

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
            store.add_vectors([p[0] for p in part], embedder.embed([p[1] for p in part]))
            store.commit()
        report["embedded"] = len(todo)
    return report
