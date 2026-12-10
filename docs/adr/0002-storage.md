# ADR 0002: Keep SQLite; version the schema; migrate only on measured need

Status: accepted 2026-12-10

## Context
One SQLite file (FTS5, vectors as blobs, facts) is copied between a Mac, Sophia and other
nodes. Vector search keeps the matrix in memory (`store.py`). Before this ADR the schema had
no version; one ad hoc migration rebuilt `facts`.

## Decision
Keep SQLite. The schema version lives in `PRAGMA user_version` (`store.SCHEMA_VERSION`);
`Store._upgrade` applies numbered steps in order and refuses an index newer than the code.
Entity, relationship and provenance tables (ADR 0001) go into the same file behind a small
store protocol. PostgreSQL, pgvector, Neo4j or a workflow engine are considered only when a
benchmark or a concurrency requirement shows SQLite is insufficient.

## Consequences
Opening an index with newer code upgrades it in place; older code can still read it but
cannot add chunks to it. Copy shared indexes before upgrading
(`scripts/retrieval_baseline.sh` does).
