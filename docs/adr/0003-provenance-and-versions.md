# ADR 0003: Provenance at an immutable revision; content identity separate from location

Status: accepted 2026-12-10 (history tables proposed for Phase 1)

## Context
A chunk id hashes domain, source, path, start line and title. An edited file therefore kept
chunk ids and, before schema version 2, kept the old embeddings (defect D1 in
docs/ASSESSMENT_2026-12-10.md). Ingest overwrites in place, so the index cannot say what it
held at an earlier revision.

## Decision
1. Chunks store `text_hash`; a chunk whose content changes loses its vector and is embedded
   again (implemented, schema v2).
2. Citations for code use the full commit SHA in the URL (already the case); the human
   version string (tag or `branch@short`) is display only.
3. Phase 1 adds a provenance table with `observed_at` per record and keeps superseded
   provenance rows instead of deleting them, so the system can state what it knew at a
   given time. Chunk text history is kept only where a question needs it (proposal, to be
   measured against index size).

## Consequences
"Not found in the indexed sources" and "the indexed revision is older than the question
asks about" become answerable from provenance rows.
