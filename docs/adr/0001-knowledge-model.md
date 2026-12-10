# ADR 0001: Documents first; evidence-backed entities and relationships beside them

Status: accepted 2026-12-10

## Context
Answers must cite sources at an exact revision. The index holds chunks (documents, code,
papers) and exact facts (CIME XML, iMOAB functions and call sites, tools, driver pairs). The
MOAB seed evaluation reports that coupler, MCT vs MOAB and TempestRemap questions retrieved
no passage from the expected file (0 of 12), and that prose outranks Fortran under BM25
(docs/FINETUNE_SOPHIA.md, 2026-12-09).

## Options
1. Keep retrieval over chunks and facts only.
2. Replace retrieval with a knowledge graph.
3. Add entities and relationships beside chunks; graph traversal adds candidates to retrieval.

## Decision
Option 3. Source documents remain the evidence of record. Every relationship carries
provenance (source, full commit SHA or document version, path, line span, URL, observation
time, ACL group, extraction method). The first relationships come from existing parsers
(`imoab_call`, `driver_pair`, `imoab_function`, `tool`), not from a model. Model-inferred
relationships, when added, are stored with `extraction_method = model` and are never shown as
verified.

## Consequences
New tables and a graph lane in `Store.search`, off by default until the seed evaluation shows
a gain. A graph cannot recover sources that are not indexed (`mct`, `tempestremap` have 0
chunks in the evaluation index), so corpus coverage is fixed separately.
