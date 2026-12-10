# Repository assessment, 2026-12-10 (Section 19 of the platform handoff)

Scope: a read-only inspection of `vijaysm/rag-experiment` with a unit test baseline. No code was
changed during the inspection; see "Status after review" at the end for what followed. Each claim below carries how it was established: **[run]** means a command was executed
here, **[code]** means it was read in the source at the stated commit, and **[doc]** means the
repository's own documentation reports it but it was not reproduced here.

## 1. Branch and commit

| Ref | SHA | Relation to `main` | Last commit |
| --- | --- | --- | --- |
| `main` | `15b7f746d16a65c124823c32741134dc3eef9a8b` | equals the handoff's baseline SHA | 2026-11-19 |
| `origin/integrate/moab-focus` | `aa9ac79c29425a9e731307cfdbcf763effbb25f9` | 36 ahead, 0 behind | 2026-12-10 |
| `origin/claude/gemma-testing-ladder` | | 10 ahead, all contained in `integrate` | 2026-12-02 |
| `origin/moab-focus` | | 5 ahead, all contained in `integrate` | 2026-12-02 |

[run] `git rev-list`, `git merge-base --is-ancestor`.

**Finding:** the handoff's baseline SHA is current for `main`, but `main` is not where the
work is. `integrate/moab-focus` adds 13,180 lines and 774 deletions over 100 files, including a
tool using agent, MOAB fact extractors, chat, and fine-tuning and deployment scripts. Several
"absent" rows in the handoff's Section 4 table are wrong for that branch. **This assessment
uses `integrate/moab-focus` (aa9ac79) as the working baseline** and notes where `main` differs.

## 2. Repository tree and architecture

Package `kb_assistant` (src layout, setuptools, entry point `kb`), 7,848 lines of Python under
`src/` [run `wc -l`].

```
src/kb_assistant/
  config.py          domain YAML -> DomainConfig / SourceConfig (dataclasses, light validation)
  chunking.py        Chunk dataclass; id = sha1(domain|source|path|start_line|title)[:16]
  store.py           SQLite: chunks, chunks_fts (FTS5), vectors, facts, sources; hybrid search
  pipeline.py        ingest_domain: per source chunking, incremental replace, fact extraction
  facts.py           Fact dataclass + extractor registry (EXTRACTORS, @extractor)
  extract/           imoab.py (functions + call sites), tools.py, drivers.py, apidocs.py
  ingest/            git_repo, repos (clone/pin/sparse), local_docs, docs_site, confluence,
                     confluence_crawl, wordpress, publications (OpenAlex/Crossref/BibTeX), oa, cime_xml
  apidocs.py         published Doxygen search index
  embeddings.py      optional sentence-transformers / remote embedder
  server.py          build_tools() -> MCP tools (FastMCP); ACL from KB_ACL_GROUPS
  agent/             backend (Anthropic, OpenAI, chat-completions), loop, tools, orchestrator,
                     answer_eval
  chat.py            multiturn chat with per turn retrieval and follow-up rewriting
  evaluate.py        retrieval eval (recall@k, MRR, nDCG@k) and answer eval
  llm.py, sft.py     generation helpers; fine-tuning data with tool calls
finetune/, scripts/  LoRA training, Sophia/ALCF PBS jobs, vLLM serving
paper/               manuscript (LaTeX) on RAFT fine-tuning of Gemma 4 E4B
```

Data flow (all [code]):
`kb fetch` (clone at pinned `rev`, sparse) → `kb ingest` (sources → chunks + facts → SQLite) →
`kb search` / MCP `search` (RRF fusion of BM25 lanes, the exact fact lane, a component lane and
an optional dense lane, with an optional cross-encoder rerank) → `kb ask` (agent orchestrator)
or `kb chat` (single pass RAG per turn).

## 3. Database schema and migrations

[code `store.py` L25 to L43] One SQLite file, WAL mode.

| Table | Key | Provenance fields present |
| --- | --- | --- |
| `chunks` | `id` (hash above) | domain, source, kind, path, start/end line, `url` (permalink at full SHA for git), `version` (human: tag or `branch@short`), `acl_group`, `meta` JSON |
| `chunks_fts` | FTS5 (porter unicode61, falls back to unicode61) | title, path, text |
| `vectors` | `chunk_id` | float32 blob |
| `facts` | (domain, kind, source, key, path, line) | url, doc_url, version, data JSON, `extra_keys` (aliases) |
| `sources` | (domain, source) | version, n_chunks, ingested_at |

**Migration mechanism:** none formal. Tables use `CREATE ... IF NOT EXISTS`; one ad hoc migration
(`_migrate_facts`) detects a missing column and rebuilds `facts`. There is no `PRAGMA user_version`
or ordered migration list [run `grep`]. Phase 1 adds tables, so a version number is needed first.

**History:** ingest overwrites in place. Nothing records what the index held at an earlier
revision (see defect D1).

## 4. Ingestion, retrieval, CLI and MCP flow

**Ingestion** [code `pipeline.py`]: incremental by default. Per source it deletes chunks whose id
disappeared, reinserts the rest with `INSERT OR REPLACE`, and records `(version, n, ingested_at)`.
Sources removed from config are pruned. Fact extractors run per domain over checkouts present on
disk. One failing extractor does not stop the others.

**Retrieval** [code `store.py` `search`]: reciprocal rank fusion (k = 60) over these lanes:
BM25 over all chunks (title 5, path 3, text 1); BM25 over prose kinds only; BM25 over code when the
query looks code directed (regex); the exact fact lane (identifier tokens matched to fact keys and
aliases); one lane per component named in the query (path prefix); the dense lane when an
embedder is set. A small handwritten synonym map expands queries. ACL filtering happens
before ranking in both BM25 and vector paths.

**CLI** [run]: `main` has 11 subcommands; `integrate` has 16: `fetch, fetch-apidocs, repos,
ingest, search, lookup, serve, eval, ask, chat, eval-answers, sft-data, papers, confluence,
wordpress, stats`.

**MCP contract** [run `build_tools` on the shipped domain configs, ACL `public`]:

| `main` (15b7f74) | `integrate` (aa9ac79) |
| --- | --- |
| search, lookup_compset, lookup_grid, lookup_machine, lookup_namelist_variable, **lookup_tool_option, lookup_api**, read_file, list_sources | search, lookup_compset, lookup_grid, lookup_machine, lookup_namelist_variable, **lookup_imoab_function, find_imoab_calls, lookup_tool, list_tools, compare_drivers, lookup_api_doc**, read_file, list_sources |

The contract has already changed between the branches: two tools were removed and six added.
"Preserve the public MCP contract" needs a decision on which one is canonical (question Q2).

**Agent** [code `agent/orchestrator.py`, `loop.py`, `tools.py`]: `kb ask` runs either `single`
(one tool loop) or `multi`: a planner turn splits the question into at most 3 tasks, one
researcher tool loop runs per task (at most 12 steps each), then a writer turn. Citations are
checked in code: every URL in the answer must be a URL some tool returned in this run. On
failure the writer gets one revision, and anything left over is reported as `unverified`. A full JSONL
trace of prompts, model turns and tool calls can be written.

## 5. Tests and baseline results

No CI configuration exists (no `.github/`) [run `ls`]. Python 3.13.18, SQLite 3.53.1, fresh
venv, `pip install -e .`.

| Checkout | Command | Result |
| --- | --- | --- |
| `main` 15b7f74 | `python -m pytest -q` | **92 passed** in 3.6 s |
| `integrate` aa9ac79 | `python -m pytest -q -rs` | **387 passed, 4 skipped** in 23.7 s (skips: anthropic and openai SDKs absent) |
| `integrate` + `.[anthropic,openai]` (anthropic 2.20.0, openai 3.66.0) | `python -m pytest -q tests/test_agent_backends.py` | **26 passed, 1 failed** |

The failure is `OpenAIBackendTest.test_api_errors_become_backend_errors`. The test builds
`openai.APIConnectionError(request=None)`, which openai 3.66 rejects (`AttributeError: 'NoneType'
object has no attribute 'headers'`). It is a test fixture incompatibility; the backend code catches
`sdk.OpenAIError` and is not implicated [run + code]. Certainty about the cause: 95%.

**Retrieval baseline:** not reproduced here, because the evaluation index (the "bundle" on Sophia) and
the cloned corpora are not in this checkout. The repository reports [doc `FINETUNE_SOPHIA.md`, aa9ac79]
that the expected file reached the top 8 for **16 of 32** MOAB questions (BM25 only, no vectors):

| Category | Questions | Expected file in context |
| --- | --- | --- |
| tools | 8 | 8 |
| iMOAB (api + imoab) | 7 | 5 |
| mbtempest | 4 | 3 |
| coupler (driver-moab Fortran) | 5 | 0 |
| mct_vs_moab | 4 | 0 |
| tempestremap | 3 | 0 |
| examples | 1 | 0 |

The doc gives two causes: `mct` and `tempestremap` are configured but have 0 chunks, and for the coupler
questions 30 of 40 retrieved passages came from the GMD 2020 paper rather than `driver-moab`.

## 6. Verified capability matrix (integrate aa9ac79)

| Area | Status | Evidence |
| --- | --- | --- |
| YAML domains | **Implemented**, light validation (required keys, source type enum); no schema version | `config.py` |
| Git ingestion, pinned revisions, sparse checkout, SHA permalinks | **Implemented** | `ingest/repos.py`, `git_repo.py` |
| Incremental ingest | **Partial**: chunk level, with defect D1 | `pipeline._replace_chunks` |
| Publications (OpenAlex, Crossref, BibTeX, open access PDFs, title check) | **Implemented**; dedup and licensing not audited here | `ingest/publications.py`, `oa.py` |
| Docs: Markdown, docs sites, Confluence (export and crawl), WordPress | **Implemented** | `ingest/` |
| Structured facts: CIME XML, iMOAB functions and call sites, tools, driver pairs, API docs | **Implemented** | `extract/`, `cime_xml.py` |
| Lexical retrieval (FTS5 BM25, lanes, synonyms) | **Implemented** | `store.py` |
| Dense retrieval | **Implemented, optional**; not built for the evaluation index [doc] | `embeddings.py`, `search_vector` |
| Reranking | **Partial**: cross-encoder reloaded on every call (`CrossEncoder(model_name)` inside `rerank`) | `store.py` L436 |
| Exact lookup | **Implemented** (key or alias, optional fuzzy) | `Store.lookup` |
| MCP server | **Implemented**, 13 tools | `server.py` |
| Retrieval eval (recall@k, MRR, nDCG) and answer eval (citation validity, gold, content, judge) | **Implemented**; sets are small (15, 32, 13, 12, 43 items) | `evaluate.py`, `eval/` |
| Agentic orchestration | **Partial**: planner, researchers, writer, URL citation check, step budget, trace. Missing: intent routing, token, time and cost budgets, cancellation, evidence sufficiency outcomes, claim entailment | `agent/` |
| Conversational chat | **Implemented** (single pass per turn) | `chat.py` |
| Knowledge graph, entities, relationships | **Absent** as such. `imoab_call` and `driver_pair` facts are parser extracted relationships with file, line and SHA URL, but there is no entity table or traversal | `facts.py`, `extract/imoab.py` |
| Aliases | **Partial**: per fact `extra_keys`; global synonym dict | `store.py` |
| Provenance and versioning | **Partial**: SHA permalink, human version, ACL group per chunk; no per chunk observation time, no history | `store.py` |
| Durable research tasks | **Absent** | |
| Memory separation | **Absent** (chat history is in process only) | `chat.py` |
| Multimodal | **Absent** beyond PDF text | |
| ACL | **Partial**: per source group, filtered before ranking on all retrieval paths seen; no authentication; caveat D3 | `server.py`, `store.py` |
| Fine-tuning (RAFT data, LoRA, vLLM serving) | **Implemented**; central to the repo's own next-round plan | `finetune/`, `sft.py`, `scripts/sophia_ft/` |

## 7. Defects, security concerns and technical debt

**D1 (confirmed by execution, 98%): stale embeddings and lost history on incremental ingest.**
The chunk id hashes `domain|source|path|start_line|title`, not content or version. When a file
changes but a chunk keeps its start line and title, incremental ingest replaces the text in place,
keeps the old vector, and does not queue the chunk for re-embedding. A probe (`Store` plus
`pipeline._replace_chunks`, one chunk, text and version changed) printed: same id `True`;
stored text and version updated; vector rows `1`; `chunks_without_vectors` → `[]`; rows left
for the old version `0`. Dense retrieval therefore ranks changed code by its old meaning, and
the index cannot say what it held at an earlier SHA.

**D2 (95%):** the OpenAI backend test fixture fails under openai 3.66 (Section 5).

**D3 (code reading, 80% that it matters in practice):** `server.build_tools.shown()` returns facts
whose `source` is empty regardless of ACL (legacy indexes built before facts carried a source).
This is harmless for public CIME facts, but it is a path where ACL is not checked.

**D4:** when a trace path is given, agent traces write full tool results to disk, which can
include `e3sm-internal` Confluence text. The handoff asks not to log protected content.

**D5:** no CI, no schema version, and the MCP contract has drifted between branches without a contract
test. `tool_specs()` already produces the JSON schemas, so such a test is cheap.

**D6:** the reranker model is instantiated per query (latency only).

## 8. Gaps against the target architecture

1. A versioned schema and append-only source versions (prerequisite for temporal questions).
2. Entities, aliases, relationships and provenance as tables, with a graph lane in retrieval.
   The concrete measured gap is coupler and MCT vs MOAB retrieval (0 of 9).
3. Orchestrator budgets (tokens, time, cost), cancellation, explicit evidence sufficiency outcomes, and
   an "indexed vs exists" distinction in answers.
4. Corpus coverage: `mct` and `tempestremap` have 0 chunks [doc]. A graph cannot retrieve what is not indexed.
5. Durable tasks, memory separation, multimodal and execution layers (Phases 3 to 5, not started).
6. A larger benchmark (the repo's own plan already calls for 300+ held-out questions).

## 9. Proposed Phase 0 and Phase 1 breakdown

### Phase 0: foundation (small, each one reviewable patch)

| # | Change | Files | Acceptance |
| --- | --- | --- | --- |
| 0.1 | Merge `integrate/moab-focus` into `main` (or name it the baseline) | none | decision Q1 |
| 0.2 | Fix the openai fixture; add CI running pytest with and without `[anthropic,openai]` on 3.10 and 3.13 | `tests/test_agent_backends.py`, `.github/workflows/tests.yml` | 391 tests pass with extras |
| 0.3 | MCP contract snapshot test (tool names + JSON schemas from `tool_specs`) | `tests/test_mcp_contract.py`, `tests/data/mcp_contract.json` | any rename or removal fails CI |
| 0.4 | Schema versioning: `PRAGMA user_version` + ordered migrations; fold `_migrate_facts` in as v1 | `store.py`, `tests/test_store.py` | old index opens and upgrades; idempotent |
| 0.5 | Fix D1: store a content hash per chunk; on change, drop the vector so it is re-embedded | `store.py`, `pipeline.py`, `tests/test_pipeline.py` | the probe above inverts |
| 0.6 | Reproduce the retrieval baseline per category and commit the numbers with index SHAs | `docs/baseline/` | the table in Section 5 is reproduced or corrected |
| 0.7 | ADRs 1, 2, 5 and 10 from the handoff | `docs/adr/` | reviewed |

### Phase 1, first vertical slice: "coupler questions reach driver-moab code"

No LLM extraction. Every edge comes from parsers that already exist.

| # | Change | Files |
| --- | --- | --- |
| 1.1 | Migration v2: `entities`, `entity_aliases`, `relationships`, `provenance` (with full SHA, path, line span, URL, `observed_at`, `acl_group`, `extraction_method`) | `store.py` |
| 1.2 | `EntityStore` protocol + SQLite implementation | new `src/kb_assistant/graph.py` |
| 1.3 | Build the graph from facts deterministically: `imoab_function` → entity (description = Doxygen brief); `imoab_call` → `routine --calls--> iMOAB function`; `driver_pair` → `counterpart_of`; `tool` → entity; aliases from `extra_keys`. Rebuilt per ingest, idempotent | new `src/kb_assistant/graph_build.py`, `pipeline.py` |
| 1.4 | Graph lane in `Store.search` behind `KB_GRAPH=1` (default off): match the query to entities by identifier and by FTS over entity names and descriptions, take one hop, and add the chunks covering the provenance line spans as an RRF lane | `store.py`, new `entities_fts` |
| 1.5 | Additive MCP tool `related_entities(name)` returning edges with provenance URLs (so the citation checker accepts them) | `server.py` |
| 1.6 | Tests: each edge resolves to a URL at a full SHA whose line holds the call text; an edge from an `e3sm-internal` source is invisible under `public`; a rebuild is idempotent; graph off leaves `search` results byte identical | `tests/test_graph.py` |
| 1.7 | Benchmark: `kb eval eval/moab_seed.yaml` with graph off and on, per category, with latency | `docs/baseline/` |

Example of the intended path: "Where does the MOAB driver compute the atmosphere-ocean mesh
intersection?" → entity FTS matches the brief of `iMOAB_ComputeMeshIntersectionOnSphere` →
`calls` edges → call sites in `driver-moab/main/prep_*_mod.F90` → those chunks enter the
fusion. Whether this recovers most of the 9 coupler and MCT vs MOAB misses is a hypothesis
(about 60%), not a result; 1.7 measures it.

## 10. Risks and open questions

**Risks**
* Benchmark size: 32 MOAB items, 5 coupler items. A gain of one or two items is within noise. Report
  per item results, not only rates.
* Evaluator leakage: entity descriptions must come from Doxygen and source, never from the
  wording of eval questions. Curated aliases written while looking at `moab_seed.yaml` would
  inflate results.
* Coverage beats ranking: `mct` and `tempestremap` with 0 chunks cap 7 of 32 items, whatever the graph does.
* Append-only history grows the SQLite file. Keep the current view small and history in side tables.

**Decisions that need you**
* **Q1.** Baseline: take `integrate/moab-focus` as the working baseline and merge it to `main` before Phase 0?
* **Q2.** Canonical MCP contract: the `integrate` tool set (with `lookup_tool_option` and `lookup_api` retired),
  or keep `main`'s two tools as aliases?
* **Q3.** Ordering against the repo's own next-round plan (fine-tuning round 2). Both start with
  corpus coverage (ingest `mct` and `tempestremap`, build vectors). Should the graph slice come before
  or after fine-tuning round 2?
* **Q4.** Where the retrieval baseline runs: the Sophia bundle index, or a fresh MOAB-domain index built here
  in the cloud (public repos only, no Confluence).
* **Q5.** Push access: this session has read-only access. Patches can be delivered as files, or the repo can be
  attached with push access for branches under `claude/`.

## Status after review (2026-12-10)

Decisions: Q1 yes, `main` fast forwarded to aa9ac79 (no merge commit). Q2 the integrate tool set,
recorded in ADR 0004. Q5 work goes on branches off `main`. Q4 the cloud workspace cannot reach
bitbucket.org (MOAB) or web.cels.anl.gov (MOAB docs), so the comparable baseline runs on Sophia
with `scripts/retrieval_baseline.sh`.

Branch `claude/phase0-foundation`:

| Item | Status |
| --- | --- |
| 0.1 merge | done (`main` = aa9ac79) |
| 0.2 openai fixture, CI | done |
| 0.3 MCP contract snapshot | done |
| 0.4 schema version (`PRAGMA user_version` = 2) | done |
| 0.5 D1 stale vectors | done; the new tests fail on the old pipeline and pass on the fix |
| 0.6 retrieval baseline | script done; numbers pending a run on the Sophia index |
| 0.7 ADRs 0001 to 0004 | done |

Test suite on the branch: 398 passed with the anthropic and openai extras (Python 3.13).
