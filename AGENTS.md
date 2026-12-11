# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Cursor and similar) working in this
repository. Read it before changing anything. `README.md` is the user manual; this file is
about how to work on the code and the data safely.

## What this repository is

`kb-assistant`: a retrieval and MCP knowledge assistant for E3SM, CIME, MOAB/iMOAB,
TempestRemap, MCT and the E3SM coupler drivers (`driver-moab`, `driver-mct`), plus the
tooling to fine-tune a small model (Gemma 4 E4B, LoRA, on ALCF Sophia) on retrieval-grounded
answers. Every answer must cite what was retrieved, at an exact revision.

The pipeline is: `kb fetch` (pinned checkouts) → `kb ingest` (sources → chunks + facts in one
SQLite file) → `kb embed` (vectors) → `kb search` / `kb serve` (MCP) / `kb ask` / `kb chat` →
`kb eval` (retrieval) and `kb eval-answers` (answers) → `finetune/` (training data, LoRA).

## Layout

| Path | What is there |
| --- | --- |
| `src/kb_assistant/cli.py` | the `kb` command; global `--db` and `--domain` go before the subcommand |
| `src/kb_assistant/config.py` | domain YAML → `DomainConfig` / `SourceConfig` |
| `src/kb_assistant/pipeline.py` | `ingest_domain`: per-source chunking, incremental replace, fact extraction, prune |
| `src/kb_assistant/chunking.py` | `Chunk`, `Span`, splitters for Markdown, reST, Doxygen guides, code; `span_body` |
| `src/kb_assistant/semantic_chunks.py` | long prose sections → sentence/block units grouped at topic shifts |
| `src/kb_assistant/store.py` | SQLite store: chunks, FTS5, vectors, facts, sources; hybrid search with RRF and a per-document cap |
| `src/kb_assistant/embeddings.py` | local sentence-transformers or remote embedding endpoint |
| `src/kb_assistant/ingest/` | one module per source type: `git_repo`, `local_docs`, `docs_site`, `confluence`, `confluence_crawl`, `wordpress`, `publications`, `cime_xml`, `repos` |
| `src/kb_assistant/extract/` | fact extractors (iMOAB API, call sites, tools, driver pairs, API docs) |
| `src/kb_assistant/facts.py`, `apidocs.py` | fact model and the published MOAB Doxygen index |
| `src/kb_assistant/server.py` | MCP server; tool contract snapshot in `tests/mcp_contract.json` |
| `src/kb_assistant/agent/` | `kb ask` planner/researcher/writer and model backends |
| `src/kb_assistant/llm.py`, `chat.py` | RAG prompting and `kb chat` |
| `src/kb_assistant/evaluate.py`, `sft.py` | retrieval eval, answer eval, SFT data |
| `config/domains/{e3sm,moab}.yaml` | the sources of each domain, with pinned revisions |
| `eval/*.yaml` | seed question sets; `teacher_heldout.yaml` is held out from training |
| `knowledge/<topic>/` | source-grounded Markdown knowledge bases (see below) |
| `finetune/` | training-data builders, LoRA trainer, serving helper |
| `scripts/`, `scripts/sophia_ft/` | PBS jobs and helpers for ALCF (Sophia, Polaris) |
| `docs/` | runbooks, assessment, ADRs (`docs/adr/`), testing ladder |
| `paper/` | manuscript sources |
| `.claude/skills/knowledge-base-builder/` | skill that writes and checks `knowledge/` pages |
| `data/` | gitignored: checkouts, caches, indexes. Never commit anything from it |

## Setting up and testing

```bash
pip install -e .                    # Python >= 3.10; extras: [embed], [rerank], [anthropic], [openai], [train]
python -m pytest -q                 # about 420 tests, about a minute, no network, no GPU
```

* CI (`.github/workflows/tests.yml`) runs Python 3.10 and 3.13, with and without the
  `[anthropic,openai]` extras. Keep code 3.10-compatible: no syntax or standard-library
  APIs added in 3.11 or later (e.g. `tomllib`, `ExceptionGroup`) without a fallback.
* Tests are offline and build their own fixtures (`tests/fixtures.py`); `data/` is never
  needed. Do not add tests that touch the network, a GPU or a real index.
* On ALCF machines a shared conda environment may already have `kb` installed from another
  checkout. **Do not `pip install` into a shared environment.** Run this checkout's code with
  `PYTHONPATH=<checkout>/src python -m kb_assistant.cli ...` (the scripts in `scripts/` do).
* Every behaviour change comes with a test; every bug fix with a test that failed before.

## Data safety rules (hard rules)

1. **Indexes are private.** `kb*.sqlite` files contain internal Confluence text. Keep them
   mode 600, never commit, upload or publish them, and never paste their content into an
   external service.
2. **Work on copies.** Opening an index with newer code upgrades its schema in place
   (ADR 0002). Copy an index before experimenting; `scripts/retrieval_baseline.sh` copies for
   you.
3. **Never run a plain `kb ingest` on a copied index.** A source whose folder is missing on
   this machine is cleared. Use `kb ingest --only <source...>` for the sources you have, and
   `kb prune` (reads no sources) to remove renamed ones.
4. **Access control.** Only passages in `KB_ACL_GROUPS` (default `public`) go to a model.
   Never send `e3sm-internal` passages to an external model or service, and never put them
   in training data. Paper text goes into training only when its licence allows it.
5. **Secrets.** Tokens (`ALCF_AI_TOKEN`, `ANTHROPIC_API_KEY`, `KB_CONFLUENCE_TOKEN`, ...) come
   from the environment. Never write a token to a file, a log, a commit or memory. Do not read
   files whose purpose is to hold secrets (`envs.sh` and similar).
6. **Held-out sets.** Never overwrite `eval/teacher_heldout.yaml` or `eval/moab_seed.yaml`;
   add new sets beside them. Items in `teacher_heldout.yaml` must not appear in training data.
7. **Model weights stay private**: no uploads to a model hub.
8. **Installs.** If an install or download is denied, do not work around it; report it.

## Domains, sources and pins

* A domain is one YAML file in `config/domains/`. Each source has a `type` (one of the
  ingest modules), `local_path` (under `data/`, except `knowledge/`), `acl_group`, and
  `include`/`exclude` globs. Git sources are pinned with `rev` (a full 40-character SHA);
  `tests/test_domain_config.py` checks the list and the pins, so update it with the YAML.
* Citations are permalinks at the indexed commit. Changing a pin changes every chunk of that
  source; re-ingest it and rerun the retrieval baseline.
* Chunk ids hash `domain|source|path|start_line|title`, so a change to a splitter changes ids
  and forces re-embedding of the affected chunks (`kb embed` computes only missing vectors).

## Chunking

* Code: one chunk per routine (Fortran units, C/C++ functions, Python defs), windowed at
  `MAX_LINES`/`MAX_CHARS`.
* Prose (Markdown, reST, crawled pages): one chunk per heading section; a section longer than
  `MAX_CHARS` is cut into fixed line windows by default. With `KB_PROSE_CHUNKING=semantic`
  (opt-in until measured on the full prose corpus) it is split by `semantic_chunks` instead:
  sentences (punctuation-aware, with abbreviation and decimal guards) and whole blocks (code
  fences, tables, list items), grouped into 400–2400-character chunks cut at the least-similar
  gap (lexical TextTiling by default; `semantic_chunks.set_embedder` for embedding similarity).
* A span that splits a line carries its own text; ingesters must build chunk text with
  `span_body(lines, sp)`, never by slicing lines directly.

## Retrieval and evaluation

* `Store.search` fuses BM25 lanes, a prose lane, a code lane, component lanes, exact facts and
  (with `KB_EMBED_MODEL`/`KB_EMBED_URL`) dense vectors by reciprocal rank, then lets at most
  `KB_MAX_PER_DOC` (default 2) chunks of one file (not PDF pages or facts) into the leading results; the rest move
  behind. `max_per_doc=0` turns the cap off.
* `kb eval eval/<set>.yaml -k 8` counts a hit when a chunk's path contains an `expect_paths`
  entry and its text holds every `expect_text`; a `knowledge/` page counts too when its
  frontmatter `sources` names the expected file (marked `[via knowledge page]`).
* Before and after any retrieval change, run
  `scripts/retrieval_baseline.sh <index> <out_dir>` (add `KB_EMBED_MODEL=BAAI/bge-m3
  HF_HUB_OFFLINE=1` for hybrid) on the same index and compare `moab_seed.txt` and the other
  sets. Report numbers per set, not only the total.

## Knowledge bases (`knowledge/`)

Each `knowledge/<topic>/` holds Markdown pages written from the sources at pinned revisions
by the `knowledge-base-builder` skill: `kb.yaml` (repos, pins, tag vocabulary), pages with
YAML frontmatter (`id`, `title`, `summary`, `kind`, `level`, `tags`, `sources`, `status`),
`_map.md` (topic map), and generated `INDEX.md`/`tags.json`.

* Every code block is either verbatim with `<!-- src: repo:path#La-Lb -->` above it or marked
  `<!-- illustrative -->`. Claims not stated in the source start with "Inferred:".
* Before committing a page: `python .claude/skills/knowledge-base-builder/scripts/kb_check.py
  knowledge/<topic>` must report 0 errors; use `--show-cited <page>` to read the lines behind
  its links; then `kb_index.py knowledge/<topic>`.
* Pages are indexed by the `knowledge` source of the `moab` domain (`local_docs`, frontmatter
  parsed into chunk metadata). `INDEX.md` and `_*.md` are excluded.
* `status: reviewed` is for a domain expert's sign-off only, with `reviewed_by` and
  `reviewed_on` (kb_check requires both); agents set `checked` at most. An expert's resolution
  of a question a page raised goes into the page as theirs ("Resolution (expert review)"),
  next to the code facts at the pinned revision, with the change it implies.

## Fine-tuning and ALCF

* Runbooks: `docs/FINETUNE_SOPHIA.md`, `docs/RUNBOOK_SOPHIA_R2.md`, `scripts/sophia_ft/README.md`,
  `docs/ALCF_INFERENCE.md`. Follow them step by step; they record measured timings.
* Compute nodes have no internet without the proxy; set `HF_HUB_OFFLINE=1` and pre-download
  models to `HF_HOME` on a login node.
* Give each PBS job its own `-o` log. Do not `qdel` jobs you did not submit.
* Training data: `finetune/build_sft_dataset.py` (facts), `finetune/build_teacher_set.py`
  (RAFT teacher answers; `export --manifest` rebuilds passages by text hash). Distractor
  passages are drawn only from public doc/config/code chunks.

## Conventions

* Style: plain, short functions; docstrings that say why; no new dependencies without a
  reason in the commit message (core deps are pyyaml, numpy, lxml, mcp, pypdf).
* Commit messages: `area: what changed` in lower case (`store: ...`, `ingest: ...`,
  `knowledge: ...`, `docs: ...`), with a body that explains why and gives measured numbers
  when behaviour changes.
* Never commit to `main` directly; work on a branch. Do not force-push or merge.
* Do not commit `data/`, indexes, logs with passages, model weights, or `.claude/worktrees/`.
* Keep the MCP tool contract stable; if a tool changes, update `tests/mcp_contract.json` and
  say so in the commit.
* Update `README.md` or the relevant runbook when a command, option or default changes.
