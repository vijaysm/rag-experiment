# E3SM + MOAB knowledge assistant (MCP server + retrieval)

An MCP server that answers E3SM and MOAB questions from an index of the E3SM
and MOAB repositories (docs, CIME XML configs, MOAB tools and the iMOAB API,
code) and a citable catalog of publications. Slack and Confluence come later.

**Every result carries a citation**: `cite` (readable reference) and `url`
(a GitHub/Bitbucket permalink at the indexed commit, or a DOI for papers). The
server instructions and the `kb ask` prompt require answers to cite retrieved
results inline as `[n]` and never to cite anything that was not retrieved.

Each knowledge domain is a YAML file in `config/domains/` (`e3sm.yaml`,
`moab.yaml`); all of them are loaded unless you pass `--domain`.

## Quick start

```bash
pip install -e '.[pdf]'               # Python >= 3.10
git clone --depth 1 https://github.com/E3SM-Project/E3SM data/repos/E3SM
git clone --depth 1 https://bitbucket.org/fathomteam/moab.git data/repos/MOAB
kb papers fetch --mailto you@anl.gov  # build publication catalogs (OpenAlex), see below
kb -v ingest                          # writes data/kb.sqlite
kb search "how do I generate mapping files for a new grid"
kb lookup grid ne30pg2_r05_IcoswISC30E3r5
kb lookup tool_option "mbtempest --order"
kb lookup api iMOAB_LoadMesh
kb eval eval/e3sm_seed.yaml && kb eval eval/moab_seed.yaml
```

**Testing without a GPU first:** see [docs/TESTING.md](docs/TESTING.md) for the
ladder from a mock model and a laptop-sized Gemma (Ollama) or hosted Gemma, through
a CPU training smoke test, to a single GPU and then the cluster.

## Use it from Claude, Claude Code or an IDE (stdio)

```json
{
  "mcpServers": {
    "e3sm-kb": {
      "command": "kb",
      "args": ["--db", "/path/to/data/kb.sqlite", "serve"],
      "cwd": "/path/to/e3sm-assistant"
    }
  }
}
```

For a shared server on a GPU or login node:
`kb serve --transport streamable-http --host 0.0.0.0 --port 8765` (put it behind
your lab's SSO or an SSH tunnel; it has no auth of its own yet).

### Tools

| Tool | What it does |
| --- | --- |
| `search(query, k, kind, source, domain)` | Hybrid search: exact-identifier facts, BM25 over prose, BM25 over everything, a component lane when the question names one (EAM, ELM, MPAS-Ocean ...), and dense vectors if configured; fused by reciprocal rank |
| `lookup_compset(name)` | Alias or long name -> long name, file and line |
| `lookup_grid(alias)` | Grid alias -> component grids and mask |
| `lookup_machine(name)` | `config_machines.xml` entry: compilers, MPI libs, tasks per node, inputdata/scratch roots, batch system |
| `lookup_namelist_variable(name, component)` | Type, group, valid values, description |
| `lookup_tool_option(tool, option)` | MOAB tool flags parsed from source, e.g. `mbtempest --order` (omit option to list all) |
| `lookup_api(name)` | Documented iMOAB functions: brief, parameters, collective/local, signature |
| `read_file(path, start_line, end_line, source)` | Read more of an indexed file in `E3SM` or `MOAB` (max 400 lines; no path traversal); returns a permalink |
| `list_sources()` | What is indexed and at which commit |

## Use it with an open-weight model (e.g. Gemma) on your GPU node

```bash
vllm serve <gemma-model-id> --port 8000            # OpenAI-compatible API
export KB_LLM_URL=http://gpu-node:8000/v1 KB_LLM_MODEL=<gemma-model-id>
export KB_LLM_MERGE_SYSTEM=1                        # if the chat template rejects a system role
kb ask "What compset should I use for a fully coupled pre-industrial run?"
```

`kb ask` retrieves passages and asks the model to answer only from them with
`[n]` citations. Any MCP-capable agent framework can instead drive the model and
call the tools above.

### Optional: dense embeddings

```bash
pip install -e '.[embed]'
export KB_EMBED_MODEL=BAAI/bge-m3                   # local sentence-transformers
# or serve it: vllm serve BAAI/bge-m3 --task embed --port 8001
#              export KB_EMBED_URL=http://gpu-node:8001/v1
kb ingest --embed
```

## Adding sources

* **Publications** (`type: publications` sources `e3sm-papers`, `moab-papers`):
  Google Scholar has no API and its terms forbid automated crawling, so the
  catalog is built from [OpenAlex](https://openalex.org), which indexes the same
  literature with DOIs, abstracts and open-access PDF links:
  ```bash
  kb papers fetch --mailto you@anl.gov        # run the queries in each domain YAML
  kb papers import-bib --bib scholar.bib      # add a Google Scholar / Zotero BibTeX export
  kb papers pdfs                              # download open-access PDFs (optional)
  kb papers list                              # print formatted citations
  kb ingest --only e3sm-papers moab-papers
  ```
  Each paper becomes a chunk with its citation and DOI; downloaded PDFs add one
  chunk per page, cited as "Author et al. (year) ..., p.N". The catalog
  (`data/publications/*.jsonl`) is plain JSONL you can review and edit.
* **Your own manuscripts/talks:** put PDFs / Markdown / text under
  `data/manuscripts/` and add `<file>.meta.yaml` (doi, title, authors, year,
  venue) so they cite properly; then `kb ingest --only manuscripts`.
* **More repos** (CIME, e3sm_diags, zppy, E3SM Unified, Polaris ...): add another
  `git_repo` entry to a domain YAML. GitHub and Bitbucket permalinks are supported.
* **Slack / Confluence:** planned as live MCP tools (Rovo MCP with per-user
  OAuth) plus an allow-listed Slack thread indexer; every chunk already has an
  `acl_group`, and the server only returns groups listed in `KB_ACL_GROUPS`
  (default `public`).

## Fine-tuning

See `finetune/README.md`. `finetune/build_sft_dataset.py` turns the indexed
facts into retrieval-aware (RAFT-style) training examples with citations.

## Layout

```
config/domains/e3sm.yaml     E3SM repo, CIME facts, e3sm-papers, manuscripts
config/domains/moab.yaml     MOAB repo, mbtempest/iMOAB facts, moab-papers
src/kb_assistant/
  ingest/git_repo.py         docs, configs, code -> chunks with GitHub permalinks
  ingest/cime_xml.py         compsets, grids, machines, namelists -> exact facts
  ingest/source_facts.py     MOAB tool options (addOpt) and iMOAB API docs -> exact facts
  ingest/publications.py     OpenAlex / BibTeX -> citable paper catalog -> chunks
  ingest/local_docs.py       manuscripts (PDF per page, Markdown by section)
  chunking.py                heading-aware Markdown, Fortran/C++/Python unit splitting
  store.py                   SQLite FTS5 (BM25) + vectors + facts; hybrid search
  server.py                  MCP server
  llm.py                     OpenAI-compatible client for vLLM-served models
  evaluate.py                retrieval recall@k / MRR
eval/*_seed.yaml             seed questions per domain (replace with real Slack/GitHub ones)
finetune/                    SFT dataset builder + notes
tests/                       python -m unittest discover tests
```
