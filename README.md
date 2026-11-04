# E3SM + MOAB knowledge assistant (MCP server + retrieval)

An MCP server that answers E3SM and MOAB questions from an index of the E3SM
and MOAB repositories (docs, CIME XML configs, MOAB tools and the iMOAB API,
code), the E3SM Confluence wiki, and a citable catalog of publications. Slack
comes later.

**Every result carries a citation**: `cite` (readable reference) and `url`
(a GitHub/Bitbucket permalink at the indexed commit, a DOI for papers, or the
Confluence page URL and version for wiki pages). The
server instructions and the `kb ask` prompt require answers to cite retrieved
results inline as `[n]` and never to cite anything that was not retrieved.

Each knowledge domain is a YAML file in `config/domains/` (`e3sm.yaml`,
`moab.yaml`); all of them are loaded unless you pass `--domain`.

## Quick start

```bash
pip install -e '.[pdf]'               # Python >= 3.10
kb repos sync                         # E3SM (GitHub), CIME at E3SM's pin, MOAB (Bitbucket)
kb papers fetch --mailto you@anl.gov  # build publication catalogs (OpenAlex), see below
kb -v ingest                          # writes data/kb.sqlite
kb search "how do I generate mapping files for a new grid"
kb lookup grid ne30pg2_r05_IcoswISC30E3r5
kb lookup tool_option "mbtempest --order"
kb lookup api iMOAB_LoadMesh
kb eval eval/e3sm_seed.yaml && kb eval eval/moab_seed.yaml
```

## Code repositories: E3SM, CIME and MOAB

`kb repos sync` makes shallow (depth 1) checkouts under `data/repos/`:

| Source | Repository | Commit indexed |
| --- | --- | --- |
| `E3SM` | github.com/E3SM-Project/E3SM | tip of `ref` (master) |
| `CIME` | github.com/ESMCI/cime | exactly the commit E3SM pins for its `cime` submodule |
| `MOAB` | bitbucket.org/fathomteam/moab | tip of `ref` (master) |

CIME is its own source (`submodule_of: E3SM`, `submodule_path: cime`), so CIME
results cite the CIME repository at the pinned commit, e.g.
`CIME: CIME/case/case_submit.py L217-305 @ 25fbcb5 (E3SM pin)` with a GitHub
permalink. Files inside any submodule are skipped when indexing the parent, so
pointing `local_path` at a recursive checkout does not index them twice.

Every code chunk carries `repo`, `commit`, `path` and a line range; `cite` and a
permalink (`url`) are built from them, and MCP `search` results return all of it.
The E3SM index covers docs, `cime_config`, every component's Fortran/C/C++/Python
sources and namelist/registry XML, both coupler drivers (`driver-moab`,
`driver-mct`) and `share`; MOAB covers `src`, `tools`, `examples`, `itaps`,
`pymoab` and docs. Edit `include`/`exclude` in the domain YAML to change that.

Using your own checkout instead (e.g. a full clone with local branches): set
`local_path` to it. `kb repos sync` never touches a checkout that is not a clean
shallow clone it made; it reports "skipped" and indexes the files as they are.
`kb repos status` shows each source's commit and whether CIME matches E3SM's pin.

At the commits above (Nov 2026) indexing takes about 10 s on a laptop-class CPU:
E3SM ~33k chunks, CIME ~1.8k, MOAB ~5.8k, plus ~4.6k exact facts (~320 MB SQLite
before embeddings).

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
  the catalog starts from a curated, license-checked reference list,
  `config/references/e3sm_open_access.yaml` (110 papers and reports on E3SM, its
  components, MOAB, TempestRemap, MCT, PIO/SCORPIO, Kokkos, HOMME, MPAS, ELM;
  every DOI resolved against Crossref). Google Scholar has no API and its terms
  forbid crawling, so more papers come from [OpenAlex](https://openalex.org)
  search and from BibTeX exports:
  ```bash
  kb papers seed                              # load the curated reference list(s)
  kb papers fetch --mailto you@anl.gov        # add OpenAlex search results (domain YAML queries)
  kb papers import-bib --bib scholar.bib      # add a Google Scholar / Zotero BibTeX export
  kb papers enrich --mailto you@anl.gov       # refresh licenses + OA links (Crossref, Unpaywall)
  kb papers pdfs                              # download open PDFs (license tiers train,index)
  kb papers texts --dir fulltext/             # or link already-extracted texts (<doi>.txt)
  kb papers report                            # counts by license, PDFs, failures
  kb papers export-bib --out refs.bib         # citable reference list
  kb ingest --only e3sm-papers moab-papers
  kb eval eval/papers_seed.yaml
  ```
  **Licenses decide what is done with each paper** (`ingest/oa.py`): `train`
  (CC BY, CC BY-SA, CC0, public domain) is indexed in full and may feed
  fine-tuning; `index` (CC BY-NC/ND, arXiv, DOE public-access manuscripts on
  OSTI, free-to-read) is indexed in full for cited retrieval but kept out of
  training data by default; `metadata` (unknown) gets citation + abstract only.
  PDF downloads try the publisher, OSTI, arXiv and Copernicus links in turn and
  reject a PDF whose first page does not match the paper's title. Each paper
  becomes a chunk with its citation, DOI and license; full texts add one chunk
  per PDF page ("..., p.N") or per text block ("..., part N").
* **Your own manuscripts/talks:** put PDFs / Markdown / text under
  `data/manuscripts/` and add `<file>.meta.yaml` (doi, title, authors, year,
  venue) so they cite properly; then `kb ingest --only manuscripts`.
* **More repos** (CIME, e3sm_diags, zppy, E3SM Unified, Polaris ...): add another
  `git_repo` entry to a domain YAML. GitHub and Bitbucket permalinks are supported.
* **Confluence** (`type: confluence` sources `e3sm-confluence`, `moab-confluence`):
  pages from https://e3sm.atlassian.net/wiki are snapshotted to Markdown, one
  file per page at `data/confluence/<domain>/<SPACE>/<page_id>.md`, with front
  matter holding the page id, title, space, URL, version and last-modified date.
  Every chunk cites the page, e.g.
  `Confluence DOC: "Installing MOAB for E3SM" (v28, 2026-07-22), section "Testing"`
  plus its URL. `e3sm-confluence` takes whole spaces (DOC, ED, ET, IPD, EIDMG);
  `moab-confluence` takes MOAB-related pages from any space via CQL.
  ```bash
  export CONFLUENCE_EMAIL=you@anl.gov                  # Atlassian account
  export CONFLUENCE_API_TOKEN=...                      # id.atlassian.com > Security > API tokens
  kb confluence fetch                                  # all confluence sources; unchanged versions are skipped
  kb confluence fetch --since 2026-10-01               # incremental refresh
  kb confluence list                                   # print page citations
  kb ingest --only e3sm-confluence moab-confluence
  ```
  (Data Center / Server sites: set `CONFLUENCE_PAT` instead.) A snapshot made
  another way, e.g. through the Atlassian (Rovo) MCP connector, only needs the
  same file layout; `confluence.page_from_mcp` converts `getConfluenceContent`
  results. The wiki is for project members only, so these sources use
  `acl_group: e3sm-internal`; the server returns them only when
  `KB_ACL_GROUPS` includes `e3sm-internal`. `eval/confluence_seed.yaml` checks
  retrieval of wiki answers.
* **Slack:** planned as an allow-listed thread indexer. Every chunk has an
  `acl_group`, and the server only returns groups listed in `KB_ACL_GROUPS`
  (default `public`).

## Fine-tuning

See `finetune/README.md`. `finetune/build_sft_dataset.py` turns the indexed
facts into retrieval-aware (RAFT-style) training examples with citations;
`finetune/build_paper_corpus.py` turns license-cleared papers into
continued-pretraining text, generated RAFT Q&A, and held-out paper eval questions.

## Layout

```
config/domains/e3sm.yaml     E3SM repo, CIME facts, e3sm-papers, manuscripts
config/domains/moab.yaml     MOAB repo, mbtempest/iMOAB facts, moab-papers
config/references/           curated open-access reference lists (DOI, license, PDF links)
src/kb_assistant/
  ingest/git_repo.py         docs, configs, code -> chunks with GitHub permalinks
  ingest/cime_xml.py         compsets, grids, machines, namelists -> exact facts
  ingest/source_facts.py     MOAB tool options (addOpt) and iMOAB API docs -> exact facts
  ingest/publications.py     reference lists / OpenAlex / BibTeX -> citable catalog -> chunks
  ingest/oa.py               licenses + tiers, Crossref / Unpaywall lookups, PDF link fallbacks
  ingest/local_docs.py       manuscripts (PDF per page, Markdown by section)
  ingest/confluence.py       Confluence REST -> Markdown snapshot -> chunks citing page URL/version
  chunking.py                heading-aware Markdown, Fortran/C++/Python unit splitting
  store.py                   SQLite FTS5 (BM25) + vectors + facts; hybrid search
  server.py                  MCP server
  llm.py                     OpenAI-compatible client for vLLM-served models
  evaluate.py                retrieval recall@k / MRR
eval/*_seed.yaml             seed questions per domain (replace with real Slack/GitHub ones)
finetune/                    SFT dataset builder + notes
tests/                       python -m unittest discover tests
```
