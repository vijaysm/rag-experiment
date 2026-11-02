# E3SM knowledge assistant (MCP server + retrieval)

An MCP server that answers E3SM questions from an index of the E3SM repository
(docs, CIME XML configs, code) and, later, manuscripts, Slack and Confluence.
Every result carries a GitHub permalink at the indexed commit so answers can cite
their source. Designed so MOAB can be added as a second domain
(`config/domains/moab.yaml`) without code changes.

## Quick start

```bash
pip install -e .                      # Python >= 3.10
git clone --depth 1 https://github.com/E3SM-Project/E3SM data/repos/E3SM
kb -v ingest                          # writes data/kb.sqlite
kb search "how do I generate mapping files for a new grid"
kb lookup grid ne30pg2_r05_IcoswISC30E3r5
kb lookup machine pm-cpu
kb eval eval/e3sm_seed.yaml           # retrieval recall@k on the seed questions
```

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
| `read_file(path, start_line, end_line)` | Read more of an indexed file (max 400 lines; no path traversal) |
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

* **Manuscripts:** put PDFs / Markdown / text under `data/manuscripts/` and run
  `kb ingest --only manuscripts` (needs `pip install -e '.[pdf]'`). Each PDF page
  becomes a citable chunk.
* **More repos** (CIME, e3sm_diags, zppy, E3SM Unified, Polaris ...): add another
  `git_repo` entry to `config/domains/e3sm.yaml`.
* **Slack / Confluence:** planned as live MCP tools (Rovo MCP with per-user
  OAuth) plus an allow-listed Slack thread indexer; every chunk already has an
  `acl_group`, and the server only returns groups listed in `KB_ACL_GROUPS`
  (default `public`).
* **MOAB:** copy `e3sm.yaml` to `moab.yaml`, point it at the MOAB repo and docs,
  and pass `--domain config/domains/moab.yaml` (repeatable).

## Fine-tuning

See `finetune/README.md`. `finetune/build_sft_dataset.py` turns the indexed
facts into retrieval-aware (RAFT-style) training examples with citations.

## Layout

```
config/domains/e3sm.yaml     sources + structured XML for the E3SM domain
src/kb_assistant/
  ingest/git_repo.py         docs, configs, code -> chunks with GitHub permalinks
  ingest/cime_xml.py         compsets, grids, machines, namelists -> exact facts
  ingest/local_docs.py       manuscripts (PDF per page, Markdown by section)
  chunking.py                heading-aware Markdown, Fortran/C++/Python unit splitting
  store.py                   SQLite FTS5 (BM25) + vectors + facts; hybrid search
  server.py                  MCP server
  llm.py                     OpenAI-compatible client for vLLM-served models
  evaluate.py                retrieval recall@k / MRR
eval/e3sm_seed.yaml          seed questions (replace with real Slack/GitHub ones)
finetune/                    SFT dataset builder + notes
tests/                       python -m unittest discover tests
```
