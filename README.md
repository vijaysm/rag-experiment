# E3SM + MOAB knowledge assistant (MCP server + retrieval)

An MCP server that answers E3SM and MOAB questions from an index of the E3SM,
CIME and MOAB repositories (docs, CIME XML configs, code), TempestRemap, MCT and
the E3SM MOAB and MCT coupler drivers, the MOAB documentation and SIGMA sites,
the E3SM Confluence wiki, and a citable catalog of publications. Slack comes
later.

**Every result carries a citation**: `cite` (readable reference) and `url`
(a GitHub/Bitbucket permalink at the indexed commit, a DOI for papers, or the
Confluence page URL and version for wiki pages). MOAB API results also carry
`doc_url`, a link to the published MOAB documentation when the symbol is
documented there. The server instructions, the `kb ask` agents and its
`--mode rag` prompt require answers to cite retrieved results and never to cite
anything that was not retrieved.

Each knowledge domain is a YAML file in `config/domains/` (`e3sm.yaml`,
`moab.yaml`); all of them are loaded unless you pass `--domain`.

| Domain | Sources |
| --- | --- |
| `e3sm` | `E3SM` and `CIME` (at E3SM's pin) with CIME XML facts, E3SM Confluence, `e3sm-papers`, manuscripts |
| `moab` | `moab`, `tempestremap`, `mct` (pinned by revision) and `e3sm` (`driver-moab`, `driver-mct`, component files that mention iMOAB, read from the `E3SM` checkout), with iMOAB/tool/driver facts; MOAB docs and SIGMA sites, MOAB Confluence pages, `moab-papers` |

## Quick start

```bash
pip install -e .                      # Python >= 3.10
kb repos sync                         # every git source (E3SM, CIME at E3SM's pin, pinned MOAB/TempestRemap/MCT); `kb fetch` is the same
kb fetch-apidocs                      # cache the published MOAB Doxygen search index into data/apidocs/
kb papers fetch --mailto you@anl.gov  # build publication catalogs (OpenAlex), see below
kb -v ingest                          # writes data/kb.sqlite
kb search "how do I generate mapping files for a new grid"
kb lookup grid ne30pg2_r05_IcoswISC30E3r5
kb lookup imoab_function iMOAB_RegisterApplication
kb lookup tool mbtempest
kb eval eval/e3sm_seed.yaml && kb eval eval/moab_seed.yaml
python -m pytest tests
```

`--db` and `--domain` are global options and go before the command:
`kb --db /path/to/kb.sqlite --domain config/domains/moab.yaml serve`.

## Code repositories: E3SM, CIME and MOAB

`kb repos sync` makes shallow (depth 1) checkouts under `data/repos/`:

| Source | Repository | Commit indexed |
| --- | --- | --- |
| `E3SM` | github.com/E3SM-Project/E3SM | tip of `ref` (master) |
| `CIME` | github.com/ESMCI/cime | exactly the commit E3SM pins for its `cime` submodule |

| `moab`, `tempestremap`, `mct` | Bitbucket / GitHub, under `data/sources/` | exactly `rev` in `config/domains/moab.yaml` |

The `moab` domain's `e3sm` source (the coupler drivers and the component files
that call iMOAB) uses the same `data/repos/E3SM` checkout as `E3SM`: sources that
name the same `local_path` share one checkout, synced once (`shared` in the
sync output), and a driver file indexed by both domains is one search result
because both chunks carry the same permalink. A pinned source may also set
`sparse: [dir, ...]` to check out only those directories. A full ingest removes
the chunks of sources no longer in a domain's YAML (`removed (no longer
configured)` in its report).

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
E3SM ~33k chunks and CIME ~1.8k, plus ~4.5k exact CIME facts. The MOAB domain is
measured below.

**Testing without a GPU first:** see [docs/TESTING.md](docs/TESTING.md) for the
ladder from a mock model and a laptop-sized Gemma (Ollama) or hosted Gemma, through
a CPU training smoke test, to a single GPU and then the cluster.

## Use it from Claude, Claude Code or an IDE (stdio)

```json
{
  "mcpServers": {
    "e3sm-moab-kb": {
      "command": "kb",
      "args": ["--db", "/path/to/data/kb.sqlite", "serve"],
      "cwd": "/path/to/rag-experiment"
    }
  }
}
```

For a shared server: `kb serve --transport streamable-http --host 0.0.0.0 --port 8765`.
It has no authentication of its own; put it behind SSO or an SSH tunnel.

### Tools

| Tool | What it does |
| --- | --- |
| `search(query, k, source, kind, domain, rerank)` | Hybrid search: exact-identifier facts, BM25 over prose, BM25 over everything, a code lane for "which function ..." questions, a component lane when the question names one (EAM, ELM, MPAS-Ocean ...), and dense vectors if configured; fused by reciprocal rank, optionally reranked |
| `lookup_compset(name)` | E3SM: alias or long name -> long name, file and line |
| `lookup_grid(alias)` | E3SM: grid alias -> component grids and mask |
| `lookup_machine(name)` | E3SM: `config_machines.xml` entry: compilers, MPI libs, tasks per node, inputdata/scratch roots, batch system |
| `lookup_namelist_variable(name, component)` | E3SM: type, group, valid values, description |
| `lookup_imoab_function(name)` | MOAB: signature, parameters and description from `iMOAB.h`, with `url` (source) and `doc_url` (published docs) |
| `find_imoab_calls(function, source, limit)` | MOAB: call sites of an iMOAB function with file, line, enclosing routine and permalink |
| `lookup_tool(name)` | MOAB: a MOAB or TempestRemap executable: sources, build condition, parsed options |
| `list_tools(source)` | MOAB: all known executables |
| `compare_drivers(name)` | MOAB: a `driver-moab` file next to its `driver-mct` counterpart: routines in common and on one side only. When a stem names several files, the one present in both drivers is returned and `other_matches` lists the rest; a path selects a specific file |
| `lookup_api_doc(symbol)` | MOAB: published documentation pages for a class, function, file or page |
| `read_file(path, start_line, end_line, source)` | Read more of an indexed file (max 400 lines; confined to the source checkout); returns a permalink |
| `list_sources()` | What is indexed, per domain, at which commit, and the docs version |

The E3SM lookups are offered when a loaded domain parses CIME XML (`structured:`
as a mapping), the MOAB tools when one runs the fact extractors (`structured:` as
a list of `{extractor, ...}` entries).

### Documentation links

`doc_url` values come only from the Doxygen search index published at
<https://web.cels.anl.gov/projects/sigma/docs/moab/>; none are constructed from
names. A symbol missing from that index has `doc_url: null` with the reason
`not in published docs <version>`. The published docs describe a release
(5.6.0 when this was written) while the indexed source is a later commit, so
newer symbols have a source `url` but no `doc_url`.

## What a full ingest produced

Measured on 2026-11-12 at the pinned revisions, without embeddings:

| | |
| --- | --- |
| Chunks | 10274 (moab 6183 + 91 fact, tempestremap 814 + 27, mct 906, e3sm 2196 + 57) |
| iMOAB functions | 63 (49 with a `doc_url`) |
| iMOAB call sites | 1622 (e3sm 636, moab 986) |
| Tools | 28 MOAB (15 with parsed options), 27 TempestRemap |
| Driver file pairs | 57 (45 in both drivers, 8 MCT only, 4 MOAB only) |
| Published doc entries | 8157 (87 index files, none missing) |
| Seed eval (`eval/moab_seed.yaml`, k=8) | recall 20/25 = 0.80, MRR 0.48 |

Known limits:

* Thirteen MOAB tools do not use `ProgOptions`; they are recorded with their
  sources and documentation but `options_parsed` is false.
* Fourteen iMOAB functions (the coverage, intersection, projection-weight and
  map-file calls) are not in the published 5.6.0 index and have no C `doc_url`;
  where the Fortran interface page exists it is returned as `fortran_doc_url`.
* Section anchors on guide pages (`page.html#section`) are taken from the
  `\section` ids in the indexed checkout; the page itself comes from the
  published index. If a section was renamed since 5.6.0 the link opens the
  page at its top.
* The five seed-eval misses are questions about the E3SM driver, TempestRemap
  overlap generation and a beginner example, where lexical ranking prefers MOAB
  documentation pages. Checked for two of them: `search` with `source="e3sm"`
  returns the expected prep modules for the intersection question, and
  `find_imoab_calls("iMOAB_ComputeCommGraph")` returns the driver call sites.

## Ask questions (agents)

`kb ask` answers a question from the index. A planner splits it into at most
three research tasks, one researcher per task calls the tools listed above
(in-process, the same functions the MCP server exposes), and a writer composes
the answer. Every link in the answer is then checked in code against the links
the tools returned in that run.

```bash
pip install -e '.[anthropic]'     # or '.[openai]'
export ANTHROPIC_API_KEY=...      # or OPENAI_API_KEY; keys are read by the SDKs from the environment
kb ask "How does the MOAB driver apply projection weights, and what is the MCT equivalent?"
kb ask "What does mbsize report?" --mode single --trace run.jsonl
kb eval-answers eval/moab_seed.yaml --limit 5 --out answers.jsonl
```

`kb ask --mode rag` skips the agents: it retrieves passages once and asks the
model to answer from them; `kb eval --answers FILE` scores such answers. The
agents, the RAG path and `build_paper_corpus.py --qa` all use the model the
settings below select, so one configuration covers every command.

`kb chat` holds a conversation the same way. Each message retrieves fresh
passages and is answered from them with citations. The last few turns go into
the prompt as background, and the model first rewrites a follow-up ("and in
parallel?") into a standalone search query. `/sources` shows what was retrieved,
`/reset` forgets the conversation, `/quit` or Ctrl-D leaves. `--history N` sets
the turns kept (default 4). `--no-rewrite` searches the previous question with
the new message instead, which saves one model call per message.

```bash
KB_LLM_URL=http://localhost:11434/v1 KB_LLM_MODEL=gemma4-moab kb chat   # e.g. the Sophia fine-tune in Ollama
```

On ALCF machines the simplest choice is the ALCF inference service; see
[Using the ALCF inference service](#using-the-alcf-inference-service) below.

| Setting | Meaning |
| --- | --- |
| `KB_LLM_PROVIDER` / `--provider` | `anthropic`, `openai` (Responses API), `chat` (any OpenAI-compatible Chat Completions server: vLLM, Ollama, ...) or `alcf` (ALCF inference service, token from `ALCF_AI_TOKEN`). Default: `chat` when `KB_LLM_BASE_URL`/`KB_LLM_URL` is set, else `anthropic` |
| `KB_LLM_MODEL` / `--model` | default `claude-opus-5-5` (anthropic), `gpt-5.3-codex` (openai), `google/gemma-4-31B-it` (alcf) |
| `KB_LLM_EFFORT` | reasoning effort; default `high` for anthropic, the provider default otherwise |
| `KB_LLM_BASE_URL` (or `KB_LLM_URL`) | server URL for `chat` (e.g. `http://localhost:8000/v1`), another ALCF cluster for `alcf`, or a Responses API server for `openai`. `KB_LLM_URL=mock` answers RAG questions without a model |
| `KB_LLM_API_KEY` | bearer token for `chat` servers that need one (`alcf` reads `ALCF_AI_TOKEN`) |
| `KB_JUDGE_PROVIDER`, `KB_JUDGE_MODEL` | judge model for `eval-answers`; when neither is set the answering model judges. `KB_JUDGE_EFFORT`, `KB_JUDGE_BASE_URL` and `KB_JUDGE_API_KEY` apply only when one of them is set |
| `KB_ACL_GROUPS` | groups whose passages may be retrieved and sent to the model (default `public`) |

`kb ask` exit codes: 0 when the answer cites at least one link and all cited
links were retrieved; 2 when a cited link was not returned by any tool or the
answer cites nothing (the links are listed on stderr); 1 on a model or setup
error. `--json` prints the answer with its citations, unverified links and the
evidence list. `--trace FILE` writes every prompt, model turn and tool call as
JSON lines, also when the run fails.

`kb eval-answers` records per question whether the answer is cited, whether
all citations were retrieved, whether an `expect_paths` entry appears in a
cited link, and a judge verdict (`correct`, `partial`, `incorrect`) against
`reference_answer`. A question the model fails on is recorded as `error` and
the run continues; the exit code is then 1.

Limits:

* The citation check proves a link was retrieved in the run, not that it
  supports the sentence it is attached to.
* A judge on the same model as the answerer is biased; set `KB_JUDGE_*`.
* With the Anthropic backend, server-side refusal fallbacks are on, so a turn
  can be served by a substitute model; the trace records the model of each turn.
* The agents only read the index. They do not write, build or run code.
* Live runs: on 2026-12-02 `kb ask` (single and multi-agent), `kb ask --mode rag`
  and `kb eval-answers` with a judge completed against the ALCF service
  (`google/gemma-4-31B-it`, judge `meta-llama/Llama-3.3-70B-Instruct`) on a test
  index. The Anthropic and OpenAI backends have not had a live run (no key or
  credits as of 2026-11-12); they are tested against fake SDK clients only.

## Using the ALCF inference service

ALCF hosts open-weight models (Gemma 4, gpt-oss, Llama 3.3, Mistral, ...)
behind an OpenAI-compatible API. On Sophia or Polaris every command here that
calls a model can use it, with no GPU job and no model download: the agents
(`kb ask`, `kb eval-answers`), the retrieve-then-answer path (`kb ask --mode
rag`, `kb eval --answers`), the judge, embeddings, and paper Q&A generation.
Details (models, other clusters, fine-tuning workflow): [docs/ALCF_INFERENCE.md](docs/ALCF_INFERENCE.md).

**1. Get a token (yours; never commit it).** It is personal and expires after
about 48 hours:

```bash
wget https://raw.githubusercontent.com/argonne-lcf/inference-endpoints/refs/heads/main/inference_auth_token.py
python inference_auth_token.py authenticate                  # once; Globus login
export ALCF_AI_TOKEN=$(python inference_auth_token.py get_access_token)
```

Keep `inference_auth_token.py` in your home directory (or point `ALCF_AUTH_SCRIPT`
at it) and install `globus-sdk` in the environment (`pip install globus-sdk`):
then `scripts/alcf_env.sh` fetches a fresh token by itself whenever
`ALCF_AI_TOKEN` is unset, also inside batch jobs, from the Globus login saved by
`authenticate` (it lasts about six months of use).

**2. Select the service** in the shell (login node or inside a job):

```bash
source scripts/alcf_env.sh                         # google/gemma-4-31B-it, judge Llama-3.3-70B
source scripts/alcf_env.sh openai/gpt-oss-120b     # any model the service lists
```

It sets `KB_LLM_PROVIDER=alcf`, the Sophia endpoint and model, the judge
(`KB_JUDGE_*`, and `JUDGE_*` for the fine-tuning bundle), `KB_ACL_GROUPS=public`,
and inside a PBS job the proxy that compute nodes need
(`https_proxy=http://proxy.alcf.anl.gov:3128`; without it requests time out).
It stops with a message when `ALCF_AI_TOKEN` is not set.

**3. Run anything:**

```bash
kb ask "How does the MOAB driver apply projection weights?"         # agents with tools
kb ask "What does mbsize report?" --mode rag                        # retrieve, then answer
kb ask "What does mbsize report?" --provider alcf --model openai/gpt-oss-120b   # without the script
kb eval --answers eval/e3sm_seed.yaml --out answers.jsonl           # RAG answer eval
kb eval-answers eval/moab_seed.yaml --mode single --limit 5         # agents + judge
KB_EMBED_URL=alcf KB_EMBED_MODEL=google/embeddinggemma-300m kb ingest --embed
```

**4. In a batch job** pass the token from your shell; `-v NAME` without a value
copies the variable, so the token never appears on a command line or in a file:

```bash
qsub -v ALCF_AI_TOKEN scripts/eval_alcf.pbs                              # default model
qsub -v ALCF_AI_TOKEN,MODEL=google/gemma-4-E4B-it scripts/eval_alcf.pbs  # small-Gemma baseline
```

A missing or expired token makes every call fail with a message naming
`ALCF_AI_TOKEN`. Only `public` passages are sent unless you widen
`KB_ACL_GROUPS`. The service answers questions; it does not provide model
weights, so training a LoRA (`finetune/`) still needs the base model on disk.

## Fine-tuning data

`kb sft-data` writes training examples for a model that should use the tools
above the way the agents do: one JSON object per line with `messages` (system,
user, assistant with `tool_calls`, tool, final assistant answer) and the
`tools` schemas the MCP server exposes.

```bash
kb sft-data --out data/sft/moab_train.jsonl --val-out data/sft/moab_val.jsonl
kb sft-data --out all.jsonl --traces traces/ --arguments object
```

Two sources of examples:

* **Templates (no model needed).** One question per indexed fact: every iMOAB
  function (signature and arguments), its E3SM call sites, every tool, every
  coupler driver pair, the tool list of a source, and a few names that are not
  in the index, answered by saying so. The tool result in each example is the
  byte-for-byte output of the tool, and the answer is composed from it.
* **Traces (`--traces PATH ...`).** `kb ask --trace FILE` runs, or a directory
  of them from `kb eval-answers QUESTIONS --trace-dir DIR`. A trace becomes an
  example only when its answer cites at least one link, has no unverified
  link, and no agent ran out of its tool budget. Multi-agent runs are written
  as one agent: the researchers' tool calls in order, then the final answer.

Rules applied to both: every link in the final answer must occur in a tool
result of the same example, or the example is dropped. This check is stricter
than the one `kb ask` runs: an answer is also dropped when it holds a link the
check cannot read (no `http://` or `https://` in lower case, a bare host name,
a Markdown link to a relative path). A trace in which any tool call failed is
dropped too. Questions in the hold-out files (`--holdout FILE ...`, default
`eval/moab_seed.yaml`; `--no-holdout` disables it) are dropped, compared
ignoring case, punctuation and spacing. A template example about a function,
tool or driver module that the hold-out file's questions, `expect_text` or
reference answers name (`held_out_entity`) is dropped as well. A question that occurs more than once
(the same question in two trace files) is kept once.
About one example in ten is marked `"split": "val"`, decided by a hash of its
id, except that a category with several examples and none in that tenth gets
the one with the lowest hash; `--val-out` writes those to a second file. `--arguments object` writes
tool-call arguments as objects instead of JSON strings. The same index and
inputs give byte-identical files. The command prints what it kept per
category and what it dropped and why. It exits 1 when no example was kept, when
the index, a hold-out file or a `--traces` path is missing or unreadable, or
when `--out` and `--val-out` are the same file. A trace file that exists but
cannot be parsed is only counted as dropped.

Run on the index above (2026-11-12, templates only): 218 examples, 193 train
and 25 validation.

| Category | Examples |
| --- | --- |
| `imoab_function` | 63 |
| `tool` | 55 |
| `driver_pair` | 56 |
| `imoab_calls` | 34 |
| `abstain` | 8 |
| `tool_list` | 2 |

Nothing was dropped. The 57 driver files give 56 examples because the stem
`seq_timemgr_mod` names two files (the real pair and a unit-test stub in
driver-mct), which is one question. By chance of the hash, the validation
file has no `abstain` or `tool_list` example.

Limits:

* Template answers are formulaic. They teach which tool to call, with what
  arguments, and to answer with the returned links; they do not teach prose.
* Template questions about entities that also appear in eval questions are
  kept; only the eval questions themselves are held out.
* Traces made from the eval file are dropped by the hold-out. Use a separate
  questions file to produce training traces.
* The trace path is tested with scripted model replies only; no live trace
  has been converted yet.

## Optional: dense embeddings

```bash
pip install -e '.[embed]'
export KB_EMBED_MODEL=BAAI/bge-m3            # local sentence-transformers
# or: export KB_EMBED_URL=http://gpu-node:8001/v1
kb ingest --embed
```

## Result diversity and prose chunking

* `KB_MAX_PER_DOC` (default 2): at most this many chunks of one file (PDF pages and facts excepted) lead a result list; the
  others move behind the rest instead of being dropped, so one long page cannot fill the top
  k. `0` turns the cap off (`Store.search(max_per_doc=...)` in code).
* `KB_PROSE_CHUNKING=semantic` (opt-in; default `lines`): prose sections longer than one chunk
  (2,400 characters) are split into whole sentences and blocks (code fences, tables, list
  items) and cut where the topic shifts most, instead of every 120 lines. Re-ingesting a source
  with it re-chunks only its long sections; run `kb embed` afterwards. It stays opt-in until it
  is measured on the whole prose corpus (Confluence and the crawled sites).

## Knowledge bases

`knowledge/<topic>/` holds Markdown pages written from the pinned sources with the
`knowledge-base-builder` skill (`.claude/skills/`); start at its `INDEX.md`. The `moab` domain
indexes them as the `knowledge` source, with each page's tags and summary in the chunk
metadata. Retrieval eval counts a page as a hit when its `sources` name the expected file.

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
`kb sft-data` (see "Fine-tuning data" above) writes tool-calling examples for the
MOAB agent.

**On Sophia:** [docs/FINETUNE_SOPHIA.md](docs/FINETUNE_SOPHIA.md) covers the whole run:
Gemma 4 E4B LoRA training with the fine-tuning bundle (`scripts/sophia_ft/`),
scoring the fine-tune against its base with a local server
(`finetune/serve_hf.py`, no vLLM needed), hosted baselines and the judge on the
ALCF inference service, data handling, and the status of the first run.
It also covers chatting with the fine-tune: `scripts/sophia_ft/vllm_server.sh`
serves it with vLLM on a GPU node, and `scripts/sophia_ft/kb_chat.sh` runs
`kb chat` against that server from any login or compute node. The results and the
lessons are written up as a manuscript in `paper/`.

`KB_ACL_GROUPS` (default `public`) lists the ACL groups the server, `kb ask` (all modes), `kb chat` and `kb eval --answers` may return.

## Layout

```
config/domains/e3sm.yaml     E3SM and CIME repos, CIME facts, Confluence, e3sm-papers, manuscripts
config/domains/moab.yaml     pinned MOAB/TempestRemap/MCT/E3SM-driver sources, extractors, published docs, papers, wiki
config/references/           curated open-access reference lists (DOI, license, PDF links)
src/kb_assistant/
  apidocs.py                 published Doxygen search index -> doc_url lookup
  facts.py, extract/         iMOAB API and call sites, tools, driver pairs -> exact facts
  ingest/git_repo.py         docs, configs, code -> chunks with GitHub/Bitbucket permalinks
  ingest/repos.py            kb repos sync / kb fetch: shallow clones, pinned revs, sparse, submodule pins
  ingest/cime_xml.py         compsets, grids, machines, namelists -> exact facts
  ingest/publications.py     reference lists / OpenAlex / BibTeX -> citable catalog -> chunks
  ingest/oa.py               licenses + tiers, Crossref / Unpaywall lookups, PDF link fallbacks
  ingest/local_docs.py       manuscripts (PDF per page, Markdown by section)
  ingest/confluence.py       Confluence REST -> Markdown snapshot -> chunks citing page URL/version
  ingest/wordpress.py        WordPress export -> Markdown snapshot -> chunks
  ingest/docs_site.py        crawled documentation sites
  chunking.py                heading-aware Markdown, Fortran/C++/Python unit splitting
  store.py                   SQLite FTS5 (BM25) + vectors + facts; hybrid search
  server.py                  MCP server
  evaluate.py                retrieval recall@k / MRR
  agent/                     model backends (Anthropic, OpenAI, Chat Completions, ALCF), tool loop, planner/researcher/writer, answer eval
  sft.py                     tool-calling fine-tuning examples from the index and agent traces
  llm.py                     retrieve-then-answer prompt (kb ask --mode rag, kb eval --answers)
  chat.py                    kb chat: conversation with per-turn retrieval and follow-up rewriting
eval/*_seed.yaml             seed questions per domain (replace with real Slack/GitHub ones)
finetune/                    RAFT dataset builders, LoRA training, notes
scripts/                     Sophia PBS jobs; alcf_env.sh selects the ALCF inference service
docs/                        TESTING.md (laptop to cluster), ALCF_INFERENCE.md, FINETUNE_SOPHIA.md, GPU_ACCESS.md
tests/                       python -m unittest discover tests
```
