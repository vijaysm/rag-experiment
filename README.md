# MOAB knowledge assistant (MCP server + retrieval)

An MCP server that answers questions about MOAB, the iMOAB coupling interface, the
MOAB and TempestRemap command line tools, the MCT coupling toolkit, and the E3SM
MOAB and MCT coupler drivers. Every result carries a permalink at the indexed
commit, and API results carry a link to the published MOAB documentation when the
symbol is documented there.

## Scope

General E3SM knowledge (compsets, grids, machines, namelists, component docs,
case workflows) is covered by
[e3sm-ai-platform](https://github.com/E3SM-Project/e3sm-ai-platform) and is not
indexed here. This repository complements it with a small corpus:

| Source | What is indexed |
| --- | --- |
| `moab` | library source, `tools/`, `examples/`, `doc/`, tests |
| `tempestremap` | source and README |
| `mct` | the MCT library, for comparing algorithms with MOAB internals |
| `e3sm` | sparse checkout: `driver-moab`, `driver-mct`, and component files that mention iMOAB |
| `manuscripts` | optional local PDFs / Markdown under `data/manuscripts/` |

Revisions are pinned in `config/domains/moab.yaml`.

## Quick start

```bash
pip install -e .          # Python >= 3.10
kb fetch                  # clone the sources at their pinned revisions into data/sources/
kb fetch-apidocs          # cache the published Doxygen search index into data/apidocs/
kb -v ingest              # writes data/moab.db
kb search "how are projection weights applied in the MOAB driver"
kb lookup imoab_function iMOAB_RegisterApplication
kb lookup tool mbtempest
kb eval eval/moab_seed.yaml -k 8
python -m unittest discover tests
```

`--db` and `--domain` are global options and go before the command:
`kb --db /path/to/moab.db serve`.

## Use it from an MCP client (stdio)

```json
{
  "mcpServers": {
    "moab-kb": {
      "command": "kb",
      "args": ["--db", "/path/to/data/moab.db", "serve"],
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
| `search(query, k, source)` | Hybrid search: exact-identifier facts, BM25, and dense vectors if configured; fused by reciprocal rank |
| `lookup_imoab_function(name)` | Signature, parameters and description from `iMOAB.h`, with `url` (source) and `doc_url` (published docs) |
| `find_imoab_calls(function, source, limit)` | Call sites of an iMOAB function with file, line, enclosing routine and permalink |
| `lookup_tool(name)` | A MOAB or TempestRemap executable: sources, build condition, parsed options |
| `list_tools(source)` | All known executables |
| `compare_drivers(name)` | A `driver-moab` file next to its `driver-mct` counterpart: routines in common and on one side only. When a stem names several files, the one present in both drivers is returned and `other_matches` lists the rest; a path selects a specific file |
| `lookup_api_doc(symbol)` | Published documentation pages for a class, function, file or page |
| `read_file(path, start_line, end_line, source)` | Read more of an indexed file (max 400 lines; confined to the source checkout) |
| `list_sources()` | What is indexed and at which commit, and the docs version |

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

| Setting | Meaning |
| --- | --- |
| `KB_LLM_PROVIDER` / `--provider` | `anthropic` (default) or `openai` |
| `KB_LLM_MODEL` / `--model` | default `claude-opus-5-5` (anthropic), `gpt-5.3-codex` (openai) |
| `KB_LLM_EFFORT` | reasoning effort; default `high` for anthropic, the provider default for openai |
| `KB_LLM_BASE_URL` | openai only: another server that implements the Responses API (`OPENAI_API_KEY` must still be set, to any value the server accepts) |
| `KB_JUDGE_PROVIDER`, `KB_JUDGE_MODEL` | judge model for `eval-answers`; when neither is set the answering model judges. `KB_JUDGE_EFFORT` and `KB_JUDGE_BASE_URL` apply only when one of them is set |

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
* As of 2026-11-12 neither backend has completed a live run: no Anthropic key
  was available, and the OpenAI account had no credits (the request reached
  the API and `kb ask` reported the 429 and exited 1). The request and
  response handling is tested against fake SDK clients only.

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
  has been converted yet (see the note on live runs above).

## Optional: dense embeddings

```bash
pip install -e '.[embed]'
export KB_EMBED_MODEL=BAAI/bge-m3            # local sentence-transformers
# or: export KB_EMBED_URL=http://gpu-node:8001/v1
kb ingest --embed
```

`KB_ACL_GROUPS` (default `public`) lists the ACL groups the server and `kb ask` may return.

## Layout

```
config/domains/moab.yaml     sources, pinned revisions, extractors, published docs
src/kb_assistant/
  fetch.py                   clone sources at pinned revisions
  apidocs.py                 published Doxygen search index -> doc_url lookup
  ingest/                    git checkouts and local documents -> chunks with permalinks
  extract/                   iMOAB API and call sites, tools, driver pairs -> exact facts
  chunking.py                heading-aware Markdown, Fortran/C++/Python unit splitting
  store.py                   SQLite FTS5 (BM25) + vectors + facts; hybrid search
  server.py                  MCP server
  evaluate.py                retrieval recall@k / MRR
  agent/                     model backends, tool loop, planner/researcher/writer, answer eval
  sft.py                     fine-tuning examples from the index and from agent traces
eval/moab_seed.yaml          seed questions
tests/                       python -m unittest discover tests
```
