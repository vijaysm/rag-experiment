# Runbook: round 3 on Sophia (Confluence teacher data, serving-retriever contexts)

Round 2 (`RUNBOOK_SOPHIA_R2.md`) showed the index, not the fine-tune, improved answers: with
the round 2 index the base model gave 26 correct / 3 wrong on the 43 held-out paper questions,
the round 2 fine-tune 18 / 8. Round 3 changes the training data, not the trainer.

```bash
P=/lus/grand/projects/MOAB_App/vijaysm
KB_REPO=$P/E3SM-RAG-integrate
R2=$P/E3SM-RAG-r2          # round 2 index (kb-r2.sqlite, with bge-m3 vectors) and model
R3=$P/E3SM-RAG-r3          # round 3 outputs
PY=$P/E3SM-RAG/conda-e3sm-rag/bin/python
```

## 1. Which Confluence pages may be trained on (decided 2026-12-11)

Only spaces anonymous visitors can read. Tested without credentials on 2026-12-11
(`curl https://e3sm.atlassian.net/wiki/rest/api/space/<KEY>`):

| Space | Content | Anonymous | Training |
| --- | --- | --- | --- |
| DOC | E3SM Documentation | 200 | yes |
| ET | E3SM Tutorials | 200 | yes |
| ED | E3SM Documentation - Internal | 404 | no, retrieval only |
| IPD | Infrastructure, Performance, and Data (coupler, MOAB driver) | 404 | no, retrieval only |
| EIDMG | E3SM Infrastructure Group | 404 | no, retrieval only |

The coupler and MOAB-driver pages in IPD therefore stay out of training; the code-derived
knowledge pages (branch `kb-notes-pilot`, `knowledge/moab-online-remap/`) cover that ground
from E3SM and MOAB source instead. Confluence content never goes to ALCF models unless it is
from DOC or ET.

## 2. Fetch the public pages (login node, ~10 min)

Fetching without credentials makes "public" a property of the fetch: a members-only page
cannot be returned.

```bash
cd $KB_REPO
env -u CONFLUENCE_EMAIL -u CONFLUENCE_API_TOKEN -u CONFLUENCE_PAT PYTHONPATH=src $PY -c "
from pathlib import Path
from kb_assistant.config import SourceConfig
from kb_assistant.ingest.confluence import fetch_confluence
print(fetch_confluence(SourceConfig(name='e3sm-confluence-public', type='confluence',
    local_path=Path('$R3/confluence-public'), url='https://e3sm.atlassian.net/wiki',
    options={'spaces': ['DOC', 'ET']})))"
```

2026-12-11: 795 pages (DOC 772, ET 23). Fresher than the index snapshot: e.g. "Offline
remapping workflow with mbtempest" is v53 (2021) in the index but was rewritten for MOAB 5.7.0
on 2026-12-07.

## 3. Passages with topic tags

```bash
$PY finetune/confluence_passages.py --pages $R3/confluence-public \
    --out $R3/sft/confluence_passages.json --manifest data/teacher/confluence_manifest.jsonl
```

Pages are cut at headings into pieces of at most 2,400 characters (`C<page id>-<n>`), split
85/15 into train and eval by page (stable hash of the page id), and tagged from a fixed
vocabulary (`TAGS` in the script: remapping, moab, coupler, grids, running, testing, output,
unified-env, process, model-version). Planning pages, agendas, drafts and package lists are
skipped by title. 2026-12-11: 2,587 passages from 759 pages (2,142 train, 445 eval).

The manifest (tracked) records ids, citations, tags and text hashes; `--from-manifest`
rebuilds exactly these passages from a later fetch and stops if a page was edited since.

## 4. Teacher items (Claude reads the passages and writes Q&A)

Files: `data/teacher/confluence/out_*.jsonl`, one line per item, same format as round 1:

```json
{"id": "C932380820-3", "question": "...", "answer": "...", "evidence": "<verbatim from the passage>"}
```

Rules the teacher follows (they address round 2's failure, short answers that drop facts):

* the question stands alone (no "this page", "the table above");
* the answer keeps every number, option name, path, version and command exactly as in the
  source, and is complete rather than short;
* the evidence is a verbatim substring of the passage (machine-checked by `validate`);
* 1 to 3 items per passage, skipping passages with nothing durable (logs, tables of sizes).

Pilot, 2026-12-11 (all on train-split pages, 81 items, 81 kept):

| Page | Items |
| --- | --- |
| Offline remapping workflow with mbtempest (932380820) | 46 |
| Installing MOAB for E3SM (4019814452) | 20 |
| Mapping file algorithms and naming convention (1217757434) | 15 |

```bash
$PY finetune/build_teacher_set.py assemble --passages $R3/sft/confluence_passages.json \
    --items 'data/teacher/confluence/out_*.jsonl' --out $R3/sft/confluence_raft.jsonl \
    --eval-out $R3/sft/confluence_heldout.yaml
```

Next pages by relevance (score from tags; train split unless marked): Regridding E3SM Data
with ncremap (63 passages), Assess Regridding Weights with NCO's Map-checker, Recommended
Mapping Procedures for E3SM Atmosphere Grids, Why and how to migrate to updated atm grids and
mapfiles, Mapping issues for high-res meshes, E3SM v1.0 coupled resolutions and mapping files,
E3SM Time Integration, Flux Calculation and Field Transfer, the GLC/OCN coupling design
documents; held-out pages include Generate, Regrid, and Split Climatologies with ncclimo,
Ice Sheet Coupling, Map file analysis, How to Create a New PE Layout. 249 pages carry a
remapping, moab or coupler tag.

## 5. Contexts from the serving retriever (`finetune/retriever_raft.py`)

Rounds 1 and 2 trained on a prompt that serving never produces: a short system prompt, bare
`[n] text` blocks, and the gold among 3 random distractors (BM25 neighbours for facts). At
serving time the model gets `SYSTEM_PROMPT` with the domain descriptions and the top 8 hybrid
hits as `[n] title | citation` blocks. `llm.render_messages` now builds that prompt for both
`generate` and the training builder, and `retriever_raft.py` re-renders every existing RAFT
example through it:

* retrieve with the question exactly as `kb eval --answers` does (`Store.search`, k=8,
  `KB_ACL_GROUPS=public`, the embedder from `KB_EMBED_MODEL`, all domains);
* locate the gold by its evidence (the teacher's verbatim quote; for facts, the longest
  backticked value in the answer), whitespace-insensitively. Retrieved: it keeps its rank.
  Not retrieved: the index chunk holding it replaces hit 8 at a random rank ("inserted"), or
  the old gold text does when no public chunk holds it ("synthetic");
* the answer cites the first passage holding the evidence; 10% of examples drop every such
  passage and answer "The provided context does not contain this information.";
* held-out sources never appear: `--exclude-heldout` takes eval YAMLs (their expect_paths)
  and passages JSONs (their eval-split pages, `DOC/<id>.md`);
* choices are seeded per example, so the output does not depend on `--workers`.

The index is the round 2 index plus the public Confluence pages as their own source
(`e3sm-confluence-public`, acl `public`, `data/confluence-public/e3sm` linked to
`$R3/confluence-public`), so Confluence questions can retrieve their own pages:

```bash
cp $R2/kb-r2.sqlite $R3/kb-r3.sqlite
mkdir -p data/confluence-public && ln -sfn $R3/confluence-public data/confluence-public/e3sm
$KB --db $R3/kb-r3.sqlite --domain config/domains/e3sm.yaml ingest --only e3sm-confluence-public   # 7,694 chunks, 14 s
qsub -v KB_DB=$R3/kb-r3.sqlite -o $R3/logs/embed-r3.log scripts/sophia_ft/embed_index.pbs        # vectors for the new chunks
```

Build on a node-local copy of the index (Lustre makes each SQLite query about 1.5x slower):

```bash
L=/tmp/$USER-r3; mkdir -p $L; cp $R3/kb-r3.sqlite $L/
HF_HOME=$P/E3SM-RAG/data/hf_cache KB_EMBED_MODEL=BAAI/bge-m3 HF_HUB_OFFLINE=1 PYTHONPATH=src \
    $PY finetune/retriever_raft.py --db $L/kb-r3.sqlite \
    --examples $R2/sft/facts.jsonl $R2/sft/teacher_raft.jsonl $R3/sft/confluence_raft_pilot.jsonl \
    --exclude-heldout eval/teacher_heldout.yaml $R3/sft/confluence_passages.json \
    --out $R3/sft/retriever_raft.jsonl --workers 8
```

Results, `$R3/sft/retriever_raft.jsonl` (hybrid, as served: 15.7 min, 12 workers x 8 threads
on a login node; the BM25-only run in brackets, 13.5 min, 8 workers):

| | examples | gold retrieved | inserted | synthetic | no gold |
|---|---|---|---|---|---|
| facts | 4,376 | 3,924 (3,839) | 30 (115) | 0 | 422 |
| teacher, papers | 198 | 97 (84) | 21 (34) | 63 (63) | 17 |
| teacher, sigma (MOAB) | 212 | 151 (150) | 29 (29) | 1 (2) | 31 |
| teacher, Confluence pilot | 66 | 47 (52) | 13 (8) | 0 | 6 |
| all | 4,852 | 4,219 (4,125) | 93 (186) | 64 (65) | 476 |

Gold rank when retrieved: 1 in 3,716 (3,103), 2 in 336 (681), 3 to 8 in 167 (341). So the
model mostly learns to cite the top passage among 7 close neighbours; the inserted and
no-gold examples teach it to look past rank 1. Prompts: median 12,500 characters (about
3,100 tokens), p95 18,800, max 23,200. **Train with `MAX_LENGTH=6144`** (`train_r2.pbs`
defaults to 4096, which would drop a large share; serving allows 32k).

Checked: no held-out paper path and no eval-split Confluence page appears in any context
(2,594 Confluence blocks: 2,475 from train pages, 119 from public pages the passage builder
skips by title). The Confluence pilot file gave 66 examples; 15 were skipped (its own "not in
context" variants, replaced by fresh ones, and answers without a trailing citation).

Not carried over: the 509 old "not in context" fact examples (replaced by the fresh no-gold
variants), and 216 facts (162 `machine`, 52 `tool`, 2 `grid`) whose answers do not backtick
their value, so their gold cannot be located safely (a bare "128" is in every machine block).
Paper teacher items are often "synthetic" because their evidence crosses the index's page
chunks; the passage is then the teacher's text under a serving-style header.

A search fix came out of this: `search_facts` joined facts to chunks with a plan that scanned
every chunk per identifier, about 4 s of every `kb search` on the 94,000-chunk index. A
`CROSS JOIN` and a `(path, start_line)` index make it 0.02 s with the same results. Existing
indexes get the index on next open.

## 6. Still to build before training round 3

* **A held-out Confluence set** from the eval-split pages, judged like `teacher_heldout`.
* **Merge with retrieval changes** on `kb-notes-pilot` (2 chunks per file cap, which moved
  hybrid held-out recall 39 to 42 of 43; the api_doc facts fix for partial ingests). The cap
  changes what serving retrieves, so rebuild the training contexts after merging it.
* **Machine and tool facts** with unbackticked values (216): give them evidence (the fact
  chunk's id) in `build_sft_dataset.py` instead of guessing it from the answer.
