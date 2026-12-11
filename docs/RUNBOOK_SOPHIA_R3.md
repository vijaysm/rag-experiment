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

## 5. Still to build before training round 3

* **Contexts from the serving retriever** (plan item 2). `assemble` still samples 3 random
  distractors from the same passage file; the pilot shows them to be unrelated (an archive
  volume table next to an mbtempest question), so the model learns little about choosing
  among close passages. Build the context from `kb search` over the round 2 index (public
  passages only) with the gold inserted, in the serving prompt format.
* **A held-out Confluence set** from the eval-split pages, judged like `teacher_heldout`.
* **Merge with retrieval changes** on `kb-notes-pilot` (2 chunks per file cap, which moved
  hybrid held-out recall 39 to 42 of 43; the api_doc facts fix for partial ingests) before any
  round 3 index work.
