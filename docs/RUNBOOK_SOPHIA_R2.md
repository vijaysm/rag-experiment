# Runbook: round 2 on Sophia (index, vectors, training data, fine-tune, eval, serving)

Everything here runs from the repository on branch `claude/phase0-foundation` (or `main`
once it is merged). Round 1 files in the bundle are not overwritten: round 2 lives in its
own folder and uses its own tags.

What this rebuilds: the retrieval index (git sources, docs, papers, wiki, extracted facts),
dense vectors, the RAFT training set, the LoRA fine-tune, its evaluation and judging, and
the vLLM, `kb chat` and MCP serving. What it does not build, because the code does not exist
yet: the knowledge graph, orchestrator budgets and durable research tasks (Phase 1 to 5 of the
platform plan), and items 1c, 2, 3, 4 and 6 of "Next round" in `FINETUNE_SOPHIA.md` (see the
end of this file).

## 0. Variables (every shell below)

```bash
P=/lus/grand/projects/MOAB_App/vijaysm
KB_REPO=$P/E3SM-RAG-integrate                       # the checkout the job scripts use
BUNDLE=$P/ft-bundle-2026-11-19/ft-bundle-2026-11-19   # round 1: training bundle and its index
R2=$P/E3SM-RAG-r2                                    # round 2 outputs
PY=$P/E3SM-RAG/conda-e3sm-rag/bin/python
export HF_HOME=$P/E3SM-RAG/data/hf_cache
source /soft/applications/conda/2026-06-08/mconda3/etc/profile.d/conda.sh
conda activate $P/E3SM-RAG/conda-e3sm-rag
# Use this checkout's code without reinstalling: the env's `kb` belongs to the E3SM-RAG checkout,
# and other jobs use it. (The job scripts do the same.)
export PYTHONPATH=$KB_REPO/src
kb() { python -m kb_assistant.cli "$@"; }
mkdir -p $R2/logs $R2/sft $R2/work $R2/baseline    # PBS writes -o logs there; the folder must exist
```

## 1. Checkout (login node)

```bash
cd $KB_REPO
git status                         # commit or stash local edits first
git fetch origin && git switch claude/phase0-foundation
python -m pytest -q                # expect all passed (about 25 s); a failed import means the env lacks a dependency
```

`claude/gemma-testing-ladder` is fully contained in `main`; do not build on it.

## 2. One-time downloads (login node; compute nodes have no internet)

```bash
$P/E3SM-RAG/conda-e3sm-rag/bin/hf download google/gemma-4-E4B-it   # already present from round 1
$P/E3SM-RAG/conda-e3sm-rag/bin/hf download BAAI/bge-m3             # embedder, about 2.3 GB
```

ALCF token for judging: as in `FINETUNE_SOPHIA.md` (`ALCF_AI_TOKEN`, or
`~/inference_auth_token.py`). Tokens last about 48 h.

## 3. MOAB pin (checked 2026-12-10)

MOAB moved to `github.com/sigma-toolkit/moab`; the move rewrote every SHA. The config pins
`007ad166` (PR #777, release v5.7.0, tree `2e03f3be`). It is **not** the twin of the earlier
Bitbucket pin `b43f3e3f` (PR #775, tree `c099762c`); that twin is `4fb79e73`, four merges
earlier. Round 1 indexed Bitbucket `master@8d93311`, so neither pin matches round 1 exactly;
round 2 keeps the release. To re-check after a re-fetch:

```bash
git -C $KB_REPO/data/sources/moab log -1 --format='%T %s' 007ad166   # tree 2e03f3be...
```

## 4. The round 2 index (login node)

Start from a copy of the round 1 index, which already holds the papers, the docs sites, the
WordPress pages and internal Confluence. Add what round 1 lacked.

```bash
cp $BUNDLE/work/kb-eval.sqlite $R2/kb-r2.sqlite && chmod 600 $R2/kb-r2.sqlite
cd $KB_REPO
kb fetch --only moab tempestremap mct e3sm           # all four: the MOAB extractors need every checkout
kb --domain config/domains/moab.yaml fetch-apidocs     # Doxygen search index (5.7.0): links facts to API docs
kb --db $R2/kb-r2.sqlite --domain config/domains/moab.yaml ingest --only moab tempestremap mct e3sm
kb --db $R2/kb-r2.sqlite --domain config/domains/moab.yaml prune   # removes round 1's "MOAB" source
kb --db $R2/kb-r2.sqlite stats | head -40             # mct and tempestremap must now have chunks
```

Round 1 indexed MOAB as source `MOAB` (Bitbucket, `master@8d93311`); the config now names it
`moab` (GitHub). A partial ingest does not prune, so without `kb prune` both stay: 8,729 old
chunks beside 9,429 new ones, every MOAB file twice. `ingest --only` now warns about such
sources. Done on 2026-12-10: 94,042 chunks after the prune, no Bitbucket URLs left; ingest
32 s, prune 3 s.

Notes:

* Opening an index with this code upgrades it in place to schema version 2. Older checkouts
  can still read it but cannot add chunks to it. That is why round 2 works on a copy.
* The `e3sm` source (driver-moab, driver-mct) follows E3SM `master`, not a pin. `kb stats`
  records the commit that was indexed.
* **Never run a plain `kb ingest` on a copied index.** A source whose folder is missing on this
  machine loses its chunks (internal Confluence, manuscripts), and crawled sources try to
  re-crawl. Measured on the test fixture: facts fell from 26 to 10 and chunks from 53 to 42.
  Use `--only` with sources whose checkouts are present, and `kb embed` for vectors.
* Rebuilding the index from nothing instead needs, beyond `kb fetch`: `kb fetch-apidocs`,
  `kb papers seed|fetch|enrich|pdfs` (OpenAlex, Unpaywall; internet), `kb confluence fetch`
  with `CONFLUENCE_EMAIL` and `CONFLUENCE_API_TOKEN` (internal pages, `e3sm-internal`), the
  SIGMA WordPress WXR export in `data/wordpress/sigma`, and your manuscripts in
  `data/manuscripts`. The result will differ from the round 1 index, so retrieval numbers stop
  being comparable. Prefer the copy.

## 5. Retrieval baseline, BM25 (login node, minutes)

```bash
cd $KB_REPO
scripts/retrieval_baseline.sh $BUNDLE/work/kb-eval.sqlite $R2/baseline/r1-bm25
scripts/retrieval_baseline.sh $R2/kb-r2.sqlite           $R2/baseline/r2-bm25
```

Each run works on a temporary copy, so the round 1 index is not upgraded. Per-category recall
for `moab_seed` is in `moab_seed.txt`; `tempestremap` and `mct_vs_moab` should move off 0.

## 6. Vectors (GPU job)

```bash
qsub -v KB_DB=$R2/kb-r2.sqlite $KB_REPO/scripts/sophia_ft/embed_index.pbs
# when done (log: $R2/logs/embed.log), on a login node:
KB_EMBED_MODEL=BAAI/bge-m3 HF_HUB_OFFLINE=1 \
  $KB_REPO/scripts/retrieval_baseline.sh $R2/kb-r2.sqlite $R2/baseline/r2-hybrid
```

Measured 2026-12-10: about 2,000 chunks a minute on one A100 (94,042 chunks in under an hour)
with texts cut at 512 model tokens. The first attempt managed 512 chunks in 20 minutes: the
old code loaded tiktoken per batch, and on a compute node each load waited for a download to
time out. The job resumes if resubmitted. The hybrid run tests item 1 of the round 2 plan: does dense retrieval bring
`driver-moab` Fortran into the top 8 for the coupler questions?

### Results (2026-12-10, k=8, recall@8)

| Set | r1 BM25 | r2 BM25 | r2 hybrid (bge-m3) |
| --- | --- | --- | --- |
| moab_seed (32) | 13 | 14 | **22** |
| teacher_heldout (43) | 38 | 38 | 39 |
| e3sm_seed (15) | 10 | 9 | 13 |
| confluence_seed (12) | 7 | 7 | 8 |
| papers_seed (13) | 12 | 12 | 12 |

moab_seed by category, r2 BM25 to r2 hybrid: coupler 0 to 2 of 5, MCT 1 to 3 of 4, TempestRemap
0 to 1 of 3, tools 6 to 8 of 8, iMOAB API 4 to 5 of 6, mbtempest 2 of 4 both. Ingesting MCT and
TempestRemap alone moved BM25 by one question; the dense lane is what reaches the new code.
Still short of the plan's 24 of 32. Remaining misses: three coupler questions, `mct-gsmap`,
`tr-overlap`, `tr-moab-online`, `ex-hello`, two mbtempest options, `imoab-comm-graph`.
Outputs: `$R2/baseline/{r1-bm25,r2-bm25,r2-hybrid}`.

## 7. Training data (login node)

```bash
cd $KB_REPO
# a. Fact RAFT (CIME and MOAB facts), BM25 hard negatives from public doc/config/code only
$PY finetune/build_sft_dataset.py --db $R2/kb-r2.sqlite --out $R2/sft/facts.jsonl --hard-negatives --seed 0
# b. Teacher RAFT from the tracked teacher items; held-out YAML written aside, never over the tracked one
$PY finetune/build_teacher_set.py export --db $R2/kb-r2.sqlite --manifest data/teacher/passages_manifest.jsonl \
    --out $R2/sft/passages.json
$PY finetune/build_teacher_set.py assemble --passages $R2/sft/passages.json \
    --items 'data/teacher/out*.jsonl' --out $R2/sft/teacher_raft.jsonl \
    --eval-out $R2/sft/teacher_heldout.yaml
diff $R2/sft/teacher_heldout.yaml eval/teacher_heldout.yaml && echo "same held-out set"
# c. Mix (train_lora.py shuffles with its seed)
cat $R2/sft/facts.jsonl $R2/sft/teacher_raft.jsonl > $R2/sft/train_mix.jsonl
wc -l $R2/sft/*.jsonl
```

`--manifest` rebuilds exactly the passages the teacher answered, finding each text in the
index by its `text_sha256`. Without it, `export` samples and numbers pages afresh: on the round 2
index that kept 243 of 500 items (257 `unknown_id`) and produced 0 held-out questions, because
the tracked items point at page pieces (`P0045-1`) that only the manifest records. With it
(2026-12-10): 357 passages, 500 items kept, 457 training examples byte-identical to round 1's
`teacher_raft.jsonl`, and the same 43 held-out questions.

Checks before training:

* `assemble` prints how many teacher items it kept and why it rejected the rest; round 1 had
  457 teacher examples. Items whose evidence is not verbatim in the regenerated passage are
  rejected, so a large drop means the paper chunks differ from round 1's.
* The `diff` must be empty: the 43 held-out questions stay the same, or the comparison with
  round 1 is lost.
* Round 1 had 4630 fact examples. A different count is expected if MOAB facts changed (GitHub
  URLs) or MCT and TempestRemap tools were added.
* Known risk, not new: the fact templates ask about iMOAB functions and MOAB tools, which
  `eval/moab_seed.yaml` also asks about, so moab_seed answer scores may be inflated for the
  fine-tune. The held-out paper questions are not affected.

Distractors are drawn only from public `doc`, `config` and `code` passages (fixed on this
branch; before, `--hard-negatives` could pick internal Confluence and paper text).

## 8. Train and merge (GPU job)

```bash
qsub -v DATA=$R2/sft/train_mix.jsonl,STAGES=pilot $KB_REPO/scripts/sophia_ft/train_r2.pbs   # ~10 min
qsub -v DATA=$R2/sft/train_mix.jsonl $KB_REPO/scripts/sophia_ft/train_r2.pbs                # train + merge
```

Defaults: Gemma 4 E4B, LoRA r=16, alpha 32, lr 2e-4, batch 1 x grad-accum 16, max 4096 tokens,
bf16, **1 epoch** (round 1's eval loss was lowest at epoch 0.99). From round 1's 12 s/step,
one epoch of about 5,000 examples is roughly 1 h plus evals (estimate). Outputs:
`$R2/work/lora`, `$R2/work/merged` (with the processor files vLLM needs), logs next to them.
This script calls `train_lora.py` and `merge_lora.py` directly. It has not run on Sophia yet;
run the pilot first.

## 9. Evaluate (GPU jobs) and judge (login node)

One model per job, so `MODELS` holds a single value:

```bash
E=$KB_REPO/scripts/sophia_ft/eval_ft.pbs
for q in $BUNDLE/repo/eval/teacher_heldout.yaml $KB_REPO/eval/moab_seed.yaml; do
  qsub -v KB_DB=$R2/kb-r2.sqlite,QUESTIONS=$q,MODELS=base-r2=google/gemma-4-E4B-it $E
  qsub -v KB_DB=$R2/kb-r2.sqlite,QUESTIONS=$q,MODELS=ft-r2=$R2/work/merged $E
done
# after all four finish:
KB_JUDGE_MODEL=openai/gpt-oss-120b bash $KB_REPO/scripts/sophia_ft/judge_all.sh
```

`base-r2` matters: the base must answer from the same round 2 index, or the comparison mixes
index and model effects. Answers and verdicts go to `$BUNDLE/work/*-r2*.jsonl` beside round 1's.
Since round 2 has vectors, the jobs load bge-m3 automatically.

### Results (2026-12-11)

Training: 5,558 examples (5,101 facts + 457 teacher), 1 epoch, 331 steps in 2 h 33 min
(about 25 s/step on a shared node), eval loss about 0.04; merge 5 min.

Judge: `ergo` on the ALCF Tara cluster, which also re-graded every round 1 set so all columns
share one judge. It is a reasoning model, so it needs `JUDGE_MAX_TOKENS=2000`, and now and
then it returns an empty reply, which `judge_answers.py` now retries:

```bash
export ALCF_AI_TOKEN=$(cat ~/.claude-alcf/gateway_key)   # written by ~/bin/global_inference
ALCF_INFERENCE_URL=https://inference-api.alcf.anl.gov/resource_server/tara/api/v1 \
KB_JUDGE_MODEL=ergo JUDGE_MAX_TOKENS=2000 bash $KB_REPO/scripts/sophia_ft/judge_all.sh
```

| ergo verdicts (C / P / W / unparsed) | r1 base | r1 fine-tune | r2 base | r2 fine-tune |
| --- | --- | --- | --- | --- |
| teacher_heldout (43) | 23 / 12 / 7 / 1 | 19 / 14 / 9 / 1 | **26 / 12 / 3 / 2** | 18 / 17 / 8 / 0 |
| moab_seed, with reference (25) | 11 / 5 / 9 / 0 | 9 / 10 / 6 / 0 | 11 / 9 / 4 / 1 | 12 / 11 / 2 / 0 |

Other sets under the same judge, held-out: hosted Gemma 4 E4B 25 / 10 / 7 / 1; Gemma 3 4B
(Ollama) 20 / 12 / 11 / 0.

| Citation checks | r1 base | r1 fine-tune | r2 base | r2 fine-tune |
| --- | --- | --- | --- | --- |
| held-out: cites a passage holding the answer | 38/39 | 37/39 | 39/41 | 38/41 |
| moab_seed: cites a passage holding the answer | 16/16 | 13/16 | 22/22 | 20/22 |
| moab_seed: answer passage in context | 16 | 16 | 22 | 22 |

Paired (same questions, CORRECT or not, two-sided sign test):

* r2 base vs r2 fine-tune, held-out: 26 vs 18 correct; 12 questions only the base got right,
  4 only the fine-tune (p = 0.08); WRONG 3 vs 8. The fine-tune is no better and probably
  worse on the paper questions: its answers are short (median 26 words against 118 on
  moab_seed) and lose facts, as in round 1.
* r2 base vs r2 fine-tune, moab_seed: 11 vs 12 correct (3 vs 4 discordant, p = 1.0);
  WRONG 4 vs 2.
* r1 base vs r2 base: held-out 23 to 26, moab_seed WRONG 9 to 4. The index, not the
  fine-tune, is what improved answers.

Item 2 of the plan (training contexts from the serving retriever) and item 4 (answers that
keep key numbers) were not in this round; the result above is what they are meant to fix.

Answers and verdicts: `$BUNDLE/work/{answers,judge}-local-{base,ft}-r2*.jsonl`
(`*-by-ergo.jsonl`), logs in `$R2/logs`.

## 10. Serve

```bash
qsub -v MODEL=$R2/work/merged,NAME=gemma4-moab-r2 $KB_REPO/scripts/sophia_ft/vllm_serve.pbs
KB_DB=$R2/kb-r2.sqlite $KB_REPO/scripts/sophia_ft/kb_chat.sh --name gemma4-moab-r2
# MCP server over the same index (stdio, for Claude Desktop or Claude Code through ssh):
KB_ACL_GROUPS=public kb --db $R2/kb-r2.sqlite serve
```

## Do not

* run plain `kb ingest` or `ingest --embed` on a copied index (section 4);
* publish `kb-r2.sqlite`, the bundle index or the merged model: they hold internal Confluence
  and paper text that may not be redistributed;
* write over `eval/teacher_heldout.yaml` or `eval/moab_seed.yaml`.

## Not covered: needs code first

| Round 2 plan item | State |
| --- | --- |
| 1a ingest `mct`, `tempestremap` | this runbook |
| 1b vectors | this runbook |
| 1c natural-language summaries per routine | not implemented |
| 2 RAFT contexts from the serving retriever (real top 8, serving prompt) | not implemented; `build_sft_dataset.py` still uses 3 sampled distractors |
| 3 broader mixture (prose, code, numbers) | partly: `build_paper_corpus.py --qa` and `kb sft-data` exist but were not in round 1's mix |
| 4 drop teacher answers that omit key numbers | not implemented |
| 5 one epoch | this runbook (default) |
| 6 held-out set of 300+ | not built |
| 7 re-merge, eval, judge, chat | this runbook |

Item 2 changes what the model is trained on, so a round 2 trained without it is a valid but
partial test of the plan.
