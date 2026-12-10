# Fine-tuning on Sophia with ALCF inference

How the E3SM/MOAB answer model is fine-tuned on ALCF Sophia, evaluated against
its untuned base and against hosted models, and judged with the ALCF inference
service, and then served for conversations (`kb chat`). Status and numbers
of the first run, and the plan for the next one, are at the end.

```
 training data (fine-tuning bundle)          retrieval index (data/kb.sqlite)
        |                                             |
  sophia_ft.pbs: pilot -> train (LoRA) -> merge       |
        |                                             |
  eval_ft.pbs: serve base and fine-tune locally ---- kb eval --answers (public passages)
        |                                             |
  ALCF inference: judge (Llama-3.3-70B)        alcf_baseline.pbs: hosted Gemma answers + judge
```

## Pieces

| What | Where | Role |
| --- | --- | --- |
| Fine-tuning bundle | `/lus/grand/projects/MOAB_App/vijaysm/ft-bundle-2026-11-19/ft-bundle-2026-11-19` (from `ft-bundle-2026-11-19.tar.gz`) | `run.sh` stages, training data (`work/train_mix.jsonl`: 4630 CIME/MOAB fact RAFT + 457 teacher RAFT examples), held-out questions (`repo/eval/teacher_heldout.yaml`, 43), judge script |
| Job scripts | bundle folder; copies in `scripts/sophia_ft/` | `sophia_ft.pbs` (train), `eval_ft.pbs` (local eval + judge), `alcf_baseline.pbs` (hosted baselines) |
| Trainer | `finetune/train_lora.py` (the bundle runs its own copy in `repo/`) | LoRA SFT with TRL, loss on the answer only |
| Local server | `finetune/serve_hf.py` | OpenAI-compatible `/v1/chat/completions` over `transformers`, for scoring a model without vLLM |
| Interactive serving | `scripts/sophia_ft/vllm_server.sh` (GPU node), `kb_chat.sh` (any node); vLLM env `E3SM-RAG/vllm-env` | the fine-tune behind a key-protected vLLM endpoint; `kb chat` conversations with retrieval (section 5) |
| Manuscript | `paper/` | the method, the Sophia implementation and the results, in LaTeX |
| Code for evals | this branch (`integrate/moab-focus`), checked out at `/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG-integrate` | ALCF provider, ACL filtering of passages sent to models |
| Index for evals | bundle `work/kb-eval.sqlite` (mode 600) | a copy of the Mac's `rag-pr5/data/kb.sqlite` (bundle `kb.sqlite`, 86,823 chunks, no vectors), upgraded by this branch. It holds the papers the held-out questions are about (`e3sm-papers`, `moab-papers`, ACL `public`) and internal Confluence (`e3sm-internal`, never sent: `KB_ACL_GROUPS=public`). Both jobs use it when present, else `E3SM-RAG-integrate/data/kb.sqlite` |
| Conda env | `/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG/conda-e3sm-rag` | torch + CUDA, transformers 5.22, peft, trl; has the `hf` CLI (`conda-e3sm-rag/bin/hf`, not on `PATH` by default) |
| Model cache | `HF_HOME=/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG/data/hf_cache` | downloaded on a login node; jobs run with `HF_HUB_OFFLINE=1` |

## Base model: Gemma 4 E4B

`google/gemma-4-E4B-it` replaced the bundle's `google/gemma-3-4b-it`:

| | Gemma 4 E4B | Gemma 3 4B |
| --- | --- | --- |
| Hosted on ALCF inference | yes, so the untuned model is a hosted baseline | no (only gemma-3-27b) |
| Chat template with tool calls | yes (needed for `kb sft-data` tool-calling examples) | no |
| License / access | Apache-2.0, not gated | Gemma terms, gated |
| Weights | 16 GB (7.9B parameters, ~4B active per token) | 8.6 GB (4.3B) |
| LoRA r=16 on text layers | 258 modules, 34.9M parameters | 238 modules, 29.8M parameters |

All 5087 training examples render with its chat template; none is longer than
4096 tokens (median 1564, p95 2316). Other candidates checked: Gemma 4 E2B
(smaller, not hosted on ALCF) and Qwen3-4B-Instruct (text-only, good tool
calling, not Gemma, not hosted).

Two changes to `train_lora.py` were needed (both copies):

* LoRA targets only the language model (`LORA_TARGETS`): Gemma 3 and 4
  checkpoints also contain vision/audio towers whose layers have the same names,
  and Gemma 4 wraps them in `Gemma4ClippableLinear`, which PEFT rejects.
* Gradient checkpointing on (not in `--smoke`), so 4096-token examples of an
  8B-parameter model fit on one A100.

The bundle's `./run.sh check` therefore reports `repo/finetune/train_lora.py`
as changed; that is expected, as is `tools/judge_answers.py` (retries for hosted
judges, `JUDGE_MAX_TOKENS`; copy in `scripts/sophia_ft/judge_answers.py`). (`check` also calls `shasum`, missing on Linux:
use `sha256sum -c SHA256SUMS`.)

## One-time setup

1. Hugging Face login with the cache the jobs use (Gemma 4 is not gated, but a
   login avoids rate limits; Gemma 3 needs the license accepted first):
   ```bash
   HF_HOME=/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG/data/hf_cache \
     /lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG/conda-e3sm-rag/bin/hf auth login
   ```
2. Download on a login node (compute nodes have no direct internet):
   ```bash
   HF_HOME=... conda-e3sm-rag/bin/hf download google/gemma-4-E4B-it      # 15 GB
   ```
3. An ALCF inference token for judging and hosted baselines: either
   `export ALCF_AI_TOKEN=...` before `qsub -v ALCF_AI_TOKEN ...`, or ALCF's
   `inference_auth_token.py` in `$HOME` (authenticated once, `globus-sdk`
   installed) so jobs fetch tokens themselves. See
   [ALCF_INFERENCE.md](ALCF_INFERENCE.md). Compute nodes reach the service only
   through `proxy.alcf.anl.gov:3128`; the scripts set it.

## Jobs

All run from the bundle folder on the `by-gpu` queue, one A100 each, account
`MOAB_App`. Logs go to `work/*.log` when the job ends (PBS copies them back at
the end); `work/train.log` grows while training runs.

### 1. Train: `sophia_ft.pbs`

```bash
qsub -v BASE_MODEL=google/gemma-4-E4B-it,STAGES="pilot train merge" sophia_ft.pbs
```

| Stage | Does | Output | Time (first run) |
| --- | --- | --- | --- |
| `pilot` | 20 steps on 256 examples: GPU, memory, data | `work/pilot/` | ~11 min incl. loading |
| `train` | 2 epochs, LoRA r=16 alpha=32, lr 2e-4, batch 1 x grad-accum 16, max 4096 tokens, bf16; 4833 train / 254 eval examples, 606 steps, eval every 100 | `work/lora/`, `work/train.log` | ~2 h (measured ~12 s/step on an A100-SXM4-40GB) plus evals |
| `merge` | adapter merged into the base | `work/merged/` (~16 GB) | minutes |

Overrides (`-v`): `EPOCHS`, `LR`, `RANK`, `ALPHA`, `BATCH`, `GRAD_ACCUM`,
`MAX_LENGTH`, `BASE_MODEL`. Walltime is 6 h. The stage `judge <tag>` also works
here when a token is passed (`STAGES="judge baseline"`).

### 2. Evaluate the fine-tune: `eval_ft.pbs`

```bash
qsub -W depend=afterok:<train job id> -v ALCF_AI_TOKEN eval_ft.pbs
```

For each of `base=google/gemma-4-E4B-it` and `ft=work/merged`: start
`finetune/serve_hf.py` on the GPU, run `kb eval --answers` on the 43 held-out
questions (retrieval: hybrid BM25 + bge-m3 vectors, k=8, public passages only),
stop the server. Then the ALCF judge (`meta-llama/Llama-3.3-70B-Instruct`)
grades every answer CORRECT / PARTIAL / WRONG against the reference.

Outputs: `work/answers-local-{base,ft}.jsonl`, `work/eval-local-*.txt`
(citation and gold-passage scores), `work/judge-local-*.jsonl`. Without a token
the answers are kept and the judge commands are printed at the end of
`work/eval_ft.log`. Quick test: `-v MODELS="base=google/gemma-4-E4B-it",QUESTIONS=work/q2.yaml`.

Both models see the same passages and prompts, so the difference is the
fine-tune. `serve_hf.py` decodes greedily (it ignores the requested
temperature unless started with `--sample`), up to 1200 new tokens, so reruns
give the same answers.

### 3. Hosted baselines: `alcf_baseline.pbs`

```bash
qsub -v ALCF_AI_TOKEN alcf_baseline.pbs                              # gemma-4-E4B-it, gemma-3-27b-it
qsub -v ALCF_AI_TOKEN,MODELS="google/gemma-4-31B-it" alcf_baseline.pbs
```

Same questions and retrieval; the models run on the ALCF service. Outputs
`work/answers-alcf-*.jsonl`, `work/judge-alcf-*.jsonl`. The hosted Gemma 4 E4B
should score close to the local `base` run (same weights, different server);
a large gap points at the serving path, not the model.

### 4. Use the fine-tuned model: `ask_ft.pbs`, other question sets

The fine-tune is `work/merged` (the LoRA adapter merged into Gemma 4 E4B; the
adapter alone is `work/lora`). The local server handles one request at a time,
so use these scripts to test the model, not to serve users.

Ask your own questions (one per line in a text file). Each one is answered with
retrieval from the bundle index and written to `work/ask-<tag>.md` with its sources:

```bash
qsub -v QFILE=$PWD/questions.txt ask_ft.pbs                                    # fine-tune
qsub -v QFILE=$PWD/questions.txt,MODEL=google/gemma-4-E4B-it,TAG=base ask_ft.pbs  # same questions, base
```

Run the scored comparison on another question set, for example the 25 MOAB
questions that have reference answers. The training data came from papers, so
this tests whether the fine-tune carries over to code questions:

```bash
qsub -v QUESTIONS=$KB_REPO/eval/moab_seed.yaml eval_ft.pbs   # -> work/answers-local-{base,ft}@moab_seed.jsonl
bash $KB_REPO/scripts/sophia_ft/judge_all.sh                 # grades @moab_seed sets against moab_seed.yaml
```

### 5. Chat with the fine-tune: `vllm_server.sh` and `kb_chat.sh`

Two scripts split the work. `vllm_server.sh` serves the model with vLLM on a
compute node. `kb_chat.sh` talks to it from any node, login or compute, with
retrieval from the bundle index on every message (`kb chat`). The server writes
its address to `~/.config/kb/vllm-<name>.env`, and the home directory is shared
by all nodes, so the client finds the server on its own. Nothing needs copying.

**Server, option A: on an interactive GPU node.** Open a terminal with a TTY
(`ssh -t`) and follow `GPU_ACCESS.md` (`qsub -I`), then:

```bash
S=/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG-integrate/scripts/sophia_ft
$S/vllm_server.sh            # starts in the background, waits until it answers (about 4 min), returns
$S/vllm_server.sh --status   # where it runs and whether it answers
$S/vllm_server.sh --stop     # on the same node; leaving the interactive job also stops it
```

**Server, option B: a batch job.** This takes one GPU for 4 h by default and
runs `vllm_server.sh --foreground`:

```bash
qsub vllm_serve.pbs                      # log: work/vllm_serve.log; stop with qdel <job id>
qsub -l walltime=08:00:00 vllm_serve.pbs
```

**Client, on any node:**

```bash
$S/kb_chat.sh                                     # conversation: /sources, /reset, /quit
$S/kb_chat.sh ask "How does iMOAB compute the coverage mesh?"   # one question
$S/kb_chat.sh --check                             # does the server answer?
```

`kb_chat.sh` takes `kb chat` options such as `--history 6`, `--no-rewrite` and
`-k 12`. It checks the server first and says what is wrong: none started, still
loading, stopped, or a wrong key. `KB_ACL_GROUPS` (default `public`) chooses the
passages, and `KB_DB` the index.

To compare models side by side, give each server its own name. For example, run
`vllm_server.sh --name gemma4-base --model google/gemma-4-E4B-it` on one node.
Then use `kb_chat.sh --name gemma4-base`, while `kb_chat.sh` alone still reaches
the fine-tune.

How it works:

* **vLLM env.** vLLM 0.35 runs in its own env, `E3SM-RAG/vllm-env` (Python 3.13).
  The project env's Python 3.15 has no vLLM wheels.
* **Key.** The server listens on all of the node's interfaces, but accepts only
  requests that carry the key in `~/.config/kb/vllm.key`. The key is made on
  first use with mode 600. Both scripts pass it through stdin or the
  environment, never on a command line, which other users on a shared node can
  read.
* **Port.** The port is chosen free at start, because `by-gpu` jobs share nodes.
* **Proxy.** `kb_chat.sh` adds the server's node to `no_proxy`. Through the
  ALCF proxy, compute nodes are unreachable: the request fails with an HTTP 502
  "Squid" error page.
* **`kb` code.** `kb_chat.sh` runs the `kb` code from this checkout. The env's
  `kb` command comes from the `E3SM-RAG` checkout, which has no `kb chat`.
* **From a laptop.** Tunnel through a login node with
  `ssh -N -L 8000:<node>:<port> sophia.alcf.anl.gov`. The node and port are
  listed in the `.env` file. Then set `KB_LLM_URL=http://localhost:8000/v1`,
  `KB_LLM_MODEL=gemma4-moab` and `KB_LLM_API_KEY` to the key.
* **Tool calls.** vLLM supports tool calls, so `kb ask --mode single|multi`
  also works against the server. Whether the fine-tune still makes good tool
  calls is untested: it was trained only on the retrieve-then-answer format,
  which `kb chat` and `--mode rag` use.

To run it in Ollama on a Mac instead, copy `work/merged` over and import it with
`ollama create` (Modelfile `FROM <dir>`, with the base Gemma 4 template). Keep the
model private: it was trained on paper text that is not ours to redistribute, so
don't push it to a model hub.

### Comparing

The bundle's original baseline (Gemma 3 4B through Ollama, all passages):
`baseline/gemma3-4b-ollama_teacher_judge.jsonl` (25 correct, 12 partial, 6
wrong by its judge; 23 / 7 / 13 by the ALCF Llama-3.3-70B judge,
`work/judge-baseline.jsonl`). The new runs retrieve public passages only, so
compare the new runs with each other first.

### Use the bundle's index

The held-out questions are all about six papers (`category: paper`). The Sophia
index `E3SM-RAG/data/kb.sqlite` has no papers source, so with it the right
passage is never retrieved and both models answer "the passages do not say"
(judged WRONG: 1 correct of 43 for the base). Evaluate with the bundle's index:
copy `rag-pr5/data/kb.sqlite` from the Mac to the bundle folder as `kb.sqlite`
(`chmod 600`), then `cp kb.sqlite work/kb-eval.sqlite`; the jobs pick it up. With
it, retrieval finds the expected paper in the top 8 for 38 of 43 questions
(`kb eval`, BM25, public passages; the bundle baseline: 37 of 41). It has no
vectors, so the jobs run BM25 + facts and do not load bge-m3. Results from the
paper-less index are kept in `work/nopapers/`.

## Data handling

* Training data is the bundle's prepared `train_mix.jsonl`; nothing is trained
  on an index directly. Do not publish the bundle's `kb.sqlite` /
  `work/kb-eval.sqlite` or train on them: they hold internal Confluence pages
  (`e3sm-internal`) and paper text whose licenses do not allow redistribution.
  Keep them mode 600 and delete them when done. (The Sophia
  `E3SM-RAG/data/kb.sqlite` holds neither.)
* Evals send questions and retrieved passages to the model; with
  `KB_ACL_GROUPS=public` (set by the scripts) internal pages are never sent,
  also not to the ALCF service. The judge sees question, reference and answer.
* The ALCF token is never written to files; pass it with `qsub -v ALCF_AI_TOKEN`
  (no value: copied from your shell) or let jobs fetch it with ALCF's helper.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `hf: command not found` | use `conda-e3sm-rag/bin/hf` (or activate the env) |
| ALCF calls time out in a job | proxy missing: `source scripts/alcf_env.sh` sets it inside PBS jobs |
| `HTTP 401/403 ... ALCF_AI_TOKEN`, or `alcf_env.sh: ALCF_AI_TOKEN is expired or invalid` | token expired (about 48 h); get a new one. `alcf_env.sh` now checks the token first, so jobs stop at once instead of writing 43 error answers (as the first `alcf_baseline.pbs` run did; kept in `work/expired-token/`) |
| `Target module Gemma4ClippableLinear ... is not supported` | old `train_lora.py`; use the version with `LORA_TARGETS` |
| CUDA out of memory in `pilot` | lower `MAX_LENGTH` (p95 is 2316 tokens) or use Gemma 4 E2B |
| job log empty while running | PBS writes `-o` logs at job end; watch `work/train.log` or `work/serve-*.log` |
| nearly every answer says the passages lack the information | the index has no papers: use the bundle's index (above) |
| `python: No module named yaml` when judging | system Python; use `conda-e3sm-rag/bin/python` |
| eval takes minutes per question | fixed: vector search kept the matrix on disk (now cached in memory); importing sentence-transformers from Lustre also costs ~3 min once |
| `kb chat` fails with HTTP 502 and a Squid error page | the request went through the ALCF proxy, which cannot reach compute nodes; use `kb_chat.sh`, or add the node to `no_proxy` |
| vLLM: `Can't load feature extractor for .../work/merged` | the merged model lacks `processor_config.json`; copy it from the base snapshot, or re-merge with the current `merge_lora.py` |
| vLLM: `OSError: [Errno 98] Address already in use` | another job on the shared node holds the port; `vllm_server.sh` picks a free port unless `--port` is given |
| `kb_chat.sh: no answer from ... HTTP 000` | the server is still loading (about 4 min), or its job ended; `vllm_server.sh --status`, `qstat`, `work/vllm-<name>.log` |
| `kb: error: no domain configs found in config/domains` | `kb` was run outside a checkout; `kb_chat.sh` changes to the repo directory itself |
| vLLM log: `Found ulimit of 16384 ...`, `Encoder cache ... video embeddings` | harmless |
| `qsub -I` hangs | interactive jobs need a TTY; use the batch scripts (see `GPU_ACCESS.md`) |

## Status of the first run (2026-12-02)

| Job | Id | State |
| --- | --- | --- |
| `sophia_ft.pbs` pilot+train+merge, Gemma 4 E4B | 210822 | done, exit 0, 2 h 47 min: training 2 h 28 min (606 steps), merge 5 min; `work/lora/` (checkpoints 200/400/600/606), `work/merged/` (15 GB) |
| `eval_ft.pbs` quick test (base, 2 questions) | 210830 | passed in 7 min: server up, 2 answers written (`work/test-q2/`), judge skipped (no token) |
| `eval_ft.pbs` base vs fine-tune, Sophia index (no papers) | 210832, 210982, 210984 | 210832 hit the 3 h walltime (vector search took 20-90 s per query, since fixed); the fine-tune half was rerun. Invalid comparison: the index lacks the papers (`work/nopapers/`) |
| `eval_ft.pbs` base vs fine-tune, bundle index | 211068 | done in 28 min. Cites a passage holding the answer: base 38/39, ft 37/39; cites anything: base 42/43, ft 43/43. Mean answer length 96 (base) vs 50 (ft) tokens. Not judged yet (no token) |
| `eval_ft.pbs` base vs fine-tune on `eval/moab_seed.yaml` | 212448 | done (2026-12-09); see "MOAB source-code questions" below. Not judged yet (no token in the job) |
| `vllm_serve.pbs` / `vllm_server.sh` tests | 212458-212510 | port clash, missing processor file, then working; client tested from a login node and a compute node |
| `alcf_baseline.pbs` | 2026-12-05 | first run failed (expired token, all answers HTTP 401); rerun answered with gemma-4-E4B (judge step failed, judged afterwards with `scripts/sophia_ft/judge_all.sh`); gemma-3-27b not run yet |

Training: train loss 0.044 (mean over both epochs; ~0.01-0.03 at the end),
token accuracy 0.99. Held-out eval loss by epoch:

| epoch | 0.33 | 0.66 | 0.99 | 1.32 | 1.65 | 1.98 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eval loss | 0.0473 | 0.0415 | **0.0404** | 0.0408 | 0.0409 | 0.0413 | 0.0412 |

Eval loss is lowest after one epoch and rises slightly in the second (mild
overfitting, small in absolute terms). The merged model is from the final
step; if the answer eval favours less fitting, retrain with `EPOCHS=1` or merge
`work/lora/checkpoint-400`. The merge log line "no processor copied" was
*not* harmless. `serve_hf.py` needs only the tokenizer, but vLLM loads Gemma 4
as a multimodal model and fails without `processor_config.json` ("Can't load
feature extractor"). The merge skipped that file because `AutoProcessor` needs
Pillow and torchvision, which the env lacks. The file was copied into
`work/merged` by hand on 2026-12-09, and `merge_lora.py` now copies the
processor files directly.

To judge 210832's answers, on a login node with a token:
`export ALCF_AI_TOKEN=...; source scripts/alcf_env.sh`, then the
`judge_answers.py` commands at the end of `work/eval_ft.log`.

### Judged results (2026-12-07)

Judge: `openai/gpt-oss-120b` on ALCF (`JUDGE_MAX_TOKENS=2000`), because the
Llama-3.3-70B endpoint was "online but not ready" for days. All four sets were
graded by it; 43 held-out paper questions, bundle index, public passages, BM25.

| Model | Correct | Partial | Wrong |
| --- | --- | --- | --- |
| Gemma 3 4B, Ollama Q4 (bundle baseline) | 27 | 6 | 10 |
| Gemma 4 E4B, local bf16 (`base`) | 27 | 7 | 9 |
| Gemma 4 E4B + LoRA (`ft`) | 29 | 5 | 9 |
| Gemma 4 E4B, hosted on ALCF | 30 | 6 | 7 |

* Fine-tune vs base, per question: better on 7, worse on 5, same on 31. The
  +2 correct is within noise for 43 questions.
* The fine-tune never refuses (0 of its 9 wrong are "information unavailable";
  base: 3 of 9) and answers about half as long. Its wrong answers are mostly
  misread numbers (e.g. 4.7x for 47x, 4.3 s for 0.18 s) or contradicted facts.
* Local base and hosted Gemma 4 E4B (same weights, greedy vs the service's
  sampling) agree on 38 of 43 questions; the 3-correct gap is serving noise.

Re-judge with: `KB_JUDGE_MODEL=openai/gpt-oss-120b bash scripts/sophia_ft/judge_all.sh`
(any directory; it judges every answer set without verdicts and the bundle
baseline); verdicts in
`work/judge-*-by-gpt-oss-120b.jsonl`.

### MOAB source-code questions (2026-12-09)

32 questions from `eval/moab_seed.yaml` (25 with reference answers), job
212448, same index and retrieval as above (public passages, BM25, 8 passages).
Deterministic metrics; judging with gpt-oss-120b is pending (run `judge_all.sh`,
which grades the `@moab_seed` sets against `eval/moab_seed.yaml`).

| | base | ft |
| --- | --- | --- |
| cites a passage | 28/32 | 31/32 |
| all citations valid | 28/32 | 31/32 |
| cites a passage from an expected file (when one was retrieved) | 16/16 | 13/16 |
| median answer length (words) | 90 | 29 |

The fine-tune's 3 "misses" cite another passage with the same content
(`iMOAB.cpp` instead of `iMOAB.h`, website pages instead of `tools/docs`).
Its answers are correct on inspection.

An expected file reached the context for only 16 of 32 questions:

| Category | Questions | Expected file in context |
| --- | --- | --- |
| tools | 8 | 8 |
| iMOAB (api + imoab) | 7 | 5 |
| mbtempest | 4 | 3 |
| coupler (driver-moab Fortran) | 5 | 0 |
| mct_vs_moab | 4 | 0 |
| tempestremap | 3 | 0 |
| examples | 1 | 0 |

Two causes, both in the index, not the model:

* **Missing sources.** `mct` and `tempestremap` are configured in
  `config/domains/moab.yaml` but have 0 chunks in the bundle index.
* **Prose outranks code.** `driver-moab` is indexed (1,665 chunks), but for the
  5 coupler questions 30 of the 40 retrieved passages came from the GMD 2020
  MOAB-E3SM paper and 1 from `driver-moab`. BM25 matches natural-language
  questions to prose about the coupler, not to Fortran. The bundle index has no
  dense vectors.

## Next round: more corpus, better fine-tuning

The first run's lessons, in order of expected payoff. The manuscript
(`paper/`) gives the evidence for each.

1. **Corpus coverage (index, not model).**
   * Ingest `mct` and `tempestremap` (configured, never ingested here).
   * Build dense vectors (bge-m3) for the evaluation index, so that code is
     reachable from natural-language questions.
   * Index a generated natural-language summary for each routine, next to its
     code.
   * Re-run `kb eval eval/moab_seed.yaml` and the held-out retrieval eval after
     each change.
2. **Training contexts from the serving retriever.** Build RAFT contexts from
   the real top-8 for each question, misses included, with the serving prompt:
   its instruction, its `title | citation` headers and 8 passages. The first
   run used random distractors, 3-4 passages and a shorter instruction.
3. **Mixture.** 91% of the first set was templated configuration facts, and
   only 214 examples came from papers. Add questions about prose, code
   (iMOAB, tools, coupler) and numbers. Keep internal Confluence out of
   training.
4. **Keep the facts.** Teach answers that state the key numbers and names
   verbatim, since misread numbers are the main error. Drop teacher answers
   that omit them.
5. **One epoch**, or keep the best checkpoint: eval loss was lowest at epoch
   0.99.
6. **A bigger held-out set.** 300+ questions across papers, code and docs; with
   43 questions, ±2 correct is noise.
7. **Re-merge with the current `merge_lora.py`**, then evaluate with
   `eval_ft.pbs` on both question sets, judge with `judge_all.sh`, and chat with
   `vllm_server.sh` + `kb_chat.sh`.
