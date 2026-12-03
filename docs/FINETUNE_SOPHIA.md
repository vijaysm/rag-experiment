# Fine-tuning on Sophia with ALCF inference

How the E3SM/MOAB answer model is fine-tuned on ALCF Sophia, evaluated against
its untuned base and against hosted models, and judged with the ALCF inference
service. Status and numbers of the first run are at the end.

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
| Code for evals | this branch (`integrate/moab-focus`), checked out at `/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG-integrate` | ALCF provider, ACL filtering of passages sent to models |
| Index for evals | `E3SM-RAG-integrate/data/kb.sqlite` | a copy of `E3SM-RAG/data/kb.sqlite` (81,243 chunks with bge-m3 vectors), upgraded in place by this branch; the original is untouched |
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
as changed; that is expected. (`check` also calls `shasum`, missing on Linux:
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

### Comparing

The bundle's original baseline (Gemma 3 4B through Ollama, all passages):
`baseline/gemma3-4b-ollama_teacher_judge.jsonl` (25 correct, 12 partial, 6
wrong by its judge; 23 / 7 / 13 by the ALCF Llama-3.3-70B judge,
`work/judge-baseline.jsonl`). The new runs retrieve public passages only, so
compare the new runs with each other first.

## Data handling

* Training data is the bundle's prepared `train_mix.jsonl`; nothing is trained
  on the index directly. Do not publish `data/kb.sqlite` or train on it: it
  holds internal Confluence pages (`e3sm-internal`) and paper text whose
  licenses do not allow redistribution.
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
| `HTTP 401/403 ... ALCF_AI_TOKEN` | token missing or expired (about 48 h); get a new one |
| `Target module Gemma4ClippableLinear ... is not supported` | old `train_lora.py`; use the version with `LORA_TARGETS` |
| CUDA out of memory in `pilot` | lower `MAX_LENGTH` (p95 is 2316 tokens) or use Gemma 4 E2B |
| job log empty while running | PBS writes `-o` logs at job end; watch `work/train.log` or `work/serve-*.log` |
| `qsub -I` hangs | interactive jobs need a TTY; use the batch scripts (see `GPU_ACCESS.md`) |

## Status of the first run (2026-12-02)

| Job | Id | State |
| --- | --- | --- |
| `sophia_ft.pbs` pilot+train+merge, Gemma 4 E4B | 210822 | done, exit 0, 2 h 47 min: training 2 h 28 min (606 steps), merge 5 min; `work/lora/` (checkpoints 200/400/600/606), `work/merged/` (15 GB) |
| `eval_ft.pbs` quick test (base, 2 questions) | 210830 | passed in 7 min: server up, 2 answers written (`work/test-q2/`), judge skipped (no token) |
| `eval_ft.pbs` base vs fine-tune, `-W depend=afterok:210822` | 210832 | released after training; queued for a GPU. No token passed, so it prints the judge commands |
| `alcf_baseline.pbs` | not submitted | needs `ALCF_AI_TOKEN` from the user |

Training: train loss 0.044 (mean over both epochs; ~0.01-0.03 at the end),
token accuracy 0.99. Held-out eval loss by epoch:

| epoch | 0.33 | 0.66 | 0.99 | 1.32 | 1.65 | 1.98 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eval loss | 0.0473 | 0.0415 | **0.0404** | 0.0408 | 0.0409 | 0.0413 | 0.0412 |

Eval loss is lowest after one epoch and rises slightly in the second (mild
overfitting, small in absolute terms). The merged model is from the final
step; if the answer eval favours less fitting, retrain with `EPOCHS=1` or merge
`work/lora/checkpoint-400`. The merge log line "no processor copied" is
harmless: text serving needs only the tokenizer.

To judge 210832's answers, on a login node with a token:
`export ALCF_AI_TOKEN=...; source scripts/alcf_env.sh`, then the
`judge_answers.py` commands at the end of `work/eval_ft.log`.
