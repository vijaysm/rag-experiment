# Using the ALCF inference service

ALCF hosts open-weight models (Gemma 4, gpt-oss, Llama, Mistral, Nemotron, ...)
behind an OpenAI-compatible API. Everything in this repository that calls a
model can use it: the agents (`kb ask`, `kb eval-answers`), the
retrieve-then-answer path (`kb ask --mode rag`, `kb eval --answers`), the judge,
embeddings, `finetune/build_paper_corpus.py --qa`, and the fine-tuning bundle's
judge stage. No GPU job is needed to serve a model.

Checked on 2026-12-02 from `sophia-login-02` and from a `by-gpu` compute node.

## 1. Access token (you provide it)

Requests carry `Authorization: Bearer $ALCF_AI_TOKEN`. The token is personal
and expires (about 48 hours). Never write it into this repository, a domain
YAML or a batch script. Get one with ALCF's helper script (Globus login, see
<https://docs.alcf.anl.gov/services/inference-endpoints/>):

```bash
wget https://raw.githubusercontent.com/argonne-lcf/inference-endpoints/refs/heads/main/inference_auth_token.py
python inference_auth_token.py authenticate          # once; opens a Globus login
export ALCF_AI_TOKEN=$(python inference_auth_token.py get_access_token)
```

Keep `inference_auth_token.py` in your home directory (or point `ALCF_AUTH_SCRIPT`
at it) and install `globus-sdk` in the environment (`pip install globus-sdk`):
then `scripts/alcf_env.sh` fetches a fresh token by itself whenever
`ALCF_AI_TOKEN` is unset, also inside batch jobs, from the Globus login saved by
`authenticate` (it lasts about six months of use).

Without the token every ALCF call stops with
`the ALCF inference service needs an access token: export ALCF_AI_TOKEN=<token>`;
an expired token gives HTTP 401/403 with the same hint.

## 2. Endpoints and models

| Cluster | Base URL (`https://inference-api.alcf.anl.gov` + ...) | Notes |
| --- | --- | --- |
| Sophia (vLLM) | `/resource_server/sophia/vllm/v1` | default here; chat, embeddings, tool calls |
| Tara, Minerva | `/resource_server/tara/api/v1`, `/resource_server/minerva/api/v1` | other model sets |
| Metis | `/resource_server/metis/api/v1` | chat and responses only |

The current list: `curl -H "Authorization: Bearer $ALCF_AI_TOKEN" https://inference-api.alcf.anl.gov/resource_server/list-endpoints`.

Tested with this repository's tool-calling agents (Chat Completions with `tools`):

| Model | Use |
| --- | --- |
| `google/gemma-4-31B-it` | default answering model; tool calls and citations work |
| `google/gemma-4-E4B-it` | small Gemma, a hosted baseline for the 4B fine-tune |
| `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | tool calls work; they spend output tokens on reasoning, so keep `max_tokens` generous |
| `meta-llama/Llama-3.3-70B-Instruct` | default judge |
| `google/embeddinggemma-300m` (768-d), `Salesforce/SFR-Embedding-Mistral` | embeddings |

## 3. Compute nodes need the proxy

Login nodes reach the service directly. Compute nodes do not (the connection
times out); they must go through the ALCF proxy:

```bash
export https_proxy=http://proxy.alcf.anl.gov:3128 http_proxy=http://proxy.alcf.anl.gov:3128
```

`scripts/alcf_env.sh` sets it whenever it runs inside a PBS job.

## 4. Use it

```bash
export ALCF_AI_TOKEN=...                 # step 1
source scripts/alcf_env.sh               # or: source scripts/alcf_env.sh openai/gpt-oss-120b
kb ask "How does the MOAB driver apply projection weights?"           # agents
kb ask "What does mbsize report?" --mode rag                          # retrieve, then answer
kb eval --answers eval/e3sm_seed.yaml --out answers.jsonl             # RAG answer eval
kb eval-answers eval/moab_seed.yaml --mode single --limit 5           # agents + judge
```

`alcf_env.sh` sets:

| Variable | Value |
| --- | --- |
| `KB_LLM_PROVIDER` | `alcf` (Chat Completions with tool calls; token from `ALCF_AI_TOKEN`) |
| `KB_LLM_BASE_URL` | Sophia vLLM URL (override `ALCF_INFERENCE_URL` for another cluster) |
| `KB_LLM_MODEL` | first argument, default `google/gemma-4-31B-it` |
| `KB_JUDGE_PROVIDER`, `KB_JUDGE_MODEL` | `alcf`, `meta-llama/Llama-3.3-70B-Instruct` |
| `KB_ACL_GROUPS` | `public` unless already set |
| `JUDGE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY` | the same judge for the fine-tuning bundle's `tools/judge_answers.py` |
| `https_proxy`, `http_proxy` | ALCF proxy, inside PBS jobs only |

Without the script: `export KB_LLM_PROVIDER=alcf KB_LLM_MODEL=<model>`, or pass
`--provider alcf --model <model>` to `kb ask` / `kb eval-answers`.

Embeddings: `export KB_EMBED_URL=alcf KB_EMBED_MODEL=google/embeddinggemma-300m`,
then `kb ingest --embed`. Every chunk is sent to the service; a vector index
built with one embedding model cannot be queried with another.

## 5. Batch jobs

Pass the token from your shell without writing it anywhere (`-v NAME` with no
value copies the variable):

```bash
qsub -v ALCF_AI_TOKEN scripts/eval_alcf.pbs
qsub -v ALCF_AI_TOKEN,MODEL=google/gemma-4-E4B-it scripts/eval_alcf.pbs
```

`scripts/eval_alcf.pbs` runs the RAG answer evals for both domains and the MOAB
agent eval with the judge, and writes results under `data/eval/<model>-<time>/`.
Results of a job are only as fresh as the token: a long run needs a token with
enough lifetime left.

## 6. Fine-tuning with it

Training runs on Sophia GPUs (`finetune/`, the fine-tuning bundle); the service
helps around it:

* **Baseline before training:** `KB_LLM_MODEL=google/gemma-4-E4B-it` with
  `kb eval --answers` gives the hosted small-Gemma score a fine-tune must beat.
* **Teacher data:** `kb eval-answers QUESTIONS --trace-dir traces/` with a large
  ALCF model writes agent traces; `kb sft-data --traces traces/` turns the
  verified ones into tool-calling training examples. Use a questions file other
  than the eval sets (they are held out).
* **Paper Q&A:** `KB_LLM_PROVIDER=alcf python finetune/build_paper_corpus.py --qa 3`.
* **Judging the fine-tune:** the bundle's `judge` stage reads `JUDGE_*`, which
  `alcf_env.sh` points at the ALCF judge.

The full Sophia fine-tuning run (training, local eval, hosted baselines, judge)
is in [FINETUNE_SOPHIA.md](FINETUNE_SOPHIA.md).

## 7. What is sent

Questions, retrieved passages and tool results go to the service. `kb ask`,
`kb eval --answers` and the agents retrieve only from `KB_ACL_GROUPS` (default
`public`), so the internal Confluence pages (`e3sm-internal`) are not sent unless
you add that group. Check ALCF's terms before widening it.
