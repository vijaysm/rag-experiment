# Testing ladder: from laptop to GPU cluster

Every rung uses the same code and the same OpenAI-compatible API, so a kink
found low on the ladder is fixed once. Only move up when the rung below passes.

| Rung | Where | Needs | What it proves |
| --- | --- | --- | --- |
| 0 | Laptop, no model | nothing | Retrieval, citations, MCP tools |
| 1 | Laptop, mock model | nothing | Prompt → answer → citation scoring plumbing |
| 2 | Laptop, small Gemma via Ollama | Ollama, ~3 GB disk | Real answers, citation behaviour, prompt tuning |
| 2b | Hosted Gemma (Google AI Studio) | free API key | Same, with a larger Gemma, no local install |
| 2c | ALCF inference service (on ALCF machines) | `ALCF_AI_TOKEN` | Gemma 4 / gpt-oss / Llama with tool calls, judge, embeddings; no GPU job |
| 3 | Training smoke test on CPU | `pip install -e '.[train]'` | Data, loss masking, LoRA save/reload |
| 4 | Small LoRA on one GPU | Colab/laptop GPU or one debug-queue node | Real Gemma training, before/after eval |
| 5 | Cluster | ALCF/NERSC allocation | Full training run and a shared vLLM endpoint |

## 0. Retrieval only (no model)

```bash
kb -v ingest
kb eval eval/e3sm_seed.yaml && kb eval eval/moab_seed.yaml   # recall@k
kb serve                      # then add it to Claude Desktop / Claude Code (README)
```

Ask questions through Claude with the MCP server attached: this tests what
Gemma will later see (the retrieved passages and their citations) without any
Gemma at all.

## 1. Mock model

```bash
export KB_LLM_URL=mock
kb ask "What does the mbtempest --order option set?"
kb eval --answers eval/moab_seed.yaml --out answers.jsonl
```

The mock "model" quotes the first passage and cites it. It checks the prompt,
the call, the citation parser and the scoring, nothing about model quality.

## 2. Small Gemma on your laptop (Ollama)

```bash
# https://ollama.com/download, then:
ollama pull gemma3:4b          # or gemma3:1b on a smaller machine
export KB_LLM_URL=http://localhost:11434/v1 KB_LLM_MODEL=gemma3:4b
kb ask "How many MPI tasks per node on pm-cpu?"
kb eval --answers eval/e3sm_seed.yaml --out answers-gemma3-4b.jsonl
```

Read `answers-*.jsonl`: each record has the answer, the passages it cited, and
whether it cited validly (`valid`), cited a passage holding the answer (`gold`)
and contains the expected facts (`content`). These scores are the baseline that
fine-tuning has to beat. Use the newest Gemma tag Ollama offers.

## 2b. Hosted Gemma, nothing installed (Google AI Studio)

Create an API key in Google AI Studio, then:

```bash
export KB_LLM_URL=https://generativelanguage.googleapis.com/v1beta/openai
export KB_LLM_API_KEY=<your key>  KB_LLM_MODEL=gemma-3-27b-it   # any Gemma id it lists
export KB_LLM_MERGE_SYSTEM=1      # if the endpoint rejects a system message for Gemma
kb eval --answers eval/e3sm_seed.yaml --out answers-gemma3-27b.jsonl
```

Note the provider's data terms before sending non-public content.

## 2c. ALCF inference service

On Sophia or Polaris, with a token from ALCF (see [ALCF_INFERENCE.md](ALCF_INFERENCE.md)):

```bash
export ALCF_AI_TOKEN=<token>
source scripts/alcf_env.sh google/gemma-4-E4B-it     # small Gemma: the fine-tune's baseline
kb eval --answers eval/e3sm_seed.yaml --out answers-gemma4-e4b.jsonl
source scripts/alcf_env.sh                           # google/gemma-4-31B-it, judge Llama-3.3-70B
kb eval-answers eval/moab_seed.yaml --mode single --limit 5
```

Inside a batch job compute nodes need the ALCF proxy; `alcf_env.sh` sets it, and
`qsub -v ALCF_AI_TOKEN scripts/eval_alcf.pbs` runs the evals on a compute node.

## 3. Training smoke test (CPU, no downloads)

```bash
pip install -e '.[train]'
python finetune/build_sft_dataset.py
python finetune/train_lora.py --smoke
```

Trains a LoRA adapter on a ~1M-parameter random model with a tokenizer built
from the data, then reloads the adapter and generates. It catches data and
configuration bugs in about a minute. It found one already: with
`--max-length 1024`, 60 of 64 examples (about 1,700 tokens each) were
truncated, cutting off the answers the loss is computed on. The script now drops
and counts over-long examples instead of training on nothing.

## 4. Small real LoRA on one GPU

On a Colab GPU, a laptop GPU, or one node in a debug queue (`salloc` an
interactive GPU node on Perlmutter, or the debug queue on Polaris):

```bash
huggingface-cli login            # Gemma is gated: accept the license on its HF page first
python finetune/train_lora.py --model google/gemma-3-1b-it --max-steps 200 \
    --dtype bfloat16             # --dtype float32 on GPUs without bf16 (e.g. T4)
vllm serve google/gemma-3-1b-it --enable-lora --lora-modules e3sm=data/lora --port 8000
export KB_LLM_URL=http://localhost:8000/v1 KB_LLM_MODEL=e3sm
kb eval --answers eval/e3sm_seed.yaml --out answers-1b-lora.jsonl
```

Compare with the same eval against the base model (`KB_LLM_MODEL=google/gemma-3-1b-it`).

## 5. Cluster

Same commands with a larger Gemma, `--epochs 2`, and a batch job. To let other
people test, run `vllm serve` and `kb serve --transport streamable-http` on a
node and reach them through an SSH tunnel or your site's approved service
hosting (e.g. NERSC Spin). Neither has authentication of its own, so do not
expose them directly.
