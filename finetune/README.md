# Fine-tuning an open-weight model for E3SM

Fine-tuning and retrieval do different jobs, so use both:

* **Fine-tuning** teaches vocabulary (compset and grid naming, CIME commands,
  machine names), answer style, and the habit of grounding answers in supplied
  context and citing it.
* **Retrieval (this repo's MCP server)** supplies the current facts at question
  time, so answers track new E3SM releases without retraining and can cite their
  sources.

On ALCF Sophia, follow [docs/FINETUNE_SOPHIA.md](../docs/FINETUNE_SOPHIA.md):
Gemma 4 E4B (`google/gemma-4-E4B-it`) LoRA with the fine-tuning bundle, evaluated
against its base with `serve_hf.py` and judged on the ALCF inference service.
It is then served with vLLM for conversations (`scripts/sophia_ft/vllm_server.sh`,
`kb_chat.sh`). When serving a merged multimodal checkpoint with vLLM, the base
model's `processor_config.json` must be in the merged directory;
`scripts/sophia_ft/merge_lora.py` copies it.
`train_lora.py` puts LoRA on the language model only (`LORA_TARGETS`), so
multimodal checkpoints (Gemma 3, Gemma 4) train without touching their vision or
audio towers, and uses gradient checkpointing.

## Recommended recipe

1. **Start without fine-tuning.** Serve the base instruction-tuned model with
   vLLM, connect it to the MCP tools, and measure on the eval set. This is the
   baseline every fine-tune must beat.
2. **Build the training set** in the chat-JSONL format used by
   `build_sft_dataset.py` (`{"messages": [...]}`):
   * `build_sft_dataset.py` gives a few thousand RAFT-style examples from CIME
     XML facts. They are correct by construction, include distractor passages,
     and about 10% have no gold passage, which teaches the model to say "not in
     context".
   * Add human-curated Q&A: resolved Slack help threads, GitHub issues with
     accepted fixes, tutorial walkthroughs, and questions written from your
     manuscripts. Keep the retrieved context in the prompt the same way.
   * `build_paper_corpus.py` uses the publication corpus. Only papers whose
     license tier is allowed (default `train`: CC BY / CC BY-SA / CC0 / public
     domain) are used; every record carries its citation, DOI and license.
     It writes `papers_cpt.jsonl` (citation-headed full text for continued
     pre-training) and `papers_manifest.csv`; with `--qa N` and `KB_LLM_URL` set
     it asks a model for N questions per page, builds RAFT examples
     (`papers_qa.jsonl`) and holds out whole papers as `papers_eval.yaml`
     (split by paper, so eval questions come from papers never trained on).
     ```bash
     python finetune/build_paper_corpus.py --db data/kb.sqlite --out data/sft
     KB_LLM_URL=... KB_LLM_MODEL=... python finetune/build_paper_corpus.py --qa 3 --max-pages 400
     ```
     Review generated questions before treating them as gold.
   * Hold out the eval questions. Never train on them.
3. **Smoke-test, then train.** `python finetune/train_lora.py --smoke` runs the
   whole training path on CPU in about a minute (see `docs/TESTING.md`). Then
   **LoRA / QLoRA** with `finetune/train_lora.py` on a single GPU node (e.g. an A100/H100 node at ALCF or
   NERSC) with Hugging Face TRL `SFTTrainer`, Unsloth, or torchtune. Typical
   starting point: rank 16, alpha 32, lr 1e-4 to 2e-4, 2 to 3 epochs, max
   sequence length large enough for 4 to 8 passages.
4. **Evaluate** with `kb eval` for retrieval and an answer-level eval
   (correctness and citation accuracy against reference answers) for the model.
   Compare base and fine-tuned on the same retrieved contexts.
5. **Serve** the merged model or the LoRA adapter with vLLM
   (`--enable-lora`), or for evals without vLLM with `serve_hf.py`
   (`python finetune/serve_hf.py --model work/merged --name ft`), and point `KB_LLM_URL` at it (`kb ask --mode rag`,
   `kb eval --answers`).

## Tool-calling data for the MOAB agent

`kb sft-data` writes a second kind of example: chat messages with tool calls,
templated from the MOAB facts in the index and converted from agent traces (see
"Fine-tuning data" in the top-level `README.md`). The questions in
`eval/moab_seed.yaml` are held out. Raw material for trace examples:
`kb ask QUESTION --trace FILE` writes one JSON line per prompt, model turn (text
and tool calls) and tool result, and `kb eval-answers QUESTIONS --trace-dir DIR`
writes one such file per question. `train_lora.py` trains on plain chat
messages; tool-call examples need a chat template that renders tool calls.

Continued pre-training on raw manuscripts is possible but rarely worth it at
this scale; putting the manuscripts in the index usually gives more for less.
`papers_cpt.jsonl` is there if you want to try it (about 1,000 pages from ~40
CC BY papers in the first build).
