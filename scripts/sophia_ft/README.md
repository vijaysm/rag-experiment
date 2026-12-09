# Fine-tuning bundle jobs (Sophia)

Copies of the PBS scripts that live in the fine-tuning bundle folder
(`/lus/grand/projects/MOAB_App/vijaysm/ft-bundle-2026-11-19/ft-bundle-2026-11-19`).
Copy them there (or edit `BUNDLE`) and submit from that folder:

| Script | Purpose |
| --- | --- |
| `judge_all.sh` | judge every answer set (and the bundle baseline) with the ALCF judge; `KB_JUDGE_MODEL` picks the judge |
| `judge_answers.py` | copy of the bundle's `tools/judge_answers.py` with retries and `JUDGE_MAX_TOKENS` |
| `merge_lora.py` | copy of the bundle's `tools/merge_lora.py`; copies the base model's processor configs, which vLLM needs for Gemma 4 |
| `sophia_ft.pbs` | `run.sh` stages: pilot, train (LoRA), merge; optional ALCF judge |
| `eval_ft.pbs` | serve base and fine-tune with `finetune/serve_hf.py`, `kb eval --answers`, ALCF judge |
| `ask_ft.pbs` | ask the fine-tune (or base) your own questions from a text file, answers to `work/ask-<tag>.md` |
| `vllm_server.sh` | serve the fine-tune with vLLM on a compute node (interactive or batch); key-protected, writes `~/.config/kb/vllm-<name>.env`; `--status`, `--stop` |
| `kb_chat.sh` | client from any node: `kb chat` (or `ask "..."`) against that server, with proxy bypass and checks |
| `vllm_serve.pbs` | batch job that runs `vllm_server.sh --foreground` |
| `alcf_baseline.pbs` | hosted models on the ALCF inference service answer the same questions, then the judge |

The full walkthrough, settings and results: [docs/FINETUNE_SOPHIA.md](../../docs/FINETUNE_SOPHIA.md).
