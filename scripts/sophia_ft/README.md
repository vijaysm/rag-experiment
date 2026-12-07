# Fine-tuning bundle jobs (Sophia)

Copies of the PBS scripts that live in the fine-tuning bundle folder
(`/lus/grand/projects/MOAB_App/vijaysm/ft-bundle-2026-11-19/ft-bundle-2026-11-19`).
Copy them there (or edit `BUNDLE`) and submit from that folder:

| Script | Purpose |
| --- | --- |
| `judge_all.sh` | judge every answer set (and the bundle baseline) with the ALCF judge; `KB_JUDGE_MODEL` picks the judge |
| `judge_answers.py` | copy of the bundle's `tools/judge_answers.py` with retries and `JUDGE_MAX_TOKENS` |
| `sophia_ft.pbs` | `run.sh` stages: pilot, train (LoRA), merge; optional ALCF judge |
| `eval_ft.pbs` | serve base and fine-tune with `finetune/serve_hf.py`, `kb eval --answers`, ALCF judge |
| `alcf_baseline.pbs` | hosted models on the ALCF inference service answer the same questions, then the judge |

The full walkthrough, settings and results: [docs/FINETUNE_SOPHIA.md](../../docs/FINETUNE_SOPHIA.md).
