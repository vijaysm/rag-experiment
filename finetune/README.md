# Fine-tuning

No training code is here yet. The training data exists: `kb sft-data` writes
chat-format examples with tool calls (see "Fine-tuning data" in the top-level
`README.md`), from the indexed facts and from agent traces. The eval questions
in `eval/` are held out.

Raw material for trace examples: `kb ask QUESTION --trace FILE` writes one JSON
line per prompt, model turn (text and tool calls) and tool result, and
`kb eval-answers QUESTIONS --trace-dir DIR` writes one such file per question.
