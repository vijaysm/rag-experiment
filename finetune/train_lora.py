"""LoRA fine-tuning on the RAFT-style JSONL from build_sft_dataset.py.

Loss is computed only on the assistant answer (prompt-completion format), so the
model learns to answer from the supplied passages and cite them, not to
reproduce the passages.

Three ways to run it, from cheapest to real:

  # 1. Smoke test, CPU, no downloads: tiny random model + tokenizer built from
  #    the data. Checks data formatting, masking, LoRA wiring, save/load.
  python finetune/train_lora.py --smoke --data data/sft/e3sm_facts.jsonl

  # 2. Small real run on a free/cheap single GPU (Colab T4, a laptop GPU, one
  #    cluster node in a debug queue) with a small Gemma:
  python finetune/train_lora.py --model google/gemma-3-1b-it --max-steps 200

  # 3. Full run on a GPU node:
  python finetune/train_lora.py --model google/gemma-3-12b-it --epochs 2 --dtype bfloat16

Use --dtype float32 for a 1B model on GPUs without bfloat16 (e.g. a Colab T4).

Gemma weights are gated on Hugging Face: accept the license on the model page
and `huggingface-cli login` (or set HF_TOKEN) on the machine that trains.

Needs: pip install -e '.[train]'
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_examples(path: str, limit: int | None, seed: int) -> list[dict]:
    rows = [json.loads(ln) for ln in open(path) if ln.strip()]
    random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[:limit]
    # Conversational prompt-completion: loss only on the completion (the answer).
    return [{"prompt": r["messages"][:-1], "completion": r["messages"][-1:]} for r in rows]


LORA_TARGETS = (r"^(?!.*(vision|audio|multi_modal|embed_vision|embed_audio)).*"
                r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")


def drop_overlong(rows: list[dict], tokenizer, max_length: int) -> list[dict]:
    """Drop examples longer than max_length tokens, and say how many.

    The answer sits at the end of each example, so truncation would cut exactly
    the tokens the loss is computed on; the trainer then silently drops those
    examples (or trains on nothing). Better to know and fix the data or length."""
    kept = []
    for r in rows:
        text = tokenizer.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
        if len(tokenizer(text, add_special_tokens=False)["input_ids"]) <= max_length:
            kept.append(r)
    dropped = len(rows) - len(kept)
    print(f"{len(kept)}/{len(rows)} examples fit in {max_length} tokens; dropped {dropped}")
    if not kept:
        raise SystemExit("no example fits: raise --max-length or build shorter contexts "
                         "(build_sft_dataset.py --distractors)")
    return kept


SMOKE_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def smoke_model(rows: list[dict]):
    """A ~1M-parameter Llama-architecture model and a BPE tokenizer trained on the
    data itself, so the full training path runs on CPU with no downloads."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    specials = ["<pad>", "<s>", "</s>", "<unk>"]
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    texts = (m["content"] for r in rows for m in r["prompt"] + r["completion"])
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=2000, special_tokens=specials))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", bos_token="<s>",
                                        eos_token="</s>", unk_token="<unk>")
    tokenizer.chat_template = SMOKE_TEMPLATE
    cfg = LlamaConfig(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                      max_position_embeddings=2048, pad_token_id=tokenizer.pad_token_id,
                      bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id)
    return LlamaForCausalLM(cfg), tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft/e3sm_facts.jsonl")
    ap.add_argument("--model", default="google/gemma-3-1b-it")
    ap.add_argument("--out", default="data/lora")
    ap.add_argument("--smoke", action="store_true", help="tiny random model on CPU, no downloads")
    ap.add_argument("--limit", type=int, help="use at most this many examples")
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float32"],
                    help="weights/compute dtype; bfloat16 needs an Ampere-or-newer GPU")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    rows = load_examples(args.data, args.limit or (64 if args.smoke else None), args.seed)

    if args.smoke:
        model, tokenizer = smoke_model(rows)
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        # Enough steps at a high rate that a falling loss shows gradients reach the adapters.
        args.max_steps = args.max_steps if args.max_steps > 0 else 40
        args.lr, args.batch, args.grad_accum = 5e-3, 2, 1
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=args.dtype, attn_implementation="eager")
        # Text layers only: multimodal checkpoints (Gemma 3, Gemma 4) also have vision/audio towers
        # with the same layer names, and Gemma 4 wraps those in layers PEFT cannot adapt.
        target_modules = LORA_TARGETS

    rows = drop_overlong(rows, tokenizer, args.max_length)
    n_eval = max(1, int(len(rows) * args.eval_frac))
    train, held_out = Dataset.from_list(rows[n_eval:]), Dataset.from_list(rows[:n_eval])

    peft_config = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                             target_modules=target_modules, task_type="CAUSAL_LM")
    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        completion_only_loss=True,
        bf16=args.dtype == "bfloat16",
        logging_steps=1 if args.smoke else 10,
        eval_strategy="steps",
        eval_steps=10 if args.smoke else 100,
        save_strategy="no" if args.smoke else "steps",
        save_steps=200,
        report_to="none",
        seed=args.seed,
        # Recompute activations in the backward pass: fits 4096-token examples of 4-8B models on one GPU.
        gradient_checkpointing=not args.smoke,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=held_out,
                         processing_class=tokenizer, peft_config=peft_config)
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    metrics = trainer.evaluate()
    print(json.dumps({"train_examples": len(train), "eval_examples": len(held_out), **metrics}, indent=2))
    print(f"LoRA adapter saved to {Path(args.out).resolve()}")

    if args.smoke:
        # Reload the saved adapter onto the base model and generate, as serving would.
        from peft import PeftModel

        reloaded = PeftModel.from_pretrained(trainer.model.unload(), args.out)
        prompt = tokenizer.apply_chat_template(held_out[0]["prompt"], tokenize=False,
                                               add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        out = reloaded.generate(**ids, max_new_tokens=8, do_sample=False)
        print(f"reloaded adapter generates {out.shape[1] - ids['input_ids'].shape[1]} tokens: OK")


if __name__ == "__main__":
    main()
