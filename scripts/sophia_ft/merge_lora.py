"""Merge a LoRA adapter (finetune/train_lora.py output) into its base model.

vLLM then serves the merged weights like any Hugging Face model, which avoids
vLLM's per-architecture LoRA restrictions.

    python tools/merge_lora.py --base google/gemma-3-4b-it --adapter work/lora --out work/merged
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")


def copy_processor_files(base: str, out: str) -> list[str]:
    """Copy the base model's processor configs (local directory or Hugging Face id) into out."""
    copied = []
    for name in PROCESSOR_FILES:
        src = Path(base) / name
        if not Path(base).is_dir():
            try:
                from huggingface_hub import hf_hub_download

                src = Path(hf_hub_download(base, name))
            except Exception:  # the base has no such file
                continue
        if src.is_file():
            shutil.copy(src, Path(out) / name)
            copied.append(name)
    return copied


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model id or path used for training")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Same loader as train_lora.py, so the adapter's module names match.
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=args.dtype, attn_implementation="eager")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
    # Multimodal bases (Gemma 3 4B+, Gemma 4) ship processor configs that vLLM needs to load the
    # model, even for text. AutoProcessor fails without Pillow/torchvision, so copy the files.
    copied = copy_processor_files(args.base, args.out)
    print(f"processor files copied: {', '.join(copied)}" if copied else
          "no processor files in the base model (text-only); none copied")
    print(f"merged model written to {args.out}")


if __name__ == "__main__":
    main()
