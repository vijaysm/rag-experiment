"""Turn the indexed publications into fine-tuning and eval data, license-aware.

Reads `kind='paper'` chunks from the knowledge store (built by `kb papers seed /
enrich / pdfs` and `kb ingest`). Only chunks whose license tier is allowed
(default: "train" = CC BY, CC BY-SA, CC0, public domain) are used. Every record
keeps the citation, DOI, page and license, so any model output can be traced
back to its source.

Outputs (all JSONL unless noted):

  <out>/papers_cpt.jsonl     continued-pretraining text: citation header + page text
  <out>/papers_qa.jsonl      (with --qa) RAFT examples: question, gold page mixed with
                             distractor pages, answer that cites the gold page [n]
  <out>/papers_eval.yaml     (with --qa) held-out questions in `kb eval` format, with
                             expect_paths = the paper's DOI, never used for training
  <out>/papers_manifest.csv  one row per paper used: DOI, license, pages, citation

Question generation (--qa) calls the model chosen by KB_LLM_* (KB_LLM_URL, or KB_LLM_PROVIDER=alcf,
see docs/TESTING.md and docs/ALCF_INFERENCE.md);
KB_LLM_URL=mock exercises the plumbing without a model.

    python finetune/build_paper_corpus.py --db data/kb.sqlite --out data/sft
    KB_LLM_URL=... KB_LLM_MODEL=gemma-3-27b-it \
        python finetune/build_paper_corpus.py --db data/kb.sqlite --out data/sft --qa 3
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

import yaml

SYSTEM = ("You answer questions about E3SM and MOAB using only the numbered context passages, "
          "citing passages like [2]. If the context lacks the answer, say so.")

QGEN_PROMPT = """You write exam questions for scientists who use the E3SM climate model and
its libraries (MOAB, CIME, Kokkos, MPAS, ...). From the passage below, write {n}
question-answer pairs that a model developer or user might actually ask. Each answer
must be fully supported by the passage, 1-3 sentences, and self-contained (name the
model/version/component instead of saying "this paper"). Skip figure/table captions,
references and acknowledgements. Return ONLY a JSON list:
[{{"question": "...", "answer": "..."}}]

Passage (from {citation}, {page}):
{text}"""


def clean_page(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)        # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_backmatter(text: str) -> bool:
    """Reference lists and acknowledgements add noise to pretraining text."""
    head = text[:400].lower()
    refs = len(re.findall(r"\bdoi:|https?://doi\.org/|\(\d{4}\)\.|\d{4}[a-z]?\.\s", text))
    return head.lstrip().startswith(("references", "acknowledg", "bibliography")) or refs > 12


def parse_qa(reply: str) -> list[dict]:
    m = re.search(r"\[.*\]", reply, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [i for i in items if isinstance(i, dict) and i.get("question") and i.get("answer")]


def load_pages(db: sqlite3.Connection, tiers: set[str]):
    rows = db.execute("SELECT path, title, text, url, start_line, meta FROM chunks "
                      "WHERE kind='paper' ORDER BY path, start_line").fetchall()
    for path, title, text, url, page, meta in rows:
        m = json.loads(meta or "{}")
        if m.get("license_tier", "metadata") not in tiers:
            continue
        yield {"doi": m.get("doi") or path, "title": title, "text": clean_page(text), "url": url,
               "page": m.get("page") or m.get("part"),
               "loc": f"p.{m['page']}" if m.get("page") else (f"part {m['part']}" if m.get("part") else ""),
               "citation": m.get("citation", title), "license": m.get("license"),
               "year": m.get("year"), "topics": m.get("topics", [])}


def _holdout_dois(path: Path) -> set[str]:
    out = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            row = json.loads(line)
            if row.get("split") == "eval" and row.get("group"):
                out.add(row["group"].lower())
        else:
            out.add(line.lower())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/kb.sqlite")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--tiers", default="train", help="license tiers to include (train,index)")
    ap.add_argument("--qa", type=int, default=0, help="questions to generate per full-text page")
    ap.add_argument("--max-pages", type=int, default=0, help="cap pages sent to the model (0 = all)")
    ap.add_argument("--eval-frac", type=float, default=0.15,
                    help="fraction of PAPERS whose questions are held out for eval")
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", help="papers to keep out of training: a DOI list, or a JSONL manifest "
                    "whose rows with split=eval name the paper in `group` (build_teacher_set.py)")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    tiers = {t.strip() for t in args.tiers.split(",") if t.strip()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    pages = [p for p in load_pages(db, tiers) if len(p["text"]) >= 300]
    if not pages:
        print(f"no paper chunks with license tier in {sorted(tiers)}; run `kb papers seed/pdfs` "
              "and `kb ingest` first", file=sys.stderr)
        return 1

    # Split by paper, not by page, so held-out questions come from unseen papers.
    dois = sorted({p["doi"] for p in pages})
    rng.shuffle(dois)
    held_out = set(dois[: int(round(len(dois) * args.eval_frac))]) if args.qa else set()
    if args.holdout:
        listed = _holdout_dois(Path(args.holdout))
        held_out |= {d for d in dois if d.lower() in listed}

    n_cpt, written = 0, set()
    with (out / "papers_cpt.jsonl").open("w") as f:
        for p in pages:
            if p["page"] is None or is_backmatter(p["text"]) or p["doi"] in held_out:
                continue
            f.write(json.dumps({"text": f"Source: {p['citation']} ({p['loc']})\n\n{p['text']}",
                                "meta": {k: p[k] for k in ("doi", "page", "license", "url")}}) + "\n")
            n_cpt += 1
            written.add(p["doi"])

    per_paper: dict[str, dict] = {}
    for p in pages:
        e = per_paper.setdefault(p["doi"], {"doi": p["doi"], "license": p["license"], "pages": 0,
                                            "citation": p["citation"], "split": "eval" if p["doi"] in held_out else "train"})
        e["pages"] += p["page"] is not None
    with (out / "papers_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doi", "license", "pages", "split", "citation"])
        w.writeheader()
        w.writerows(per_paper.values())
    no_text = sum(1 for e in per_paper.values() if not e["pages"])
    print(f"wrote {n_cpt} pretraining passages from {len(written)} papers to {out / 'papers_cpt.jsonl'}"
          + (f"; {len(held_out & set(per_paper))} papers held out" if held_out else "")
          + (f"; {no_text} with a citation record only, skipped" if no_text else ""))

    if not args.qa:
        return 0
    from kb_assistant.llm import chat

    body = [p for p in pages if p["page"] is not None and not is_backmatter(p["text"])]
    if args.max_pages:
        body = rng.sample(body, k=min(args.max_pages, len(body)))
    # Distractors come from training papers only: held-out text must not reach training.
    pool = [f"{p['title']} | {p['citation']}\n{p['text'][:2000]}" for p in pages
            if p["doi"] not in held_out]
    n_train = 0
    evals = []
    with (out / "papers_qa.jsonl").open("w") as f:
        for p in body:
            prompt = QGEN_PROMPT.format(n=args.qa, citation=p["citation"], page=p["loc"], text=p["text"][:6000])
            try:
                qas = parse_qa(chat([{"role": "user", "content": prompt}], temperature=0.3))
            except Exception as e:  # keep going on a flaky endpoint
                print(f"qgen failed for {p['doi']} {p['loc']}: {e}", file=sys.stderr)
                continue
            gold = f"{p['title']} | {p['citation']}\n{p['text'][:2000]}"
            for qa in qas:
                if p["doi"] in held_out:
                    evals.append({"id": f"paper-{len(evals) + 1}", "question": qa["question"],
                                  "category": "papers", "expect_paths": [p["doi"]],
                                  "reference_answer": qa["answer"], "source": f"{p['citation']} {p['loc']}"})
                    continue
                others = [x for x in pool if x != gold]
                passages = rng.sample(others, k=min(args.distractors, len(others)))
                pos = rng.randrange(len(passages) + 1)
                passages.insert(pos, gold)
                ctx = "\n\n".join(f"[{i}] {x}" for i, x in enumerate(passages, 1))
                f.write(json.dumps({"messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {qa['question']}"},
                    {"role": "assistant", "content": f"{qa['answer'].rstrip()} [{pos + 1}]"},
                ], "meta": {"kind": "paper", "doi": p["doi"], "page": p["page"], "license": p["license"]}}) + "\n")
                n_train += 1
    (out / "papers_eval.yaml").write_text(
        "# Held-out paper questions (generated; review before treating as gold).\n"
        + yaml.safe_dump(evals, sort_keys=False, allow_unicode=True))
    print(f"wrote {n_train} RAFT examples to {out / 'papers_qa.jsonl'} and "
          f"{len(evals)} held-out eval questions to {out / 'papers_eval.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
