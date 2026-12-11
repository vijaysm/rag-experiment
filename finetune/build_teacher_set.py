"""Teacher-written Q&A -> RAFT fine-tuning examples, license-aware and verifiable.

A strong model (the "teacher", e.g. Claude) writes questions and answers about
passages that may be used for training; this script picks those passages and
turns the teacher's output into examples in the same format as
build_sft_dataset.py, so both files train together.

1. export: passages whose license allows training (paper pages in tier "train",
   and sources the config marks train-tier, e.g. the SIGMA site), split by paper
   so held-out questions come from papers never seen in training:

       python finetune/build_teacher_set.py export --out data/teacher/passages.json

2. The teacher writes, per passage, JSONL lines
       {"id": "P0001", "question": "...", "answer": "...", "evidence": "<verbatim quote>"}
   or {"id": "P0001", "skip": "<reason>"}.

3. assemble: keeps only items whose evidence is a verbatim substring of the
   passage and whose question stands alone, then builds RAFT examples (gold
   passage among distractors from the same license pool, cited by number;
   a fraction with the gold removed teach "not in context"). Eval-split items go
   to a YAML for `kb eval --answers`:

       python finetune/build_teacher_set.py assemble --passages data/teacher/passages.json \\
           --items 'data/teacher/out*.jsonl' --out data/sft/teacher_raft.jsonl \\
           --eval-out eval/teacher_heldout.yaml
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_paper_corpus import clean_page, is_backmatter  # noqa: E402
from build_sft_dataset import SYSTEM  # noqa: E402

NO_ANSWER = "The provided context does not contain this information."
_DEICTIC = re.compile(r"\b(this|the present) (paper|study|article|work)\b|\bthe authors\b|"
                      r"\b(figure|fig\.|table|eq\.|equation)\s*\d", re.IGNORECASE)


# ---- export -------------------------------------------------------------------

def export(db_path: str, seed: int = 7, per_paper: int = 4, eval_frac: float = 0.15,
           min_chars: int = 800, train_sources: tuple[str, ...] = ("sigma-wordpress",),
           domain: str = "moab") -> list[dict]:
    rng = random.Random(seed)
    con = sqlite3.connect(db_path)
    by = collections.defaultdict(list)
    for path, text, url, meta in con.execute(
            "SELECT path, text, url, meta FROM chunks WHERE kind='paper' ORDER BY path, start_line"):
        m = json.loads(meta or "{}")
        if m.get("license_tier") != "train" or not m.get("page"):
            continue
        t = clean_page(text)
        if len(t) < min_chars or is_backmatter(t):
            continue
        g = m.get("doi") or path
        if any(p["text"] == t for p in by[g]):  # same page indexed under two domains
            continue
        by[g].append({"group": g, "kind": "paper", "cite": f"{m.get('citation', path)}, p.{m['page']}",
                      "url": url, "license": m.get("license"), "text": t})
    papers = sorted(by)
    rng.shuffle(papers)
    held = set(papers[: round(len(papers) * eval_frac)])
    sel = []
    for g in papers:
        ps = by[g]
        rng.shuffle(ps)
        sel += ps[:per_paper]
    marks = ",".join("?" * len(train_sources))
    for path, title, text, url, meta in con.execute(
            f"SELECT path, title, text, url, meta FROM chunks WHERE source IN ({marks}) AND domain=? "
            "ORDER BY path, start_line", [*train_sources, domain]):
        m = json.loads(meta or "{}")
        if len(text) < 400 or m.get("license_tier") != "train":
            continue
        sel.append({"group": f"{m.get('post_type', 'page')}:{path}", "kind": "site",
                    "cite": m.get("citation", title), "url": url, "license": m.get("license"), "text": text})
    for i, p in enumerate(sel):
        p["id"], p["split"] = f"P{i:04d}", "eval" if p["group"] in held else "train"
    return sel


def from_manifest(db_path: str, manifest_path: str) -> list[dict]:
    """The passages the teacher answered, rebuilt exactly from the tracked manifest.

    `export` samples pages and numbers them in order, so its ids depend on what the index
    holds when it runs; the teacher items were also re-anchored to page pieces (P0045-1).
    The manifest keeps each passage's id, split, citation and text_sha256 (not the text,
    whose licence may forbid redistribution), so the text is found again by hash among the
    index's chunks, raw or as clean_page() shows them. Raises if any passage is missing."""
    import hashlib

    def sha(t: str) -> str:
        return hashlib.sha256(t.encode()).hexdigest()

    man = [json.loads(ln) for ln in Path(manifest_path).read_text().splitlines() if ln.strip()]
    want = {m["text_sha256"] for m in man}
    found: dict[str, str] = {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    for (text,) in con.execute("SELECT text FROM chunks WHERE kind IN ('paper', 'doc', 'wiki')"):
        for t in (text, clean_page(text)):
            h = sha(t)
            if h in want and h not in found:
                found[h] = t
    missing = [m["id"] for m in man if m["text_sha256"] not in found]
    if missing:
        raise SystemExit(f"{len(missing)} manifest passages not in {db_path}: {missing[:8]}")
    keys = ("id", "group", "kind", "cite", "url", "license", "split")
    return [{**{k: m.get(k) for k in keys}, "text": found[m["text_sha256"]]} for m in man]


# ---- assemble -----------------------------------------------------------------

def validate(items: list[dict], passages: dict) -> tuple[list[dict], dict]:
    kept, rejected, seen = [], collections.Counter(), set()
    for it in items:
        if "skip" in it:
            rejected["skip"] += 1
        elif it.get("id") not in passages:
            rejected["unknown_id"] += 1
        elif not (it.get("question") and it.get("answer") and it.get("evidence")):
            rejected["incomplete"] += 1
        elif _DEICTIC.search(it["question"]):
            rejected["deictic"] += 1
        elif it["evidence"] not in passages[it["id"]]["text"]:
            rejected["evidence"] += 1
        elif it["question"].strip().lower() in seen:
            rejected["duplicate"] += 1
        else:
            seen.add(it["question"].strip().lower())
            kept.append(it)
    return kept, dict(rejected)


def assemble(kept: list[dict], passages: dict, distractors: int = 3, p_no_gold: float = 0.1,
             seed: int = 0, max_context_chars: int = 12000) -> tuple[list[dict], list[dict]]:
    """max_context_chars (~3.4k tokens) keeps examples under the trainer's --max-length,
    which would otherwise drop them: the longest distractors go first, the gold stays."""
    rng = random.Random(seed)
    pool = sorted((p for p in passages.values() if p["split"] == "train"), key=lambda p: p["id"])
    train, evals = [], []
    for n, it in enumerate(kept):
        gold = passages[it["id"]]
        if gold["split"] == "eval":
            evals.append({"id": f"teacher-{n:04d}", "question": it["question"], "category": gold["kind"],
                          "expect_paths": [gold["group"]] if gold["kind"] == "paper" else [],
                          "reference_answer": it["answer"], "evidence": it["evidence"]})
            continue
        others = [p for p in pool if p["group"] != gold["group"]]
        ctx = [p["text"] for p in rng.sample(others, k=min(distractors, len(others)))]
        while len(ctx) > 1 and len(gold["text"]) + sum(len(t) for t in ctx) > max_context_chars:
            ctx.remove(max(ctx, key=len))
        drop = rng.random() < p_no_gold
        if not drop:
            pos = rng.randrange(len(ctx) + 1)
            ctx.insert(pos, gold["text"])
        blocks = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(ctx, 1))
        train.append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{blocks}\n\nQuestion: {it['question']}"},
            {"role": "assistant", "content": NO_ANSWER if drop else f"{it['answer']} [{pos + 1}]"},
        ], "meta": {"kind": f"teacher-{gold['kind']}", "passage": gold["id"], "source": gold["cite"],
                    "url": gold["url"], "license": gold["license"], "evidence": it["evidence"]}})
    return train, evals


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--db", default="data/kb.sqlite")
    ex.add_argument("--out", default="data/teacher/passages.json")
    ex.add_argument("--seed", type=int, default=7)
    ex.add_argument("--manifest", help="rebuild the passages listed in this manifest (e.g. "
                    "data/teacher/passages_manifest.jsonl) instead of sampling new ones")
    asm = sub.add_parser("assemble")
    asm.add_argument("--passages", default="data/teacher/passages.json")
    asm.add_argument("--items", default="data/teacher/out*.jsonl", help="glob of teacher JSONL files")
    asm.add_argument("--out", default="data/sft/teacher_raft.jsonl")
    asm.add_argument("--eval-out", default="eval/teacher_heldout.yaml")
    asm.add_argument("--distractors", type=int, default=3)
    asm.add_argument("--p-no-gold", type=float, default=0.1)
    asm.add_argument("--seed", type=int, default=0)
    asm.add_argument("--max-context-chars", type=int, default=12000)
    args = ap.parse_args(argv)

    if args.cmd == "export":
        sel = from_manifest(args.db, args.manifest) if args.manifest else export(args.db, seed=args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({p["id"]: p for p in sel}, indent=0))
        print(f"{len(sel)} passages -> {args.out}: "
              f"{dict(collections.Counter((p['kind'], p['split']) for p in sel))}")
        return 0

    import yaml

    passages = json.loads(Path(args.passages).read_text())
    items = [json.loads(ln) for f in sorted(glob.glob(args.items))
             for ln in Path(f).read_text().splitlines() if ln.strip()]
    kept, rejected = validate(items, passages)
    train, evals = assemble(kept, passages, args.distractors, args.p_no_gold, args.seed,
                            args.max_context_chars)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(e) + "\n" for e in train))
    Path(args.eval_out).write_text(yaml.safe_dump(evals, sort_keys=False, allow_unicode=True, width=100))
    print(f"{len(items)} teacher lines: kept {len(kept)}, rejected {rejected}")
    print(f"wrote {len(train)} training examples -> {args.out}; {len(evals)} held-out questions -> {args.eval_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
