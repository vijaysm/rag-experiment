"""Build a retrieval-aware fine-tuning set (RAFT style) from the knowledge store.

Each example gives the model the gold passage mixed with distractor passages and
an answer that cites the gold passage by number. Training on this teaches an
open-weight model (e.g. Gemma) E3SM vocabulary AND the habit of answering from
context with citations, which is what the MCP/RAG setup needs at inference time.

The answers here are generated from parsed CIME XML, so they are correct by
construction. Add human-written Q&A (from Slack threads, tutorials, papers) to
the same JSONL format for the parts XML cannot cover.

    python finetune/build_sft_dataset.py --db data/kb.sqlite --out data/sft/e3sm_facts.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from pathlib import Path

SYSTEM = ("You answer questions about E3SM and MOAB using only the numbered context passages, "
          "citing passages like [2]. If the context lacks the answer, say so.")


def templates(kind: str, key: str, d: dict):
    """Yield (question, answer-without-citation) pairs for one fact."""
    if kind == "compset":
        yield f"What is the long name of the {key} compset?", f"The {key} compset's long name is `{d['lname']}`."
        # Paraphrase variant
        yield f"Give the long name for compset {key}.", f"`{key}` expands to `{d['lname']}`."
    elif kind == "grid":
        g = d["grids"]
        comps = ", ".join(f"{k}: `{v}`" for k, v in g.items() if v and v != "null")
        yield f"Which component grids does the {key} grid alias use?", f"The {key} alias uses {comps}."
        if g.get("ocnice") and g["ocnice"] != "null":
            yield (f"What ocean/sea-ice mesh is used in {key}?",
                   f"{key} uses the `{g['ocnice']}` ocean/sea-ice mesh.")
    elif kind == "machine":
        if d.get("MAX_MPITASKS_PER_NODE"):
            yield (f"What is the maximum number of MPI tasks per node on {key}?",
                   f"On {key}, MAX_MPITASKS_PER_NODE is {d['MAX_MPITASKS_PER_NODE']}.")
        if d.get("DIN_LOC_ROOT"):
            yield (f"Where is the E3SM input data directory on {key}?",
                   f"On {key}, DIN_LOC_ROOT is `{d['DIN_LOC_ROOT']}`.")
        if d.get("COMPILERS"):
            yield (f"Which compilers are supported for E3SM on {key}?",
                   f"The compilers configured for {key} are {d['COMPILERS'].replace(',', ', ')}.")
        if d.get("BATCH_SYSTEM"):
            yield (f"What batch system does {key} use?", f"{key} uses {d['BATCH_SYSTEM']} as batch system.")
    elif kind == "tool":
        documented = [o for o in d.get("options", []) if o.get("help") and o.get("flag", "").startswith("-")]
        for o in documented[:3]:
            yield (f"What does the `{o['flag']}` option of {key} do?",
                   f"`{key} {o['flag']}` ({o.get('type') or 'flag'}): {o['help']}")
        if d.get("description"):
            yield f"What is the {key} tool for?", f"`{key}`: {d['description']}"
    elif kind == "imoab_function" and d.get("brief"):
        ops = f" It is a {d['operations'].lower()} operation." if d.get("operations") else ""
        yield f"What does `{key}` do?", f"`{key}`: {d['brief']}{ops}"
    elif kind == "namelist" and len(d.get("desc", "")) > 30:
        comp = d.get("component", "").upper()
        yield (f"What does the {comp} namelist variable `{key}` do?",
               f"`{key}` ({d.get('type')}, namelist group `{d.get('group')}`): {d['desc']}")


# Passages that may appear in training prompts: public, and not paper or wiki text, whose
# licenses or access (internal Confluence is acl_group e3sm-internal) do not allow training.
TRAIN_KINDS = ("doc", "config", "code")
_TRAINABLE = f"c.kind IN {TRAIN_KINDS} AND c.acl_group = 'public'"


def _hard_negatives(db: sqlite3.Connection, query: str, gold_path: str, gold_line: int, k: int = 10) -> list[str]:
    """Try to get BM25 hard negatives via FTS5; fallback to random."""
    try:
        from kb_assistant.store import fts_query
        q = fts_query(query)
        if q:
            rows = db.execute(
                "SELECT c.title || char(10) || substr(c.text,1,1500) FROM chunks_fts "
                "JOIN chunks c ON c.id=chunks_fts.chunk_id "
                f"WHERE chunks_fts MATCH ? AND {_TRAINABLE} AND NOT (c.path=? AND c.start_line=?) "
                "ORDER BY rank LIMIT ?", (q, gold_path, gold_line, k)).fetchall()
            if rows:
                return [r[0] for r in rows]
    except Exception:
        pass
    return []


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/kb.sqlite")
    ap.add_argument("--out", default="data/sft/e3sm_facts.jsonl")
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--p-no-gold", type=float, default=0.1,
                    help="fraction of examples with the gold passage removed (teaches 'I don't know')")
    ap.add_argument("--hard-negatives", action="store_true",
                    help="use BM25 hard negatives instead of random distractors")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    db = sqlite3.connect(args.db)
    facts = db.execute("SELECT kind, key, path, line, data FROM facts").fetchall()
    fact_text = {(p, ln): t for p, ln, t in db.execute(
        "SELECT path, start_line, text FROM chunks WHERE kind='fact'")}
    # Distractors: a seeded sample (SQL random() would ignore --seed and change the set each run).
    ids = [r[0] for r in db.execute(
        f"SELECT c.rowid FROM chunks c WHERE {_TRAINABLE} ORDER BY c.rowid")]
    ids = rng.sample(ids, k=min(5000, len(ids)))
    pool = []
    for i in range(0, len(ids), 500):
        part = ids[i : i + 500]
        rows = dict(db.execute(
            "SELECT rowid, title || char(10) || substr(text, 1, 1500) FROM chunks "
            f"WHERE rowid IN ({','.join('?' * len(part))})", part).fetchall())
        pool += [rows[r] for r in part]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as f:
        for kind, key, path, line, data in facts:
            gold = fact_text.get((path, line))
            if not gold:
                continue
            for q, a in templates(kind, key, json.loads(data)):
                if args.hard_negatives:
                    passages = _hard_negatives(db, q, path, line, k=args.distractors * 2)
                    if len(passages) < args.distractors:
                        # pad with random
                        need = args.distractors - len(passages)
                        passages += rng.sample(pool, k=min(need, len(pool)))
                    else:
                        passages = rng.sample(passages, k=args.distractors)
                else:
                    passages = rng.sample(pool, k=min(args.distractors, len(pool)))
                drop_gold = rng.random() < args.p_no_gold
                if not drop_gold:
                    gold_pos = rng.randrange(len(passages) + 1)
                    passages.insert(gold_pos, gold)
                ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
                answer = ("The provided context does not contain this information."
                          if drop_gold else f"{a} [{gold_pos + 1}]")
                f.write(json.dumps({"messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"},
                    {"role": "assistant", "content": answer},
                ], "meta": {"kind": kind, "key": key, "source": f"{path}#L{line}"}}) + "\n")
                n += 1
    print(f"wrote {n} examples to {out} (hard_negatives={args.hard_negatives})")


if __name__ == "__main__":
    main()
