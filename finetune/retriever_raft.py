"""RAFT examples whose contexts come from the serving retriever, in the serving prompt.

Rounds 1 and 2 trained on contexts that serving never produces: the gold passage among three
random distractors (or BM25 neighbours of a fact), under a short system prompt and bare
"[n] text" blocks. At serving time (`kb eval --answers`, `kb ask`, `kb chat`) the model sees
the top 8 hybrid hits for the question, rendered by llm.render_messages: the full system
prompt and "[n] title | citation" blocks. This script re-renders existing RAFT examples
(facts, round 1 teacher, Confluence teacher; any file in that format) through that path:

1. Retrieve with the question exactly as serving does: Store.search, k=8, public passages,
   the configured embedder (bge-m3 when the index has vectors), all domains.
2. Find the gold by its evidence string (the teacher's verbatim quote; for facts, the
   longest backticked value in the answer that the gold block contains), not by passage id.
   If a retrieved hit holds it, the gold keeps its retrieved rank ("retrieved"). Otherwise
   the index chunk that holds it is inserted at a random rank in place of the last hit
   ("inserted"); if no public chunk holds it, the old gold block is inserted as a synthetic
   passage with the same header format ("synthetic").
3. Every hit that holds the evidence is a gold; the answer cites the first one. With
   probability --p-no-gold all of them are removed (the next hits fill in) and the answer
   becomes the "not in context" reply.
4. Passages from held-out sources never appear: --exclude-heldout takes eval YAML files and
   drops every hit whose path is one of their expect_paths (the held-out papers).

    python finetune/retriever_raft.py --db $R2/kb-r2.sqlite \\
        --examples $R2/sft/facts.jsonl $R2/sft/teacher_raft.jsonl $R3/sft/confluence_raft.jsonl \\
        --exclude-heldout eval/teacher_heldout.yaml $R3/sft/confluence_passages.json \\
        --out $R3/sft/retriever_raft.jsonl

Run from the repository root (domain descriptions come from config/domains, as for `kb`).
Set KB_EMBED_MODEL=BAAI/bge-m3, HF_HOME to the model cache and HF_HUB_OFFLINE=1 to match
serving on an index with vectors.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_assistant.chunking import Chunk  # noqa: E402
from kb_assistant.config import load_domain  # noqa: E402
from kb_assistant.llm import render_messages  # noqa: E402
from kb_assistant.store import Hit, Store  # noqa: E402

NO_ANSWER = "The provided context does not contain this information."
_BLOCK = re.compile(r"^\[(\d+)\] ", re.M)
_WS = re.compile(r"\s+")


def _norm(t: str) -> str:
    return _WS.sub(" ", t).strip()


def holds(text: str, evidence: str) -> bool:
    """Evidence in a passage, ignoring whitespace (page text is re-wrapped between the
    teacher's copy and the index's chunks)."""
    return evidence in text or _norm(evidence) in _norm(text)
_TRAILING_CITE = re.compile(r"\s*\[(\d+)\]\s*$")


def parse_example(ex: dict) -> dict | None:
    """Question, answer (without its trailing citation), the cited gold block and the
    evidence string of an old-format RAFT example; None for "not in context" examples,
    whose gold is unknown (no-gold variants are made afresh)."""
    msgs = ex["messages"]
    user = next(m["content"] for m in msgs if m["role"] == "user")
    reply = msgs[-1]["content"]
    m = _TRAILING_CITE.search(reply)
    if reply.strip() == NO_ANSWER or not m:
        return None
    ctx, _, question = user.rpartition("\n\nQuestion: ")
    ctx = ctx.removeprefix("Context:\n")
    starts = [(int(b.group(1)), b.start(), b.end()) for b in _BLOCK.finditer(ctx)]
    blocks = {n: ctx[e:(starts[i + 1][1] if i + 1 < len(starts) else len(ctx))].strip()
              for i, (n, _, e) in enumerate(starts)}
    gold = blocks.get(int(m.group(1)))
    if not gold:
        return None
    answer = reply[: m.start()].rstrip()
    meta = ex.get("meta", {})
    evidence = meta.get("evidence") or _fact_evidence(answer, gold)
    if not evidence:
        return None
    return {"question": question.strip(), "answer": answer, "gold_block": gold,
            "evidence": evidence, "meta": meta}


def _fact_evidence(answer: str, gold: str) -> str | None:
    """The longest backticked value in a fact answer that the gold block contains."""
    # Code spans are the odd pieces between backticks (a regex can pair the wrong ticks).
    spans = sorted({p for p in answer.split("`")[1::2] if len(p) >= 3}, key=len, reverse=True)
    return next((s for s in spans if s in gold), None)


def _synthetic_hit(item: dict) -> Hit:
    """The old gold block as a passage. Fact blocks start with a header line (path: title),
    teacher blocks are bare text; both get the serving header format."""
    block, meta = item["gold_block"], item["meta"]
    first, _, rest = block.partition("\n")
    if meta.get("kind", "").startswith("teacher") or not rest:
        title, text = (meta.get("source") or "passage").split(", p.")[0][:120], block
    else:
        title, text = first, rest
    c = Chunk(domain="", source="teacher", kind="doc", path=meta.get("url") or meta.get("source", ""),
              title=title, text=text, url=meta.get("url", ""),
              meta={"citation": meta.get("source")} if meta.get("source") else {})
    return Hit(c, 0.0)


class Builder:
    def __init__(self, store: Store, domain_desc: str, k: int = 8, embedder=None,
                 acl_groups: list[str] | None = None, exclude_paths: set[str] | None = None,
                 p_no_gold: float = 0.1, seed: int = 0):
        self.seed = seed
        self.store, self.desc, self.k, self.embedder = store, domain_desc, k, embedder
        self.acl = acl_groups or ["public"]
        self.exclude = exclude_paths or set()
        self.p_no_gold = p_no_gold

    def _search(self, q: str, k: int) -> list[Hit]:
        hits = self.store.search(q, k=k, embedder=self.embedder, acl_groups=self.acl)
        return [h for h in hits if h.chunk.path not in self.exclude]

    def _find_gold(self, evidence: str) -> Hit | None:
        """A public index chunk holding the evidence (BM25 on the evidence, then a substring check)."""
        for h in self.store.search_bm25(evidence[:300], k=30, acl_groups=self.acl):
            if holds(h.chunk.text, evidence) and h.chunk.path not in self.exclude:
                return h
        return None

    def build(self, item: dict, index: int = 0) -> dict:
        """index seeds this example's choices, so output does not depend on worker count."""
        ev, k = item["evidence"], self.k
        rng = random.Random(f"{self.seed}:{index}")
        hits = self._search(item["question"], k + 6)
        drop = rng.random() < self.p_no_gold
        if drop:
            ctx = [h for h in hits if not holds(h.chunk.text, ev)][:k]
            how = "no_gold"
        else:
            ctx = hits[:k]
            if any(holds(h.chunk.text, ev) for h in ctx):
                how = "retrieved"
            else:
                gold = self._find_gold(ev)
                how = "inserted" if gold else "synthetic"
                gold = gold or _synthetic_hit(item)
                ctx = ctx[: k - 1]
                ctx.insert(rng.randrange(len(ctx) + 1), gold)
        msgs = render_messages(item["question"], ctx, self.desc)
        if drop:
            reply = NO_ANSWER
        else:
            pos = next(i for i, h in enumerate(ctx, 1) if holds(h.chunk.text, ev))
            reply = f"{item['answer']} [{pos}]"
        meta = {**item["meta"], "context": how, "context_chars": sum(len(m["content"]) for m in msgs)}
        return {"messages": msgs + [{"role": "assistant", "content": reply}], "meta": meta}


def heldout_paths(paths: list[str]) -> set[str]:
    """Index paths of held-out sources: expect_paths of eval YAMLs (the held-out papers),
    and the eval-split pages of a passages JSON (Confluence pages are DOC/<id>.md in the index)."""
    import yaml

    out: set[str] = set()
    for p in paths:
        if p.endswith(".json"):
            for x in json.loads(Path(p).read_text()).values():
                if x.get("split") != "eval":
                    continue
                if x.get("kind") == "confluence":
                    out.add(f"{x['space']}/{x['group'].split(':', 1)[1]}.md")
                else:
                    out.add(x["group"])
            continue
        for q in yaml.safe_load(Path(p).read_text()) or []:
            out.update(q.get("expect_paths") or [])
    return out


_WORKER: Builder | None = None


def _init_worker(db: str, desc: str, k: int, acl: list[str], exclude: set[str], p_no_gold: float, seed: int):
    """Each worker process opens its own index connection and embedder."""
    global _WORKER
    from kb_assistant.embeddings import embedder_from_env

    _WORKER = Builder(Store(db), desc, k=k, embedder=embedder_from_env(), acl_groups=acl,
                      exclude_paths=exclude, p_no_gold=p_no_gold, seed=seed)


def _build_one(job: tuple[int, dict]) -> dict:
    index, item = job
    return _WORKER.build(item, index)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--examples", nargs="+", required=True, help="old-format RAFT JSONL files")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--exclude-heldout", nargs="*", default=[],
                    help="eval YAMLs (expect_paths) and passages JSONs (eval-split pages) never shown")
    ap.add_argument("--domains", default="config/domains", help="domain YAMLs (descriptions, as `kb` uses)")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--p-no-gold", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="processes (each loads the embedder)")
    ap.add_argument("--limit", type=int, help="first N usable examples per file (for a quick look)")
    args = ap.parse_args(argv)

    domains = [load_domain(p) for p in sorted(Path(args.domains).glob("*.yaml"))]
    desc = " ".join(d.description for d in domains)
    acl = [g for g in os.environ.get("KB_ACL_GROUPS", "public").split(",") if g]
    init = (args.db, desc, args.k, acl, heldout_paths(args.exclude_heldout), args.p_no_gold, args.seed)

    jobs, skipped = [], collections.Counter()
    for f in args.examples:
        n = 0
        for line in open(f):
            item = parse_example(json.loads(line))
            if item is None:
                skipped[Path(f).name] += 1
                continue
            jobs.append((len(jobs), item))
            n += 1
            if args.limit and n >= args.limit:
                break

    if args.workers > 1:
        import multiprocessing as mp

        # A worker that fails in its initializer is replaced by the pool forever: check here.
        _init_worker(*init)

        pool = mp.get_context("spawn").Pool(args.workers, _init_worker, init)
        results = pool.imap(_build_one, jobs, chunksize=8)
    else:
        _init_worker(*init)
        pool, results = None, map(_build_one, jobs)

    st, sizes = collections.Counter(), []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for n, ex in enumerate(results, 1):
            m = ex["meta"]
            st[m["context"]] += 1
            if m["context"] == "retrieved":
                st[f"rank_{_cited(ex)}"] += 1
            sizes.append(m["context_chars"])
            out.write(json.dumps(ex) + "\n")
            if n % 500 == 0:
                print(f"{n}/{len(jobs)}", file=sys.stderr, flush=True)
    if pool:
        pool.close()
    total = sum(st[c] for c in ("retrieved", "inserted", "synthetic", "no_gold"))
    print(f"wrote {total} examples -> {args.out}; skipped (no gold or not-in-context) {dict(skipped)}")
    print("context:", {c: st[c] for c in ("retrieved", "inserted", "synthetic", "no_gold")})
    print("gold rank when retrieved:", {r: st[f"rank_{r}"] for r in range(1, args.k + 1)})
    if sizes:
        q = statistics.quantiles(sizes, n=20)
        print(f"prompt chars: median {statistics.median(sizes):.0f}, p95 {q[-1]:.0f}, max {max(sizes)} "
              f"(~4 chars/token; train with --max-length above p95/4)")
    return 0


def _cited(ex: dict) -> int:
    m = _TRAILING_CITE.search(ex["messages"][-1]["content"])
    return int(m.group(1)) if m else 0


if __name__ == "__main__":
    sys.exit(main())
