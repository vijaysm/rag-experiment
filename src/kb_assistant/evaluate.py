"""Retrieval evaluation: does the right source show up in the top k?

Eval file format (YAML list):
  - id: grid-ne30-oi
    question: Which ocean/sea-ice grid does ne30pg2_r05_IcoswISC30E3r5 use?
    category: grids
    expect_paths: [cime_config/config_grids.xml]   # any hit whose path contains one of these
    expect_text: [IcoswISC30E3r5]                  # optional: and whose text contains all of these
    expect_answer: [IcoswISC30E3r5]                # optional: strings the model's answer must contain
  - id: imoab-getmeshinfo                          # MOAB items may also carry a reference_answer
    question: What does iMOAB_GetMeshInfo return?
    category: imoab
    expect_paths: [src/moab/iMOAB.h]
    expect_text: [num_visible_vertices]

`kb eval FILE` scores retrieval only. `kb eval --answers FILE` also asks the
configured model (KB_LLM_URL) and scores its answers: does it cite at all, are
all citations valid passage numbers, does it cite a passage that holds the
answer, and does it contain the expected strings.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict

import yaml

from .store import Store


def load_items(path: str) -> list[dict]:
    """Eval items with every scalar kept as written: plain YAML would turn an unquoted
    1.0e-3 into 0.001, 010 into 8 and yes into True, so the text would never match."""
    with open(path) as f:
        return yaml.load(f, Loader=yaml.BaseLoader) or []


def _cited_paths(c) -> list[str]:
    """Paths a knowledge-base page says it was written from (frontmatter `sources`, each
    `repo:path`). A page chunk that names the expected file there and holds the expected
    text answers the question as well as the file's own chunk does."""
    srcs = (getattr(c, "meta", None) or {}).get("sources") or []
    return [str(s).split(":", 1)[-1] for s in srcs] if isinstance(srcs, list) else []


def _match(hit, item) -> str | None:
    """'path' when the hit is the expected file, 'page' when it is a knowledge-base page
    written from it, None otherwise; either way the chunk must hold every expect_text."""
    c = hit.chunk
    if not all(str(t).lower() in c.text.lower() for t in item.get("expect_text", [])):
        return None
    want = item.get("expect_paths")
    if not want or any(p in c.path for p in want):
        return "path"
    if any(p in cited for p in want for cited in _cited_paths(c)):
        return "page"
    return None


def _ok(hit, item) -> bool:
    return _match(hit, item) is not None


def _dcg(ranks: list[int | None], k: int) -> float:
    # Binary relevance: 1 if relevant else 0. Use standard DCG with log2.
    # For single relevant doc per query, DCG@k = 1/log2(rank+1) if rank<=k else 0.
    s = 0.0
    for r in ranks:
        if r and r <= k:
            s += 1.0 / math.log2(r + 1)
    return s


def run_eval(store: Store, path: str, k: int = 8, embedder=None, domain: str | None = None) -> int:
    items = load_items(path)
    by_cat = defaultdict(lambda: [0, 0])
    mrr = 0.0
    ndcg_sum = 0.0
    prec_sum = 0.0
    ranks: list[int | None] = []
    via_page = 0
    for item in items:
        hits = store.search(item["question"], k=k, embedder=embedder,
                            domain=item.get("domain", domain))
        found_by = next(((i, m) for i, h in enumerate(hits, 1) if (m := _match(h, item))), None)
        rank = found_by[0] if found_by else None
        page = bool(found_by) and found_by[1] == "page"
        via_page += page
        ranks.append(rank)
        cat = item.get("category", "general")
        by_cat[cat][1] += 1
        if rank:
            by_cat[cat][0] += 1
            mrr += 1.0 / rank
            ndcg_sum += 1.0 / math.log2(rank + 1)
            prec_sum += 1.0 / rank  # P@rank for single relevant = 1/rank; avg over k approximated
        # also compute P@k: 1/k if found within k else 0 for single relevant
        print(f"{'OK ' if rank else 'MISS'} rank={rank or '-':<3} {item['id']}: {item['question']}"
              + ("  [via knowledge page]" if page else ""))
    total = sum(v[1] for v in by_cat.values())
    found = sum(v[0] for v in by_cat.values())
    # nDCG: IDCG for single relevant is 1.0, so DCG == nDCG
    print(f"\nrecall@{k}: {found}/{total} = {found / max(total, 1):.3f}   MRR: {mrr / max(total, 1):.3f}   nDCG@{k}: {ndcg_sum / max(total, 1):.3f}   P@{k}: {found / max(total,1) / k:.3f} (single-relevant)")
    if via_page:
        print(f"  of which {via_page} found through a knowledge-base page citing the expected file")
    for cat, (f, t) in sorted(by_cat.items()):
        print(f"  {cat:<16} {f}/{t} recall={f/max(t,1):.2f}")
    # Also show histogram of ranks
    hist = defaultdict(int)
    for r in ranks:
        hist[r if r else 0] += 1
    if total <= 30:
        print(f"  rank histogram: {dict(sorted(hist.items()))}")
    return 0


def run_answer_eval(store: Store, path: str, domain_desc: str, k: int = 8, embedder=None,
                    out: str | None = None, domain: str | None = None,
                    acl_groups: list[str] | None = None) -> int:
    """Answer every question from retrieved passages and score the citations.
    Only passages in acl_groups are retrieved (they are sent to the model)."""
    from .llm import citations, generate

    items = load_items(path)
    keys = ["cites", "valid", "gold", "content"]
    totals = {key: [0, 0] for key in keys}
    records = []
    for item in items:
        hits = store.search(item["question"], k=k, embedder=embedder,
                            domain=item.get("domain", domain), acl_groups=acl_groups)
        try:
            text = generate(item["question"], hits, domain_desc)
        except Exception as e:  # endpoint down, auth error, timeout ...
            text = f"<error: {e}>"
        cited = citations(text)
        gold = {i for i, h in enumerate(hits, 1) if _ok(h, item)}
        res = {
            "cites": bool(cited),
            "valid": bool(cited) and all(1 <= n <= len(hits) for n in cited),
            # None = not scorable (retrieval missed the gold passage)
            "gold": bool(gold & set(cited)) if gold else None,
            "content": (all(str(t).lower() in text.lower() for t in item["expect_answer"])
                        if item.get("expect_answer") else None),
        }
        for key in keys:
            if res[key] is not None:
                totals[key][1] += 1
                totals[key][0] += int(res[key])
        flags = " ".join(f"{key}={'-' if res[key] is None else 'Y' if res[key] else 'N'}" for key in keys)
        print(f"{flags}  {item['id']} gold={sorted(gold) if gold else '-'} cited={cited}")
        records.append({"id": item["id"], "question": item["question"], "answer": text,
                        "cited": cited, "gold_passages": sorted(gold), **res,
                        "sources": [h.chunk.cite for h in hits]})
    print()
    labels = {"cites": "answers that cite anything", "valid": "all citations valid",
              "gold": "cites a passage holding the answer", "content": "contains expected facts"}
    for key in keys:
        f, t = totals[key]
        print(f"  {labels[key]:<36} {f}/{t} = {f/max(t,1):.2f}" if t else f"  {labels[key]:<36} -")
    if out:
        with open(out, "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in records)
        print(f"\nanswers written to {out}")
    return 0
