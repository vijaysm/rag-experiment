"""Retrieval evaluation: does the right source show up in the top k?

Eval file format (YAML list):
  - id: grid-ne30-oi
    question: Which ocean/sea-ice grid does ne30pg2_r05_IcoswISC30E3r5 use?
    category: grids
    expect_paths: [cime_config/config_grids.xml]   # any hit whose path contains one of these
    expect_text: [IcoswISC30E3r5]                  # optional: and whose text contains all of these
    reference_answer: ...                          # for LLM-judged answer evals later
"""

from __future__ import annotations

from collections import defaultdict

import yaml

from .store import Store


def _ok(hit, item) -> bool:
    c = hit.chunk
    if item.get("expect_paths") and not any(p in c.path for p in item["expect_paths"]):
        return False
    return all(t.lower() in c.text.lower() for t in item.get("expect_text", []))


def run_eval(store: Store, path: str, k: int = 8, embedder=None) -> int:
    items = yaml.safe_load(open(path))
    by_cat = defaultdict(lambda: [0, 0])
    mrr = 0.0
    for item in items:
        hits = store.search(item["question"], k=k, embedder=embedder)
        rank = next((i for i, h in enumerate(hits, 1) if _ok(h, item)), None)
        cat = item.get("category", "general")
        by_cat[cat][1] += 1
        if rank:
            by_cat[cat][0] += 1
            mrr += 1.0 / rank
        print(f"{'OK ' if rank else 'MISS'} rank={rank or '-':<3} {item['id']}: {item['question']}")
    total = sum(v[1] for v in by_cat.values())
    found = sum(v[0] for v in by_cat.values())
    print(f"\nrecall@{k}: {found}/{total} = {found / max(total, 1):.2f}   MRR: {mrr / max(total, 1):.2f}")
    for cat, (f, t) in sorted(by_cat.items()):
        print(f"  {cat:<16} {f}/{t}")
    return 0
