"""Retrieval evaluation: does the right source show up in the top k?

Eval file format (YAML list):
  - id: grid-ne30-oi
    question: Which ocean/sea-ice grid does ne30pg2_r05_IcoswISC30E3r5 use?
    category: grids
    expect_paths: [cime_config/config_grids.xml]   # any hit whose path contains one of these
    expect_text: [IcoswISC30E3r5]                  # optional: and whose text contains all of these
    expect_answer: [IcoswISC30E3r5]                # optional: strings the model's answer must contain

`kb eval FILE` scores retrieval only. `kb eval --answers FILE` also asks the
configured model (KB_LLM_URL) and scores its answers: does it cite at all, are
all citations valid passage numbers, does it cite a passage that holds the
answer, and does it contain the expected strings.
"""

from __future__ import annotations

from collections import defaultdict

import json

import yaml

from .store import Store


def load_items(path: str) -> list[dict]:
    """Eval items with every scalar kept as written: plain YAML would turn an unquoted
    1.0e-3 into 0.001, 010 into 8 and yes into True, so the text would never match."""
    with open(path) as f:
        return yaml.load(f, Loader=yaml.BaseLoader) or []


def _ok(hit, item) -> bool:
    c = hit.chunk
    if item.get("expect_paths") and not any(p in c.path for p in item["expect_paths"]):
        return False
    return all(str(t).lower() in c.text.lower() for t in item.get("expect_text", []))


def run_eval(store: Store, path: str, k: int = 8, embedder=None, domain: str | None = None) -> int:
    items = load_items(path)
    by_cat = defaultdict(lambda: [0, 0])
    mrr = 0.0
    for item in items:
        hits = store.search(item["question"], k=k, embedder=embedder,
                            domain=item.get("domain", domain))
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


def run_answer_eval(store: Store, path: str, domain_desc: str, k: int = 8, embedder=None,
                    out: str | None = None, domain: str | None = None) -> int:
    from .llm import citations, generate

    items = load_items(path)
    keys = ["cites", "valid", "gold", "content"]
    totals = {key: [0, 0] for key in keys}
    records = []
    for item in items:
        hits = store.search(item["question"], k=k, embedder=embedder,
                            domain=item.get("domain", domain))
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
        print(f"{flags}  {item['id']}")
        records.append({"id": item["id"], "question": item["question"], "answer": text,
                        "cited": cited, "gold_passages": sorted(gold), **res,
                        "sources": [h.chunk.cite for h in hits]})
    print()
    labels = {"cites": "answers that cite anything", "valid": "all citations valid",
              "gold": "cites a passage holding the answer", "content": "contains expected facts"}
    for key in keys:
        f, t = totals[key]
        print(f"  {labels[key]:<36} {f}/{t}")
    if out:
        with open(out, "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in records)
        print(f"\nanswers written to {out}")
    return 0
