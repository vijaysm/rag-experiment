"""One fact per symbol of the published API documentation index."""

from __future__ import annotations

from ..facts import ExtractContext, Fact, extractor


@extractor("apidocs")
def apidocs(ctx: ExtractContext, spec: dict) -> list[Fact]:
    index = ctx.apidocs
    if not index.available:
        ctx.fail("", "api docs cache missing")
        return []
    facts, seen = [], set()
    for e in index.entries:
        if (e.symbol, e.url) in seen:
            continue
        seen.add((e.symbol, e.url))
        facts.append(Fact(
            kind="api_doc",
            key=e.symbol,
            path=e.url.removeprefix(index.base_url),
            line=0,
            data={"section": e.section, "scope": e.scope},
            doc_url=e.url,
            source=str(spec.get("source", "")),
        ))
    return facts
