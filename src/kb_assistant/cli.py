"""Command line: ingest, search, lookup, ask, serve, eval."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_domain
from .embeddings import embedder_from_env
from .store import Store

DEFAULT_DB = "data/kb.sqlite"
DEFAULT_DOMAIN = "config/domains/e3sm.yaml"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kb")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--domain", action="append", help=f"domain YAML (default {DEFAULT_DOMAIN})")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("ingest", help="index the domain's sources")
    i.add_argument("--only", nargs="*", help="source names to (re)index")
    i.add_argument("--embed", action="store_true", help="compute embeddings (needs KB_EMBED_MODEL)")

    s = sub.add_parser("search", help="hybrid search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--kind")

    lk = sub.add_parser("lookup", help="exact fact lookup")
    lk.add_argument("kind", choices=["compset", "grid", "grid_domain", "machine", "namelist"])
    lk.add_argument("key")

    a = sub.add_parser("ask", help="retrieve + answer with an OpenAI-compatible LLM")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=8)

    sv = sub.add_parser("serve", help="run the MCP server")
    sv.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)

    ev = sub.add_parser("eval", help="retrieval eval: recall@k against expected sources")
    ev.add_argument("questions", help="YAML eval file")
    ev.add_argument("-k", type=int, default=8)

    sub.add_parser("stats")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s", stream=sys.stderr)
    domains = [load_domain(d) for d in (args.domain or [DEFAULT_DOMAIN])]
    store = Store(args.db)

    if args.cmd == "ingest":
        from .pipeline import ingest_domain

        emb = embedder_from_env() if args.embed else None
        if args.embed and emb is None:
            p.error("--embed needs KB_EMBED_MODEL (and optionally KB_EMBED_URL)")
        for d in domains:
            print(json.dumps({d.name: ingest_domain(d, store, args.only, emb)}, indent=2))
    elif args.cmd == "search":
        for n, h in enumerate(store.search(args.query, k=args.k, embedder=embedder_from_env(),
                                           kind=args.kind), 1):
            c = h.chunk
            print(f"[{n}] {c.title}  ({c.kind}, {c.path}:{c.start_line}-{c.end_line})\n    {c.url}")
    elif args.cmd == "lookup":
        print(json.dumps(store.lookup(args.kind, args.key), indent=2))
    elif args.cmd == "ask":
        from .llm import answer

        hits = store.search(args.question, k=args.k, embedder=embedder_from_env())
        print(answer(args.question, hits, domains[0].description))
    elif args.cmd == "serve":
        from .server import build_server

        server = build_server(args.db, domains)
        if args.transport == "stdio":
            server.run("stdio")
        else:
            try:  # mcp >= 2 takes host/port at run time
                server.run(args.transport, host=args.host, port=args.port)
            except TypeError:  # mcp 1.x keeps them in settings
                server.settings.host, server.settings.port = args.host, args.port
                server.run(args.transport)
    elif args.cmd == "eval":
        from .evaluate import run_eval

        return run_eval(store, args.questions, k=args.k, embedder=embedder_from_env())
    elif args.cmd == "stats":
        print(json.dumps(store.stats(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
