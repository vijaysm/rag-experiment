"""Command line: fetch, fetch-apidocs, ingest, search, lookup, serve, eval, ask, eval-answers, sft-data, stats."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .config import load_domain
from .embeddings import embedder_from_env
from .store import Store

DEFAULT_DB = "data/moab.db"
DEFAULT_DOMAIN = "config/domains/moab.yaml"
DEFAULT_HOLDOUT = "eval/moab_seed.yaml"
LOOKUP_KINDS = ["imoab_function", "imoab_call", "tool", "driver_pair", "api_doc"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kb")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--domain", default=DEFAULT_DOMAIN, help=f"domain YAML (default {DEFAULT_DOMAIN})")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="clone or update the git sources to their pinned revisions")
    f.add_argument("--only", nargs="*", help="source names to fetch")

    sub.add_parser("fetch-apidocs", help="download the published API docs search index")

    i = sub.add_parser("ingest", help="index the domain's sources")
    i.add_argument("--only", nargs="*", help="source names to (re)index")
    i.add_argument("--embed", action="store_true", help="compute embeddings (needs KB_EMBED_MODEL)")

    s = sub.add_parser("search", help="hybrid search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--kind")
    s.add_argument("--source")

    lk = sub.add_parser("lookup", help="exact fact lookup")
    lk.add_argument("kind", choices=LOOKUP_KINDS)
    lk.add_argument("key")

    sv = sub.add_parser("serve", help="run the MCP server")
    sv.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)

    ev = sub.add_parser("eval", help="retrieval eval: recall@k against expected sources")
    ev.add_argument("questions", help="YAML eval file")
    ev.add_argument("-k", type=int, default=8)

    def agent_options(sp):
        sp.add_argument("--mode", default="multi", choices=["multi", "single"],
                        help="multi: planner, researchers and writer (default); single: one agent")
        sp.add_argument("--provider", help="anthropic or openai (default: KB_LLM_PROVIDER or anthropic)")
        sp.add_argument("--model", help="default: KB_LLM_MODEL or the provider's default")
        sp.add_argument("--max-steps", type=int, default=12, help="model turns per agent (default 12)")

    a = sub.add_parser("ask", help="answer a question from the index with checked citations")
    a.add_argument("question")
    agent_options(a)
    a.add_argument("--trace", help="write every model turn and tool call to this JSONL file")
    a.add_argument("--json", action="store_true", help="print the answer record as JSON")

    ea = sub.add_parser("eval-answers", help="answer eval: citation checks and a judged verdict per question")
    ea.add_argument("questions", help="YAML eval file")
    agent_options(ea)
    ea.add_argument("--limit", type=int, help="only the first N questions")
    ea.add_argument("--out", help="write one JSON record per question to this file")
    ea.add_argument("--trace-dir", help="write each question's run to DIR/<id>.jsonl (input for sft-data --traces)")

    sd = sub.add_parser("sft-data", help="write fine-tuning examples (chat messages with tool calls) as JSONL")
    sd.add_argument("--out", required=True, help="output JSONL file")
    sd.add_argument("--val-out", help="write the validation split here instead of into --out")
    sd.add_argument("--traces", nargs="+", default=[], metavar="PATH",
                    help="kb ask --trace files, or directories of *.jsonl traces, to convert")
    sd.add_argument("--no-facts", action="store_true", help="skip the examples templated from the index")
    sd.add_argument("--holdout", nargs="+", metavar="FILE",
                    help=f"eval files whose questions are kept out (default {DEFAULT_HOLDOUT})")
    sd.add_argument("--no-holdout", action="store_true", help="do not hold out any questions")
    sd.add_argument("--arguments", default="string", choices=["string", "object"],
                    help="tool-call arguments as a JSON string (default) or as an object")

    sub.add_parser("stats")
    return p


def format_report(report: dict) -> str:
    """Human-readable summary of an ingest_domain report."""
    out = []
    for name, s in report["sources"].items():
        line = f"{name:<14} {s['status']:<8} {s['files']} files  {s['chunks']} chunks"
        if s["revision"]:
            line += f"  @{s['revision'][:12]}"
        out.append(line)
        if s["rev_mismatch"]:
            out.append(f"  warning: {s['rev_mismatch']}")
    out.append("extractors:")
    for name, e in report["extractors"].items():
        out.append(f"  {name:<14} {e['facts']} facts  {len(e['failures'])} failures")
        out.extend(f"    {path or '-'}: {msg}" for path, msg in e["failures"])
    if report["tools_unparsed"]:
        out.append(f"unparsed tools: {', '.join(report['tools_unparsed'])}")
    d = report["doc_url"]
    out.append(f"doc_url: {d['resolved']} resolved, {d['unresolved']} unresolved")
    a = report["apidocs"]
    out.append(f"api docs: {a['version']}" if a["available"]
               else "api docs cache missing — run kb fetch-apidocs")
    if "embedded" in report:
        out.append(f"embedded: {report['embedded']} chunks")
    return "\n".join(out)


def _fetch(domain, only) -> int:
    from .fetch import fetch_source

    failed = 0
    for src in domain.sources:
        if only is not None and src.name not in only:
            continue
        try:
            status = fetch_source(src)
        except (subprocess.CalledProcessError, OSError) as e:
            status, failed = f"failed: {e}", failed + 1
        print(f"{src.name}: {status}")
    return 1 if failed else 0


def _fetch_apidocs(domain) -> int:
    from .apidocs import fetch_apidocs

    docs = domain.apidocs
    if not docs.get("base_url") or not docs.get("cache_dir"):
        print("domain has no apidocs base_url/cache_dir", file=sys.stderr)
        return 1
    m = fetch_apidocs(docs["base_url"], docs["cache_dir"])
    print(f"api docs {m['version']}: {len(m['fetched_files'])} files into {docs['cache_dir']}")
    if m["missing"]:
        print(f"missing: {', '.join(m['missing'])}")
    return 0


def _ask(args, tools, backend) -> int:
    from .agent.backend import BackendError
    from .agent.loop import Trace
    from .agent.orchestrator import answer_question

    trace = Trace(args.trace) if args.trace else None
    if trace:
        try:
            trace.write()  # fail on an unwritable path now, not after the model calls
        except OSError as e:
            print(f"error: cannot write trace file {args.trace}: {e}", file=sys.stderr)
            return 1
    try:
        answer = answer_question(args.question, backend, tools, mode=args.mode, max_steps=args.max_steps,
                                 trace=trace)
    except BackendError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if trace:
            trace.write()
    if args.json:
        print(json.dumps({**asdict(answer), "provider": backend.provider, "model": backend.model}, indent=2))
    else:
        print(answer.text)
        if answer.citations:
            print("\nSources:")
            for url in answer.citations:
                label = answer.evidence[url]["label"]
                print(f"  {url}" + (f"  ({label})" if label else ""))
    if answer.stopped != "done":
        print("note: an agent used its whole tool budget; the answer may be incomplete", file=sys.stderr)
    if answer.unverified:
        print("warning: these links in the answer were not returned by any tool:", file=sys.stderr)
        for url in answer.unverified:
            print(f"  {url}", file=sys.stderr)
    elif not answer.citations:
        print("warning: the answer cites no retrieved link", file=sys.stderr)
    return 0 if answer.citations and not answer.unverified else 2


def _judge(backend):
    """The judge model: KB_JUDGE_PROVIDER / KB_JUDGE_MODEL when set, else the answering backend."""
    from .agent.backend import backend_from_env

    if not (os.environ.get("KB_JUDGE_PROVIDER") or os.environ.get("KB_JUDGE_MODEL")):
        return backend
    return backend_from_env(os.environ.get("KB_JUDGE_PROVIDER") or backend.provider, prefix="KB_JUDGE")


def _agent(args, domain, backend) -> int:
    from .agent.backend import BackendError, backend_from_env
    from .server import acl_from_env, build_tools

    if not Path(args.db).exists():
        print(f"error: no index at {args.db}; run kb fetch and kb ingest first", file=sys.stderr)
        return 1
    try:
        backend = backend or backend_from_env(args.provider, args.model)
        judge = _judge(backend) if args.cmd == "eval-answers" else None
    except BackendError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    tools = build_tools(Store(args.db), domain, embedder_from_env(), acl_from_env())
    if args.cmd == "ask":
        return _ask(args, tools, backend)
    from .agent.answer_eval import run_answer_eval

    if args.trace_dir:
        try:
            Path(args.trace_dir).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"error: cannot write trace directory {args.trace_dir}: {e}", file=sys.stderr)
            return 1
    return run_answer_eval(args.questions, backend, judge, tools, mode=args.mode, limit=args.limit, out=args.out,
                           max_steps=args.max_steps, trace_dir=args.trace_dir)


def _sft_data(args, domain) -> int:
    import yaml

    from . import sft
    from .server import acl_from_env, build_tools

    def fail(message) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 1

    if args.val_out and Path(args.val_out).resolve() == Path(args.out).resolve():
        return fail("--out and --val-out name the same file")
    if not Path(args.db).exists():
        return fail(f"no index at {args.db}; run kb fetch and kb ingest first")
    holdout, holdout_terms = set(), set()
    for path in [] if args.no_holdout else args.holdout or [DEFAULT_HOLDOUT]:
        try:
            holdout |= sft.load_holdout([path])
            holdout_terms |= sft.load_holdout_terms([path])
        except (OSError, yaml.YAMLError, TypeError, KeyError, AttributeError) as e:
            return fail(f"cannot read questions from hold-out file {path} ({e}); "
                        "pass --holdout FILE or --no-holdout")
    traces = []
    for path in map(Path, args.traces):
        if path.is_dir():
            traces += sorted(path.glob("*.jsonl"))
        elif path.is_file():
            traces.append(path)
        else:
            return fail(f"no trace file or directory at {path}")
    store = Store(args.db)
    tools = build_tools(store, domain, embedder_from_env(), acl_from_env())
    records, counts = sft.build_dataset(store, domain.name, tools, traces=traces, facts=not args.no_facts,
                                        holdout=holdout, holdout_terms=holdout_terms,
                                        arguments=args.arguments)
    if records:
        val = [r for r in records if r["split"] == "val"] if args.val_out else []
        main_part = [r for r in records if r["split"] != "val"] if args.val_out else records
        try:
            sft.write_jsonl(main_part, args.out)
            if args.val_out:
                sft.write_jsonl(val, args.val_out)
        except OSError as e:
            return fail(f"cannot write output: {e}")
        where = f"{len(main_part)} to {args.out}" + (f", {len(val)} to {args.val_out}" if args.val_out else "")
        print(f"wrote {len(records)} examples ({where})")
        kept: dict = {}
        for r in records:
            kept.setdefault((r["origin"], r["category"]), {"train": 0, "val": 0})[r["split"]] += 1
        for (origin, category), n in sorted(kept.items()):
            print(f"{origin:<9} {category:<15} {n['train'] + n['val']:>5}  (train {n['train']}, val {n['val']})")
    for key, n in sorted(counts.items()):
        if key.startswith("dropped:"):
            print(f"dropped   {key.split(':', 1)[1]:<15} {n:>5}")
    return 0 if records else fail("nothing to write: no example was kept")


def main(argv=None, backend=None) -> int:
    """Run the command line. backend replaces the model selected from the environment (for tests)."""
    p = build_parser()
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s", stream=sys.stderr)
    domain = load_domain(args.domain)

    if args.cmd == "fetch":
        return _fetch(domain, args.only)
    if args.cmd == "fetch-apidocs":
        return _fetch_apidocs(domain)
    if args.cmd == "serve":
        from .server import build_server

        server = build_server(args.db, [domain])
        if args.transport == "stdio":
            server.run("stdio")
        else:
            try:  # mcp >= 2 takes host/port at run time
                server.run(args.transport, host=args.host, port=args.port)
            except TypeError:  # mcp 1.x keeps them in settings
                server.settings.host, server.settings.port = args.host, args.port
                server.run(args.transport)
        return 0
    if args.cmd in ("ask", "eval-answers"):
        return _agent(args, domain, backend)
    if args.cmd == "sft-data":
        return _sft_data(args, domain)

    store = Store(args.db)
    if args.cmd == "ingest":
        from .pipeline import ingest_domain

        emb = embedder_from_env() if args.embed else None
        if args.embed and emb is None:
            p.error("--embed needs KB_EMBED_MODEL (and optionally KB_EMBED_URL)")
        print(format_report(ingest_domain(domain, store, args.only, emb)))
    elif args.cmd == "search":
        hits = store.search(domain.name, args.query, k=args.k, embedder=embedder_from_env(),
                            kind=args.kind, source=args.source)
        for n, h in enumerate(hits, 1):
            print(f"[{n}] {h['title']}  ({h['kind']}, {h['source']}:{h['path']}:{h['start_line']}-{h['end_line']})")
            print(f"    {h['url']}")
            if h["doc_url"]:
                print(f"    docs: {h['doc_url']}")
    elif args.cmd == "lookup":
        print(json.dumps(store.lookup(domain.name, args.kind, args.key), indent=2))
    elif args.cmd == "eval":
        from .evaluate import run_eval

        return run_eval(store, domain.name, args.questions, k=args.k, embedder=embedder_from_env())
    elif args.cmd == "stats":
        print(json.dumps(store.stats(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
