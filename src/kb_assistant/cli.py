"""Command line: fetch, fetch-apidocs, repos, ingest, search, lookup, serve, eval, ask,
eval-answers, sft-data, papers, confluence, wordpress, stats."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .config import load_domain
from .embeddings import embedder_from_env
from .store import Store

DEFAULT_DB = "data/kb.sqlite"
DOMAIN_DIR = Path("config/domains")
DEFAULT_HOLDOUT = "eval/moab_seed.yaml"
LOOKUP_KINDS = ["compset", "grid", "grid_domain", "machine", "namelist",
                "imoab_function", "imoab_call", "tool", "driver_pair", "api_doc"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kb")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--domain", action="append",
                   help=f"domain YAML, repeatable (default: every {DOMAIN_DIR}/*.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="same as `kb repos sync`: clone/update every git source "
                                     "(pinned revs, refs, submodule pins, sparse checkouts)")
    f.add_argument("--only", nargs="*", help="source names to fetch")
    f.add_argument("--dry-run", action="store_true")

    sub.add_parser("fetch-apidocs", help="download the published API docs search index")

    rp = sub.add_parser("repos", help="clone/update the git repositories, following submodule pins")
    rp.add_argument("action", choices=["sync", "status"])
    rp.add_argument("--only", nargs="*", help="source names, e.g. E3SM CIME MOAB")
    rp.add_argument("--dry-run", action="store_true")

    i = sub.add_parser("ingest", help="index the domain's sources")
    i.add_argument("--only", nargs="*", help="source names to (re)index")
    i.add_argument("--embed", action="store_true", help="compute embeddings (needs KB_EMBED_MODEL)")
    i.add_argument("--refresh", action="store_true", help="force re-crawl of docs_site sources even if cache exists")

    e = sub.add_parser("embed", help="compute missing vectors only (needs KB_EMBED_MODEL); reads no "
                                     "sources, so it is safe on an index built on another machine")
    e.add_argument("--all-domains", action="store_true",
                   help="embed every chunk in the index, not only those of the configured domains")

    pr = sub.add_parser("prune", help="remove sources the domain YAML no longer names (e.g. renamed); "
                                      "reads no sources, so it is safe on a copied index")
    pr.add_argument("--dry-run", action="store_true", help="list them only")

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
    ev.add_argument("--answers", action="store_true",
                    help="also generate answers (retrieve, then answer; model from KB_LLM_*) and score their citations")
    ev.add_argument("--out", help="write answers to this JSONL file (with --answers)")

    def agent_options(sp, rag: bool = False):
        modes = ["multi", "single", "rag"] if rag else ["multi", "single"]
        sp.add_argument("--mode", default="multi", choices=modes,
                        help="multi: planner, researchers and writer (default); single: one agent"
                        + ("; rag: retrieve once, then answer (no tools)" if rag else ""))
        sp.add_argument("--provider", help="anthropic, openai, chat (OpenAI-compatible server at KB_LLM_BASE_URL) or alcf (ALCF inference service, needs ALCF_AI_TOKEN); default: KB_LLM_PROVIDER, else chat when KB_LLM_BASE_URL/KB_LLM_URL is set, else anthropic")
        sp.add_argument("--model", help="default: KB_LLM_MODEL or the provider's default")
        sp.add_argument("--max-steps", type=int, default=12, help="model turns per agent (default 12)")

    a = sub.add_parser("ask", help="answer a question from the index with checked citations")
    a.add_argument("question")
    agent_options(a, rag=True)
    a.add_argument("-k", type=int, default=8, help="passages retrieved (--mode rag)")
    a.add_argument("--trace", help="write every model turn and tool call to this JSONL file")
    a.add_argument("--json", action="store_true", help="print the answer record as JSON")

    ch = sub.add_parser("chat", help="a conversation: each message retrieves passages and is answered from them")
    ch.add_argument("--provider", help="as for kb ask")
    ch.add_argument("--model", help="default: KB_LLM_MODEL or the provider's default")
    ch.add_argument("-k", type=int, default=8, help="passages retrieved per message")
    ch.add_argument("--history", type=int, default=4, help="earlier turns kept in the prompt (default 4)")
    ch.add_argument("--no-rewrite", action="store_true",
                    help="search follow-ups together with the previous question instead of asking the model "
                    "to rewrite them (one model call per message instead of two)")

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

    pp = sub.add_parser("papers", help="build the publication catalog for a domain")
    pp.add_argument("action", choices=["fetch", "import-bib", "seed", "enrich", "pdfs", "list",
                                       "texts", "export-bib", "report"])
    pp.add_argument("--source", help="publications source name (default: the domain's first)")
    pp.add_argument("--bib", help="BibTeX file for import-bib (e.g. a Google Scholar export)")
    pp.add_argument("--max", type=int, help="max papers per query (fetch) or PDFs (pdfs)")
    pp.add_argument("--mailto", help="contact email for OpenAlex/Crossref polite pools and Unpaywall")
    pp.add_argument("--refs", action="append",
                    help="curated reference list (YAML/JSONL) for seed; default: the source's `references`")
    pp.add_argument("--tiers", default="train,index",
                    help="license tiers to download PDFs for (pdfs): train,index,metadata")
    pp.add_argument("--out", help="output file for export-bib (default: stdout)")
    pp.add_argument("--dir", help="folder of extracted full texts named <doi>.txt (texts)")

    cf = sub.add_parser("confluence", help="snapshot Confluence pages to Markdown for indexing")
    cf.add_argument("action", choices=["fetch", "list"])
    cf.add_argument("--source", help="confluence source name (default: all)")
    cf.add_argument("--max", type=int, help="max pages to fetch per source")
    cf.add_argument("--since", help="only pages modified on/after this date (YYYY-MM-DD)")

    wpp = sub.add_parser("wordpress", help="import a WordPress WXR export to Markdown for indexing")
    wpp.add_argument("action", choices=["import", "list"])
    wpp.add_argument("--file", help="WXR export (WordPress: Tools -> Export -> All content)")
    wpp.add_argument("--source", help="wordpress source name (default: all)")

    sub.add_parser("stats")
    return p


def format_report(name: str, report: dict) -> str:
    """Human-readable summary of an ingest_domain report."""
    out = [f"== {name}"]
    for src, s in report["sources"].items():
        line = f"{src:<18} {s['status']:<8} {s['files']} files  {s['chunks']} chunks"
        if s["revision"]:
            line += f"  @{s['revision'][:12]}"
        out.append(line)
        if s["rev_mismatch"]:
            out.append(f"  warning: {s['rev_mismatch']}")
    if "extractors" in report:
        out.append("extractors:")
        for ex, e in report["extractors"].items():
            out.append(f"  {ex:<14} {e['facts']} facts  {len(e['failures'])} failures")
            out.extend(f"    {path or '-'}: {msg}" for path, msg in e["failures"])
    elif "facts" in report:
        out.append(f"facts: {report['facts']}")
    if report.get("tools_unparsed"):
        out.append(f"unparsed tools: {', '.join(report['tools_unparsed'])}")
    if "doc_url" in report:
        d = report["doc_url"]
        out.append(f"doc_url: {d['resolved']} resolved, {d['unresolved']} unresolved")
        a = report["apidocs"]
        out.append(f"api docs: {a['version']}" if a["available"]
                   else "api docs cache missing — run kb fetch-apidocs")
    if report.get("pruned"):
        out.append(f"removed (no longer configured): {', '.join(report['pruned'])}")
    if report.get("unconfigured"):
        out.append(f"not configured, kept by --only (run a full ingest or `kb prune`): "
                   f"{', '.join(report['unconfigured'])}")
    if "embedded" in report:
        out.append(f"embedded: {report['embedded']} chunks")
    return "\n".join(out)


def _fetch_apidocs(domains) -> int:
    from .apidocs import fetch_apidocs

    with_docs = [d for d in domains if d.apidocs.get("base_url") and d.apidocs.get("cache_dir")]
    if not with_docs:
        print("no domain has an apidocs base_url/cache_dir", file=sys.stderr)
        return 1
    for d in with_docs:
        m = fetch_apidocs(d.apidocs["base_url"], d.apidocs["cache_dir"])
        print(f"{d.name}: api docs {m['version']}: {len(m['fetched_files'])} files into {d.apidocs['cache_dir']}")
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


def _agent(args, domains, backend) -> int:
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
    tools = build_tools(Store(args.db), domains, embedder_from_env(), acl_from_env())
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


def _sft_data(args, domains) -> int:
    import yaml

    from . import sft
    from .server import acl_from_env, build_tools

    def fail(message) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 1

    with_facts = [d for d in domains if isinstance(d.structured, list) and d.structured]
    if len(with_facts) != 1:
        return fail("sft-data needs exactly one domain with fact extractors; pass --domain")
    domain = with_facts[0]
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
    domain_files = args.domain or sorted(str(f) for f in DOMAIN_DIR.glob("*.yaml"))
    if not domain_files:
        p.error(f"no domain configs found in {DOMAIN_DIR}; pass --domain")
    domains = [load_domain(d) for d in domain_files]
    # One selected domain scopes retrieval to it; with several (the default: all) search everything.
    scope = domains[0].name if len({d.name for d in domains}) == 1 else None
    description = " ".join(d.description for d in domains)

    if args.cmd == "fetch":
        args.action = "sync"
        return repos_cmd(args, domains)
    if args.cmd == "fetch-apidocs":
        return _fetch_apidocs(domains)
    if args.cmd == "repos":
        return repos_cmd(args, domains)
    if args.cmd == "serve":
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
        return 0
    if args.cmd in ("ask", "eval-answers") and args.mode != "rag":
        return _agent(args, domains, backend)
    if args.cmd == "sft-data":
        return _sft_data(args, domains)
    if args.cmd == "papers":
        return papers_cmd(args, domains)
    if args.cmd == "confluence":
        return confluence_cmd(args, domains)
    if args.cmd == "wordpress":
        return wordpress_cmd(args, domains)

    if args.cmd == "chat" and not Path(args.db).exists():
        print(f"error: no index at {args.db}; run kb fetch and kb ingest first", file=sys.stderr)
        return 1
    store = Store(args.db)
    if args.cmd == "ingest":
        from .pipeline import ingest_domain

        emb = embedder_from_env() if args.embed else None
        if args.embed and emb is None:
            p.error("--embed needs KB_EMBED_MODEL (and optionally KB_EMBED_URL)")
        if args.refresh:
            for d in domains:
                for s in d.sources:
                    if s.type == "docs_site":
                        s.options["refresh"] = True
        for d in domains:
            print(format_report(d.name, ingest_domain(d, store, args.only, emb)))
    elif args.cmd == "embed":
        from .pipeline import embed_missing

        emb = embedder_from_env()
        if emb is None:
            p.error("embed needs KB_EMBED_MODEL (and optionally KB_EMBED_URL)")
        names = [None] if args.all_domains else [d.name for d in domains]
        for name in names:
            print(f"{name or 'all domains'}: embedded {embed_missing(store, name, emb)} chunks")
        print(json.dumps({"vectors": store.stats()["vectors"]}))
    elif args.cmd == "prune":
        from .pipeline import prune_unconfigured, unconfigured_sources

        for d in domains:
            names = unconfigured_sources(d, store) if args.dry_run else prune_unconfigured(d, store)
            verb = "would remove" if args.dry_run else "removed"
            print(f"{d.name}: {verb} {', '.join(names) if names else 'nothing'}")
    elif args.cmd == "search":
        hits = store.search(args.query, k=args.k, embedder=embedder_from_env(), kind=args.kind,
                            source=args.source, domain=scope)
        for n, h in enumerate(hits, 1):
            c = h.chunk
            print(f"[{n}] {c.title}  ({c.kind}, {c.source}:{c.path}:{c.start_line}-{c.end_line})")
            print(f"    {c.url}")
            if c.meta.get("doc_url"):
                print(f"    docs: {c.meta['doc_url']}")
    elif args.cmd == "lookup":
        print(json.dumps(store.lookup(args.kind, args.key, domain=scope, fuzzy=True), indent=2))
    elif args.cmd == "ask":  # --mode rag
        from .llm import answer

        from .server import acl_from_env

        # The passages go to the model, so only the groups this process may return (KB_ACL_GROUPS).
        hits = store.search(args.question, k=args.k, embedder=embedder_from_env(), domain=scope,
                            acl_groups=acl_from_env())
        opts = {k: v for k, v in (("provider", args.provider), ("model", args.model)) if v}
        try:
            print(answer(args.question, hits, description, **opts))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    elif args.cmd == "chat":
        from .chat import ChatSession, repl
        from .server import acl_from_env

        try:
            import readline  # noqa: F401  (line editing and history for input())
        except ImportError:
            pass
        opts = {k: v for k, v in (("provider", args.provider), ("model", args.model)) if v}
        return repl(ChatSession(store, description, k=args.k, embedder=embedder_from_env(), domain=scope,
                                acl_groups=acl_from_env(), history_turns=max(args.history, 0),
                                rewrite=not args.no_rewrite, llm_opts=opts))
    elif args.cmd == "eval":
        from .evaluate import run_eval

        if args.answers:
            from .evaluate import run_answer_eval

            from .server import acl_from_env

            return run_answer_eval(store, args.questions, description, k=args.k, embedder=embedder_from_env(),
                                   out=args.out, domain=scope, acl_groups=acl_from_env())
        return run_eval(store, args.questions, k=args.k, embedder=embedder_from_env(), domain=scope)
    elif args.cmd == "stats":
        print(json.dumps(store.stats(), indent=2))
    return 0


def papers_cmd(args, domains) -> int:
    from .ingest import publications as pub

    srcs = [s for d in domains for s in d.sources if s.type == "publications"
            and (not args.source or s.name == args.source)]
    if not srcs:
        print("no publications source configured (type: publications)", file=sys.stderr)
        return 1
    for src in srcs:
        cat = src.local_path
        if args.action == "fetch":
            since = src.options.get("since_year")
            for q in src.options.get("queries", []):
                papers = pub.fetch_openalex(q, max_results=args.max or src.options.get("max_results", 300),
                                            since_year=since, mailto=args.mailto)
                added, updated = pub.merge_into_catalog(cat, papers)
                print(f"{src.name}: {q!r}: {len(papers)} found, {added} new, {updated} updated")
        elif args.action == "import-bib":
            if not args.bib:
                print("--bib is required", file=sys.stderr)
                return 1
            entries = pub.parse_bibtex(Path(args.bib).read_text(errors="replace"))
            enriched = []
            for e in entries:
                try:
                    found = pub.lookup_openalex(e, mailto=args.mailto)
                except Exception as ex:  # offline: keep the BibTeX record as is
                    logging.info("lookup failed for %s: %s", e["title"], ex)
                    found = None
                enriched.append({**found, **{k: v for k, v in e.items() if v}} if found else e)
            added, updated = pub.merge_into_catalog(cat, enriched)
            print(f"{src.name}: {len(entries)} BibTeX entries, {added} new, {updated} updated")
        elif args.action == "seed":
            refs = args.refs or src.options.get("references", [])
            if isinstance(refs, str):
                refs = [refs]
            for r in refs:
                entries = pub.load_references(Path(r))
                if src.options.get("reference_topics"):  # e.g. MOAB domain takes only its topics
                    want = set(src.options["reference_topics"])
                    entries = [e for e in entries if want & set(e.get("topics", []))]
                added, updated = pub.merge_into_catalog(cat, entries, prefer_new=True)
                print(f"{src.name}: {r}: {len(entries)} references, {added} new, {updated} updated")
        elif args.action == "enrich":
            from .ingest import oa

            papers = pub.load_catalog(cat)
            n = 0
            for p in papers:
                if not p.get("doi"):
                    continue
                found = {}
                cr = oa.lookup_crossref(p["doi"], mailto=args.mailto)
                if cr:
                    found.update({k: v for k, v in cr.items() if v})
                if args.mailto:
                    up = oa.lookup_unpaywall(p["doi"], args.mailto)
                    if up:
                        found.update({k: v for k, v in up.items() if v})
                if not found:
                    continue
                # Publisher/Unpaywall license is authoritative; keep curated text fields.
                for k, v in found.items():
                    if k in ("license", "license_url", "oa_status", "pdf_url"):
                        if v and v != "unknown":
                            if k == "license" and p.get("license") not in (None, "", "unknown", v):
                                p["license_prev"] = p["license"]
                            p[k] = v
                    elif k == "alt_pdf_urls":
                        p[k] = list(dict.fromkeys((p.get(k) or []) + v))
                    elif not p.get(k):
                        p[k] = v
                p["license_checked"] = "crossref+unpaywall" if args.mailto else "crossref"
                n += 1
            cat.write_text("".join(json.dumps(p) + "\n" for p in papers))
            print(f"{src.name}: enriched {n}/{len(papers)} papers from Crossref"
                  + (" and Unpaywall" if args.mailto else " (pass --mailto to add Unpaywall)"))
        elif args.action == "pdfs":
            tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
            n = pub.download_pdfs(cat, cat.parent / "pdfs" / src.name, limit=args.max, tiers=tiers)
            print(f"{src.name}: downloaded {n} open-access PDFs (license tiers: {', '.join(tiers)})")
        elif args.action == "texts":
            if not args.dir:
                print("--dir is required", file=sys.stderr)
                return 1
            n = pub.attach_texts(cat, Path(args.dir))
            print(f"{src.name}: linked {n} full-text files from {args.dir}")
        elif args.action == "list":
            for p in pub.load_catalog(cat):
                print(pub.format_citation(p))
        elif args.action == "export-bib":
            bib = pub.to_bibtex(pub.load_catalog(cat))
            if args.out:
                Path(args.out).write_text(bib)
            else:
                print(bib)
        elif args.action == "report":
            from collections import Counter

            from .ingest.oa import license_tier

            papers = pub.load_catalog(cat)
            tiers = Counter(license_tier(p.get("license")) for p in papers)
            lic = Counter(p.get("license") or "unknown" for p in papers)
            print(json.dumps({"source": src.name, "papers": len(papers),
                              "with_pdf": sum(1 for p in papers if p.get("pdf_path")),
                              "with_text": sum(1 for p in papers if p.get("text_path")),
                              "pdf_failed": sum(1 for p in papers if p.get("pdf_error")),
                              "license_checked": sum(1 for p in papers if p.get("license_checked")),
                              "tiers": dict(tiers), "licenses": dict(lic)}, indent=2))
        if args.action not in ("list", "export-bib", "report"):
            print(f"  catalog: {cat}  (run `kb ingest --only {src.name}` to index it)")
    return 0


def wordpress_cmd(args, domains) -> int:
    from .ingest import wordpress as wpi

    srcs = [s for d in domains for s in d.sources if s.type == "wordpress"
            and (not args.source or s.name == args.source)]
    if not srcs:
        print("no wordpress source configured (type: wordpress)", file=sys.stderr)
        return 1
    if args.action == "import" and not args.file:
        print("--file is required for import", file=sys.stderr)
        return 1
    for src in srcs:
        if args.action == "import":
            stats = wpi.import_wxr(src, Path(args.file))
            print(f"{src.name}: {stats}  snapshot: {src.local_path}  (run `kb ingest --only {src.name}`)")
        else:
            for f in sorted(src.local_path.glob("*/*.md")) if src.local_path.exists() else []:
                meta, _, _ = wpi.read_page(f)
                print(f"{wpi.page_citation(meta)}  {meta.get('url', '')}")
    return 0


def confluence_cmd(args, domains) -> int:
    from .ingest import confluence as cfl

    srcs = [s for d in domains for s in d.sources if s.type == "confluence"
            and (not args.source or s.name == args.source)]
    if not srcs:
        print("no confluence source configured (type: confluence)", file=sys.stderr)
        return 1
    for src in srcs:
        if args.action == "fetch":
            stats = cfl.fetch_confluence(src, max_pages=args.max, since=args.since)
            print(f"{src.name}: {stats}  snapshot: {src.local_path}  (run `kb ingest --only {src.name}`)")
        else:
            for f in sorted(src.local_path.rglob("*.md")) if src.local_path.exists() else []:
                meta, _, _ = cfl.read_page(f)
                print(f"{cfl.page_citation(meta)}  {meta.get('url', '')}")
    return 0


def repos_cmd(args, domains) -> int:
    from .ingest.git_repo import repo_revision
    from .ingest.repos import pinned_submodule_commit, sync_domain

    rc, synced = 0, {}
    for d in domains:
        if args.action == "sync":
            for r in sync_domain(d, args.only, dry_run=args.dry_run, synced=synced):
                print(f"{d.name}/{r.source}: {r.action} {r.commit[:12]}  {r.path}  {r.detail}")
                if r.action == "skipped" and not args.dry_run:
                    rc = 1
            continue
        for s in d.sources:
            if s.type != "git_repo" or (args.only and s.name not in args.only):
                continue
            sha, version = repo_revision(s.local_path) if s.local_path.exists() else ("", "")
            line = f"{d.name}/{s.name}: {version or 'not cloned'}  {s.local_path}"
            parent = s.options.get("submodule_of")
            if parent:
                pin = pinned_submodule_commit(d.source(parent).local_path, s.options["submodule_path"])
                state = "matches" if pin and pin == sha else "DIFFERS from"
                line += f"  ({state} {parent} pin {pin[:12] or '?'})"
            print(line)
    if args.action == "sync" and not args.dry_run:
        print("next: kb -v ingest   (re-indexes every source at the synced commits)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
