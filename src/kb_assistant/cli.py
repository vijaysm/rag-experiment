"""Command line: ingest, search, lookup, ask, serve, eval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_domain
from .embeddings import embedder_from_env
from .store import Store

DEFAULT_DB = "data/kb.sqlite"
DOMAIN_DIR = Path("config/domains")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kb")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--domain", action="append", help=f"domain YAML, repeatable (default: every {DOMAIN_DIR}/*.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("ingest", help="index the domain's sources")
    i.add_argument("--only", nargs="*", help="source names to (re)index")
    i.add_argument("--embed", action="store_true", help="compute embeddings (needs KB_EMBED_MODEL)")
    i.add_argument("--refresh", action="store_true", help="force re-crawl of docs_site sources even if cache exists")

    s = sub.add_parser("search", help="hybrid search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--kind")

    lk = sub.add_parser("lookup", help="exact fact lookup")
    lk.add_argument("kind", choices=["compset", "grid", "grid_domain", "machine", "namelist",
                                     "tool_option", "api"])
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
    ev.add_argument("--answers", action="store_true",
                    help="also generate answers with KB_LLM_URL and score their citations")
    ev.add_argument("--out", help="write answers to this JSONL file (with --answers)")

    sub.add_parser("stats")

    rp = sub.add_parser("repos", help="clone/update the git repositories the domains index")
    rp.add_argument("action", choices=["sync", "status"])
    rp.add_argument("--only", nargs="*", help="source names, e.g. E3SM CIME MOAB")
    rp.add_argument("--dry-run", action="store_true")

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

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s", stream=sys.stderr)
    domain_files = args.domain or sorted(str(f) for f in DOMAIN_DIR.glob("*.yaml"))
    if not domain_files:
        p.error(f"no domain configs found in {DOMAIN_DIR}; pass --domain")
    domains = [load_domain(d) for d in domain_files]
    # One selected domain scopes retrieval to it; with several (the default: all) search everything.
    scope = domains[0].name if len({d.name for d in domains}) == 1 else None
    store = Store(args.db)

    if args.cmd == "ingest":
        from .pipeline import ingest_domain

        emb = embedder_from_env() if args.embed else None
        if args.embed and emb is None:
            p.error("--embed needs KB_EMBED_MODEL (and optionally KB_EMBED_URL)")
        # Propagate --refresh to docs_site sources via options
        if args.refresh:
            for d in domains:
                for s in d.sources:
                    if s.type == "docs_site":
                        s.options["refresh"] = True
        for d in domains:
            print(json.dumps({d.name: ingest_domain(d, store, args.only, emb)}, indent=2))
    elif args.cmd == "search":
        for n, h in enumerate(store.search(args.query, k=args.k, embedder=embedder_from_env(),
                                           kind=args.kind, domain=scope), 1):
            c = h.chunk
            print(f"[{n}] {c.title}  ({c.kind}, {c.path}:{c.start_line}-{c.end_line})\n    {c.url}")
    elif args.cmd == "lookup":
        print(json.dumps(store.lookup(args.kind, args.key), indent=2))
    elif args.cmd == "ask":
        from .llm import answer

        hits = store.search(args.question, k=args.k, embedder=embedder_from_env(), domain=scope)
        print(answer(args.question, hits, " ".join(d.description for d in domains)))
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

        if args.answers:
            from .evaluate import run_answer_eval

            return run_answer_eval(store, args.questions, " ".join(d.description for d in domains),
                                   k=args.k, embedder=embedder_from_env(), out=args.out, domain=scope)
        return run_eval(store, args.questions, k=args.k, embedder=embedder_from_env(), domain=scope)
    elif args.cmd == "stats":
        print(json.dumps(store.stats(), indent=2))
    elif args.cmd == "papers":
        return papers_cmd(args, domains)
    elif args.cmd == "confluence":
        return confluence_cmd(args, domains)
    elif args.cmd == "repos":
        return repos_cmd(args, domains)
    elif args.cmd == "wordpress":
        return wordpress_cmd(args, domains)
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

    rc = 0
    for d in domains:
        if args.action == "sync":
            for r in sync_domain(d, args.only, dry_run=args.dry_run):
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
