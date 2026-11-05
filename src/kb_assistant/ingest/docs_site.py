"""Crawl and ingest documentation websites.

Used for MOAB Doxygen docs (https://web.cels.anl.gov/projects/sigma/docs/moab/)
and SIGMA parent project (https://sigma.mcs.anl.gov/).

Features:
- BFS crawl with max_pages / max_depth, same-origin + allow_paths filtering
- HTML -> clean text extraction via lxml, heading-aware chunking
- Local cache under source.local_path (mirrors fetched pages)
- Incremental: reuses cached pages unless --refresh
- Politeness: configurable delay, UA, retries
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Iterable

from lxml import etree, html as lxml_html

from ..chunking import Chunk, split_markdown
from ..config import SourceConfig

log = logging.getLogger(__name__)

UA = "kb-assistant/0.2 (ANL E3SM-RAG; +https://github.com/E3SM-Project/E3SM)"
DEFAULT_EXCLUDE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf", ".zip", ".tar.gz", ".whl", ".js", ".css", ".woff", ".woff2", ".ico", ".mp4", ".mp3")
DEFAULT_EXCLUDE_PATTERNS = ["*/search/*", "*/wp-json/*", "*/wp-login*", "*/feed/*", "*/comments/*"]

# HTML elements to strip entirely
STRIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg", "canvas"}


def _normalize_url(url: str) -> str:
    # strip fragment, normalize
    parsed = urllib.parse.urlparse(url)
    # remove fragment
    parsed = parsed._replace(fragment="")
    # normalize query sorted? keep as is
    return urllib.parse.urlunparse(parsed)


def _is_allowed(url: str, allow_prefixes: list[str], exclude_suffixes: tuple[str, ...], exclude_globs: list[str]) -> bool:
    from . import matches
    parsed = urllib.parse.urlparse(url)
    path = parsed.path.lower()
    lower_url = url.lower()
    # suffix filter
    for suf in exclude_suffixes:
        if path.endswith(suf):
            return False
    # substring fast-path for broad excludes like *category* / *oembed*
    for pat in (exclude_globs or []):
        core = pat.strip("*")
        if core and "/" not in core and core in lower_url:
            # e.g. *category* -> block any URL containing category
            # but avoid false positives for very short cores (len<3)
            if len(core) >= 3:
                return False
    # glob exclude on full url or path
    rel = parsed.path.lstrip("/") + (f"?{parsed.query}" if parsed.query else "")
    if exclude_globs and matches(rel, exclude_globs):
        return False
    if matches(url, exclude_globs):
        return False
    # also check if url path contains excluded segments (including event-category)
    for seg in ("/category/", "category", "/tag/", "/author/", "/page/", "/feed/", "/comments/", "oembed", "wp-json", "xmlrpc", "event-category"):
        if seg in lower_url:
            return False
    if not allow_prefixes:
        return True
    return any(url.startswith(p) or url == p.rstrip("/") for p in allow_prefixes)


def _fetch(url: str, timeout: int = 30, retries: int = 3) -> tuple[str | None, str | None]:
    """Fetch URL, return (html, final_url) or (None, None) on failure."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ctype = r.headers.get("Content-Type", "")
                if "text/html" not in ctype and "text/xhtml" not in ctype and "application/xhtml" not in ctype and ctype:
                    # For WordPress category pages etc still html
                    if "text" not in ctype and "xml" not in ctype:
                        return None, None
                final = r.url  # after redirects
                body = r.read().decode(r.headers.get_content_charset() or "utf-8", errors="replace")
                return body, final
        except Exception as e:
            if attempt == retries - 1:
                log.debug("fetch failed %s: %s", url, e)
                return None, None
            time.sleep(2 ** attempt)
    return None, None


def _extract_links(base_url: str, html_text: str) -> list[str]:
    try:
        doc = lxml_html.fromstring(html_text)
        doc.make_links_absolute(base_url, resolve_base_href=True)
        links = []
        for _, attr, link, _ in doc.iterlinks():
            if attr != "href":
                continue
            if not link.startswith("http"):
                continue
            # skip mailto, tel, javascript
            if link.startswith("mailto:") or link.startswith("tel:") or link.startswith("javascript:"):
                continue
            links.append(_normalize_url(link.split("#")[0].strip()))
        return links
    except Exception:
        return []


def _html_to_markdown_lines(url: str, html_text: str) -> tuple[str, list[str]]:
    """Convert HTML page to cleaned title + markdown-like lines for split_markdown."""
    try:
        doc = lxml_html.fromstring(html_text)
    except Exception:
        return url, [html_text[:5000]]

    # Remove unwanted subtrees
    for tag in STRIP_TAGS:
        for el in doc.xpath(f"//{tag}"):
            el.drop_tree()
    # Remove common Doxygen nav elements
    for el in doc.xpath('//*[contains(@class,"navpath") or contains(@id,"side-nav") or contains(@id,"main-nav") or contains(@class,"footer") or contains(@id,"MSearch")]'):
        try:
            el.drop_tree()
        except Exception:
            pass

    # Title
    title_el = doc.find(".//title")
    title = title_el.text.strip() if title_el is not None and title_el.text else ""
    h1 = doc.xpath("string(//h1)")
    if h1:
        title = h1.strip()[:200] or title
    if not title:
        title = url.rstrip("/").split("/")[-1] or url

    # Try to find main content container for Doxygen: div.contents / div.PageDoc / div.textblock
    # For sigma.mcs.anl.gov WordPress: article / div.entry / div.post-content
    candidates = doc.xpath('//div[contains(@class,"contents")] | //div[contains(@class,"PageDoc")] | //div[contains(@class,"textblock")] | //article | //div[contains(@class,"entry-content")] | //div[contains(@class,"entry")] | //main')
    root = None
    if candidates:
        # pick largest text container
        best = max(candidates, key=lambda e: len("".join(e.itertext())))
        if len("".join(best.itertext()).strip()) > 200:
            root = best
    if root is None:
        root = doc

    lines: list[str] = []
    # Walk headings and content
    # We'll iterate over elements in document order that are headings or paragraphs/lists/code
    allowed_tags = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "code", "dt", "dd", "td", "th"}
    for el in root.iter():
        tag = etree.QName(el).localname.lower() if isinstance(el.tag, str) else ""
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            text = " ".join("".join(el.itertext()).split())
            if text:
                # Markdown heading
                lines.append(f"{'#' * min(level,4)} {text}")
        elif tag in ("p", "li", "dt", "dd"):
            text = " ".join("".join(el.itertext()).split())
            if text and len(text) > 20:  # skip tiny nav crumbs
                # skip if parent is heading (already captured)
                lines.append(text)
        elif tag == "pre":
            code = "".join(el.itertext())
            if code.strip():
                lines.append("```")
                lines.append(code.strip())
                lines.append("```")
        elif tag == "table":
            # Extract table as plain text rows
            for row in el.xpath(".//tr"):
                cells = [" ".join("".join(c.itertext()).split()) for c in row.xpath("./th|./td")]
                if any(cells):
                    lines.append(" | ".join(cells))

    # Fallback: if lines too short, grab all text
    if len("\n".join(lines)) < 200:
        raw = " ".join("".join(root.itertext()).split())
        if raw:
            lines = [raw[i:i+800] for i in range(0, len(raw), 800)]

    # Deduplicate consecutive identical lines
    dedup: list[str] = []
    for ln in lines:
        if not dedup or ln != dedup[-1]:
            dedup.append(ln)
    return title.strip() or url, dedup


def crawl_site(
    start_urls: list[str],
    allow_prefixes: list[str],
    max_pages: int = 200,
    max_depth: int = 3,
    exclude_suffixes: tuple[str, ...] = DEFAULT_EXCLUDE_SUFFIXES,
    exclude_globs: list[str] | None = None,
    delay: float = 0.2,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> list[tuple[str, str, str]]:
    """Crawl and return list of (url, html, title). Also caches to cache_dir if given."""
    exclude_globs = exclude_globs or DEFAULT_EXCLUDE_PATTERNS
    visited: set[str] = set()
    results: list[tuple[str, str, str]] = []
    q: deque[tuple[str, int]] = deque()

    for u in start_urls:
        q.append((_normalize_url(u), 0))

    # Load cache index if exists to skip fetching already cached pages
    cache_index: dict[str, dict] = {}
    if cache_dir and cache_dir.exists() and not refresh:
        idx_path = cache_dir / ".cache_index.json"
        if idx_path.exists():
            try:
                cache_index = json.loads(idx_path.read_text())
            except Exception:
                pass

    while q and len(results) < max_pages:
        url, depth = q.popleft()
        if url in visited:
            continue
        visited.add(url)
        if depth > max_depth:
            continue
        if not _is_allowed(url, allow_prefixes, exclude_suffixes, exclude_globs):
            continue

        # Check cache
        cache_key = hashlib.sha1(url.encode()).hexdigest()[:16]
        cached_html = None
        if cache_dir and not refresh:
            cached_path = cache_dir / f"{cache_key}.html"
            if cached_path.exists() and url in cache_index:
                try:
                    cached_html = cached_path.read_text(errors="replace")
                except Exception:
                    pass

        if cached_html is not None:
            html_text = cached_html
            final_url = url
        else:
            html_text, final_url = _fetch(url)
            if html_text is None:
                continue
            # Cache it
            if cache_dir:
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{cache_key}.html").write_text(html_text, errors="replace")
                cache_index[url] = {"url": final_url or url, "cache_key": cache_key, "fetched": time.time()}
                # incremental persistence for resilience to timeout
                try:
                    (cache_dir / ".cache_index.json").write_text(json.dumps(cache_index, indent=2))
                except Exception:
                    pass
            if delay:
                time.sleep(delay)

        # Use canonical final_url for storage
        effective_url = _normalize_url(final_url or url)
        results.append((effective_url, html_text, url))

        if depth < max_depth:
            for link in _extract_links(effective_url, html_text):
                if link not in visited and _is_allowed(link, allow_prefixes, exclude_suffixes, exclude_globs):
                    q.append((link, depth + 1))

    if cache_dir and cache_index:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / ".cache_index.json").write_text(json.dumps(cache_index, indent=2))
        except Exception:
            pass

    return results


def ingest_docs_site(src: SourceConfig, domain: str) -> Iterable[Chunk]:
    """Yield chunks from a docs_site source."""
    opts = src.options
    # url can be single or list
    start_urls: list[str]
    if src.url:
        if isinstance(src.url, list):
            start_urls = [str(u) for u in src.url]
        else:
            start_urls = [str(src.url)]
    else:
        # allow url in options
        u = opts.get("url") or opts.get("start_url") or opts.get("start_urls")
        if isinstance(u, list):
            start_urls = [str(x) for x in u]
        elif u:
            start_urls = [str(u)]
        else:
            log.warning("docs_site %s has no url/start_urls", src.name)
            return

    allow_prefixes: list[str] = opts.get("allow_prefixes") or opts.get("allow_paths") or opts.get("allow_urls") or []
    # Default to start URL prefixes if not specified
    if not allow_prefixes:
        allow_prefixes = [u.rsplit("/", 1)[0] + "/" if "/" in u else u for u in start_urls]

    max_pages = int(opts.get("max_pages", 200))
    max_depth = int(opts.get("max_depth", 4))
    delay = float(opts.get("delay", opts.get("crawl_delay", 0.2)))
    exclude_suffixes = tuple(opts.get("exclude_suffixes", list(DEFAULT_EXCLUDE_SUFFIXES)))
    exclude_globs = opts.get("exclude") or opts.get("exclude_patterns") or opts.get("exclude_globs") or DEFAULT_EXCLUDE_PATTERNS

    cache_dir = src.local_path
    refresh = bool(opts.get("refresh") or opts.get("force_refresh"))

    log.info("crawling %s: %d start URLs, max_pages=%d depth=%d -> %s", src.name, len(start_urls), max_pages, max_depth, cache_dir)
    pages = crawl_site(start_urls, allow_prefixes, max_pages=max_pages, max_depth=max_depth,
                       exclude_suffixes=exclude_suffixes, exclude_globs=exclude_globs,
                       delay=delay, cache_dir=cache_dir, refresh=refresh)

    version = time.strftime("%Y-%m-%d")  # docs version = crawl date

    for url, html_text, _orig in pages:
        title, lines = _html_to_markdown_lines(url, html_text)
        if not lines or len("\n".join(lines)) < 100:
            continue
        # Path for citation: URL path part
        parsed = urllib.parse.urlparse(url)
        path = parsed.path.lstrip("/") or "index.html"
        # For sigma.mcs.anl.gov, use readable path
        if parsed.netloc and "sigma.mcs.anl.gov" in parsed.netloc:
            path = f"sigma/{path}"
        elif parsed.netloc and "web.cels.anl.gov" in parsed.netloc:
            path = f"moab-docs/{path}"

        # Chunk via markdown splitter
        doc_title = title or path
        spans = split_markdown(lines, doc_title)
        for sp in spans:
            body = "\n".join(lines[sp.start - 1 : sp.end]).strip()
            if not body or len(body) < 80:
                continue
            from ..chunking import enrich_text
            enriched = enrich_text(path, sp.title, body)
            yield Chunk(
                domain=domain,
                source=src.name,
                kind="doc",
                path=path,
                title=sp.title,
                text=enriched,
                start_line=sp.start,
                end_line=sp.end,
                url=url,
                version=version,
                acl_group=src.acl_group,
                meta={"source_url": url, "crawled": version},
            )
        # Also save a manifest entry for debugging
        if cache_dir:
            try:
                manifest = cache_dir / ".manifest.jsonl"
                with manifest.open("a") as fh:
                    fh.write(json.dumps({"url": url, "path": path, "title": title, "n_lines": len(lines)}) + "\n")
            except Exception:
                pass

