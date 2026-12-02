"""Ingest Atlassian Confluence spaces via REST API.

Used for E3SM public Confluence:
  https://e3sm.atlassian.net/wiki/spaces/DOC/overview
  https://e3sm.atlassian.net/wiki/spaces/ET/overview

Features:
- Paginated fetch via /rest/api/content?spaceKey=DOC&limit=200&expand=body.view,ancestors,version,space
  and /rest/api/content/search?cql=space in (DOC,ET) and type=page
- HTML body.view -> clean markdown lines -> heading-aware chunking
- Local cache under source.local_path (JSON per page)
- Optional auth via env CONFLUENCE_TOKEN (Bearer) or ATLASSIAN_API_TOKEN + ATLASSIAN_USER_EMAIL (Basic)
- Incremental: reuses cached pages unless refresh
- Politeness: delay, retries
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

from lxml import etree, html as lxml_html

from ..chunking import Chunk, split_markdown
from ..config import SourceConfig

log = logging.getLogger(__name__)

UA = "kb-assistant/0.2 (ANL E3SM-RAG; Confluence ingestion)"


def _auth_headers() -> dict[str, str]:
    h: dict[str, str] = {"User-Agent": UA, "Accept": "application/json"}
    # Bearer PAT (Confluence Cloud)
    token = os.environ.get("CONFLUENCE_TOKEN") or os.environ.get("KB_CONFLUENCE_TOKEN") or os.environ.get("ATLASSIAN_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token.strip()}"
        return h
    # Basic auth for Atlassian Cloud API tokens
    user = os.environ.get("CONFLUENCE_USER") or os.environ.get("ATLASSIAN_USER_EMAIL")
    api_token = os.environ.get("CONFLUENCE_API_TOKEN") or os.environ.get("ATLASSIAN_API_TOKEN")
    if user and api_token:
        cred = f"{user}:{api_token}".encode()
        h["Authorization"] = "Basic " + base64.b64encode(cred).decode()
    return h


def _fetch_json(url: str, timeout: int = 60, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_auth_headers())
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:800] if hasattr(e, "read") else ""
            if e.code in (429, 500, 502, 503, 504):
                wait = int(e.headers.get("Retry-After") or 2 ** attempt)
                log.warning("Confluence %s %s, retrying after %ss: %s", e.code, url, wait, body[:200])
                time.sleep(wait)
                continue
            if e.code == 401:
                log.error("Confluence auth failed (401) for %s: %s - check CONFLUENCE_TOKEN", url, body[:400])
                return None
            log.debug("Confluence fetch failed %s: %s %s", url, e, body[:400])
            return None
        except Exception as e:
            if attempt == retries - 1:
                log.debug("Confluence fetch failed %s: %s", url, e)
                return None
            time.sleep(2 ** attempt)
    return None


def _html_to_markdown_lines(title: str, html_body: str, ancestors: list[str]) -> list[str]:
    """Convert Confluence body.view HTML to markdown-like lines."""
    if not html_body:
        return []
    try:
        # Confluence body is often wrapped fragment; wrap in div
        doc = lxml_html.fromstring(f"<div>{html_body}</div>")
    except Exception:
        return [re.sub(r"<[^>]+>", " ", html_body)[:5000]]

    # Remove unwanted
    for tag in ("script", "style", "noscript"):
        for el in doc.xpath(f"//{tag}"):
            el.drop_tree()
    # Remove Confluence metadata / likes / comments UI
    for el in doc.xpath('//*[contains(@class,"confluence-information-macro") or contains(@class,"expand-control")]'):
        pass  # keep expand content but remove controls

    lines: list[str] = []
    # Add ancestor breadcrumb as top heading if present
    if ancestors:
        lines.append(f"# {' > '.join(ancestors[-3:])} > {title}")

    # Walk headings and content
    for el in doc.iter():
        tag = etree.QName(el).localname.lower() if isinstance(el.tag, str) else ""
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            text = " ".join("".join(el.itertext()).split())
            if text and len(text) < 300:
                lines.append(f"{'#' * min(level,4)} {text}")
        elif tag in ("p", "li", "dt", "dd"):
            text = " ".join("".join(el.itertext()).split())
            if text and len(text) > 20 and len(text) < 2000:
                lines.append(text)
        elif tag == "pre":
            code = "".join(el.itertext())
            if code.strip():
                lines.append("```")
                lines.append(code.strip()[:4000])
                lines.append("```")
        elif tag == "table":
            # Keep tables as pipe rows
            for row in el.xpath(".//tr"):
                cells = [" ".join("".join(c.itertext()).split()) for c in row.xpath("./th|./td")]
                cells = [c for c in cells if c]
                if cells:
                    lines.append(" | ".join(cells))

    if len("\n".join(lines)) < 200:
        raw = " ".join("".join(doc.itertext()).split())
        if raw and len(raw) > 100:
            lines = [raw[i:i+900] for i in range(0, min(len(raw), 8000), 900)]

    # Dedup consecutive
    dedup: list[str] = []
    for ln in lines:
        if not dedup or ln != dedup[-1]:
            dedup.append(ln)
    return dedup


def fetch_space_pages(
    base_url: str,
    spaces: list[str],
    max_pages: int | None = None,
    delay: float = 0.2,
    expand: str = "body.view,ancestors,version,space,_links",
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> list[dict]:
    """Fetch all pages for spaces via paginated /rest/api/content."""
    base_url = base_url.rstrip("/")
    all_pages: list[dict] = []
    # Try cache first
    cache_index: dict[str, dict] = {}
    if cache_dir and cache_dir.exists() and not refresh:
        idx_path = cache_dir / ".confluence_index.json"
        if idx_path.exists():
            try:
                j = json.loads(idx_path.read_text())
                # Check freshness: if cache has enough entries and not stale, reuse
                if j.get("spaces") == sorted(spaces) and j.get("count", 0) >= 10:
                    # Load from cached JSON files
                    cached = []
                    for jf in (cache_dir).glob("*.json"):
                        try:
                            cached.append(json.loads(jf.read_text()))
                        except Exception:
                            pass
                    if cached:
                        log.info("Confluence cache hit %s: %d pages (use --refresh to re-fetch)", spaces, len(cached))
                        return cached
            except Exception:
                pass

    for space in spaces:
        start = 0
        limit = 50  # Confluence recommends <=50 when expanding body.view
        while True:
            url = f"{base_url}/rest/api/content?spaceKey={urllib.parse.quote(space)}&type=page&status=current&limit={limit}&start={start}&expand={urllib.parse.quote(expand)}"
            data = _fetch_json(url)
            if not data:
                log.warning("Confluence fetch failed for space %s start %s", space, start)
                break
            results = data.get("results", [])
            if not results:
                break
            all_pages.extend(results)
            if max_pages and len(all_pages) >= max_pages:
                all_pages = all_pages[:max_pages]
                break
            # pagination links
            links = data.get("_links", {})
            if "next" in links:
                start += limit
                # Safety: break if no progress
                if data.get("size", len(results)) < limit:
                    break
            else:
                # Check if we got full page; if size < limit, done
                if len(results) < limit:
                    break
                start += limit
            if delay:
                time.sleep(delay)
            if max_pages and len(all_pages) >= max_pages:
                break
        log.info("Confluence space %s: fetched %d pages (total so far %d)", space, len(all_pages), len(all_pages))
        if max_pages and len(all_pages) >= max_pages:
            break

    # Cache
    if cache_dir and all_pages:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for pg in all_pages:
                pid = pg.get("id", "unknown")
                (cache_dir / f"{pid}.json").write_text(json.dumps(pg, indent=2), errors="replace")
            (cache_dir / ".confluence_index.json").write_text(json.dumps({
                "base_url": base_url,
                "spaces": sorted(spaces),
                "count": len(all_pages),
                "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }, indent=2))
        except Exception as e:
            log.debug("Confluence cache write failed: %s", e)

    return all_pages


def ingest_confluence_crawl(src: SourceConfig, domain: str) -> Iterable[Chunk]:
    opts = src.options
    base_url = src.url or opts.get("base_url") or opts.get("url") or "https://e3sm.atlassian.net/wiki"
    spaces: list[str] = opts.get("spaces") or opts.get("spaceKeys") or []
    if not spaces:
        # try single spaceKey
        sk = opts.get("spaceKey") or opts.get("space") or src.options.get("space")
        if sk:
            spaces = [sk]
        elif "DOC" in (src.name or ""):
            spaces = ["DOC"]
        elif "ET" in (src.name or ""):
            spaces = ["ET"]
        else:
            spaces = ["DOC", "ET"]
    if isinstance(spaces, str):
        spaces = [s.strip() for s in spaces.split(",") if s.strip()]

    max_pages = int(opts.get("max_pages", opts.get("limit", 1000)))
    delay = float(opts.get("delay", opts.get("crawl_delay", 0.25)))
    cache_dir = src.local_path
    refresh = bool(opts.get("refresh") or opts.get("force_refresh"))

    log.info("Confluence ingest %s: base=%s spaces=%s max_pages=%s -> %s", src.name, base_url, spaces, max_pages, cache_dir)
    pages = fetch_space_pages(base_url, spaces, max_pages=max_pages, delay=delay, cache_dir=cache_dir, refresh=refresh)
    if not pages:
        log.warning("Confluence %s: no pages fetched (check auth/permissions for %s)", src.name, spaces)
        return

    # Curation: exclude legacy feature-tracking pages (W-prefixed) unless explicitly kept
    exclude_titles = opts.get("exclude_titles") or []
    exclude_title_re = opts.get("exclude_title_re") or r"^W\d+[\s\-_:]|Performance Phase 1$|Verification Phase 1$|Validation Phase 1$|Checklist for the Code Review"
    _exclude_re = re.compile(exclude_title_re) if exclude_title_re else None

    version = time.strftime("%Y-%m-%d")
    skipped_legacy = 0
    for pg in pages:
        pid = pg.get("id")
        title = pg.get("title", f"Confluence {pid}").strip()
        space_key = (pg.get("space") or {}).get("key") or spaces[0] if spaces else ""
        # Curate: skip legacy tracking pages
        if _exclude_re and _exclude_re.search(title):
            skipped_legacy += 1
            continue
        if exclude_titles and any(pat.lower() in title.lower() for pat in exclude_titles):
            skipped_legacy += 1
            continue
        webui = (pg.get("_links") or {}).get("webui", "")
        # Build full URL
        if webui.startswith("/"):
            url = base_url.rstrip("/") + webui
        elif webui.startswith("http"):
            url = webui
        else:
            url = f"{base_url.rstrip('/')}/spaces/{space_key}/pages/{pid}/{urllib.parse.quote(title.replace(' ', '+'))}"

        # Ancestors for breadcrumb
        ancestors = [a.get("title", "") for a in (pg.get("ancestors") or []) if a.get("title")]
        # Body
        body_view = ((pg.get("body") or {}).get("view") or {}).get("value", "")
        if not body_view:
            continue

        # Skip very old template pages with no content
        if len(body_view) < 100:
            continue

        lines = _html_to_markdown_lines(title, body_view, ancestors)
        if not lines or len("\n".join(lines)) < 80:
            continue

        # Path for citation: confluence/<SPACE>/<id>-<slug>
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", title)[:60].strip("-").lower() or pid
        path = f"confluence/{space_key}/{pid}-{slug}.html"

        # Version from page version.when
        ver_when = ((pg.get("version") or {}).get("when") or "")[:10]
        page_version = ver_when or version

        spans = split_markdown(lines, title)
        for sp in spans:
            body = "\n".join(lines[sp.start - 1 : sp.end]).strip()
            if not body or len(body) < 60:
                continue
            from ..chunking import enrich_text
            enriched = enrich_text(path, sp.title, body)
            # Add space label to help retrieval
            if space_key == "DOC":
                enriched = f"[E3SM Documentation] {enriched}"
            elif space_key == "ET":
                enriched = f"[E3SM Tutorial] {enriched}"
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
                version=page_version,
                acl_group=src.acl_group,
                meta={"confluence_id": pid, "space": space_key, "ancestors": ancestors[:5]},
            )
    if skipped_legacy:
        log.info("Confluence %s: skipped %d legacy pages via exclude_titles", src.name, skipped_legacy)
