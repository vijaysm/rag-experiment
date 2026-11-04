"""Confluence: snapshot pages to Markdown, then index them with page citations.

Two steps, so the index can be rebuilt offline and the snapshot can come from
anywhere that can read the wiki:

1. Snapshot (`kb confluence fetch`): pull pages from the Confluence REST API
   (Cloud: e3sm.atlassian.net with an email + API token; Data Center: a
   personal access token) and write one Markdown file per page:

       <local_path>/<SPACE>/<page_id>.md

   Each file starts with YAML front matter that holds everything needed to
   cite the page: id, title, space key and name, page URL, version number,
   last-modified date, ancestor titles and labels. A snapshot made another way
   (for example through the Atlassian MCP connector) only has to follow the
   same layout.

2. Ingest (`kb ingest --only <source>`): one chunk per heading section. Every
   chunk keeps the page URL and a citation such as
   `Confluence DOC: "Installing MOAB for E3SM" (v41, 2026-07-22)`,
   so answers, evals and fine-tuning examples can always point at the page.

Wiki content is usually not public: give the source an `acl_group` other than
`public` (e.g. `e3sm-internal`) and list it in KB_ACL_GROUPS only for users
who may see it.
"""

from __future__ import annotations

import base64
import html
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import yaml

from ..chunking import Chunk, split_markdown
from ..config import SourceConfig

log = logging.getLogger(__name__)

UA = "kb-assistant/0.1 (E3SM knowledge assistant)"
FRONT = "---"


# ---- citation ----------------------------------------------------------------

def page_citation(meta: dict) -> str:
    """'Confluence DOC: "Title" (v12, 2025-12-04)'."""
    bits = []
    if meta.get("version"):
        bits.append(f"v{meta['version']}")
    if meta.get("last_modified"):
        bits.append(str(meta["last_modified"])[:10])
    when = f" ({', '.join(bits)})" if bits else ""
    return f'Confluence {meta.get("space_key", "?")}: "{meta.get("title", "")}"{when}'


# ---- snapshot files ----------------------------------------------------------

def write_page(root: Path, meta: dict, body_md: str) -> Path:
    """Write one page as <root>/<SPACE>/<id>.md with citation front matter."""
    path = Path(root) / meta["space_key"] / f"{meta['id']}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    path.write_text(f"{FRONT}\n{head}\n{FRONT}\n{body_md.strip()}\n")
    return path


def read_page(path: Path) -> tuple[dict, list[str], int]:
    """Return (front matter, body lines, line number of the first body line)."""
    lines = Path(path).read_text(errors="replace").splitlines()
    if not lines or lines[0].strip() != FRONT:
        return {}, lines, 1
    for i in range(1, len(lines)):
        if lines[i].strip() == FRONT:
            meta = yaml.safe_load("\n".join(lines[1:i])) or {}
            return meta, lines[i + 1 :], i + 2
    return {}, lines, 1


def snapshot_version(root: Path, space_key: str, page_id: str) -> int | None:
    p = Path(root) / space_key / f"{page_id}.md"
    if not p.exists():
        return None
    meta, _, _ = read_page(p)
    return meta.get("version")


# ---- ingest ------------------------------------------------------------------

def ingest_confluence(src: SourceConfig, domain: str):
    root = src.local_path
    if not root.exists():
        return
    spaces = set(src.options.get("spaces") or [])
    for path in sorted(root.rglob("*.md")):
        meta, body, first = read_page(path)
        if not meta.get("url") or not meta.get("title"):
            log.warning("skipping %s: no url/title front matter, so it cannot be cited", path)
            continue
        if spaces and meta.get("space_key") not in spaces:
            continue
        cite = page_citation(meta)
        trail = " > ".join([*(meta.get("ancestors") or []), meta["title"]])
        rel = path.relative_to(root).as_posix()
        for sp in split_markdown(body, meta["title"]):
            text = "\n".join(body[sp.start - 1 : sp.end]).strip()
            if len(text) < 40:
                continue
            section = sp.title.split(" > ", 1)[1] if " > " in sp.title else ""
            section = re.sub(r"\*\*|`", "", section).strip()
            title = f"{meta.get('space_key')}: {trail}" + (f" > {section}" if section else "")
            yield Chunk(
                domain=domain,
                source=src.name,
                kind="wiki",
                path=rel,
                title=title,
                text=text,
                start_line=sp.start + first - 1,
                end_line=sp.end + first - 1,
                url=meta["url"],
                version=f"v{meta['version']}" if meta.get("version") else "",
                acl_group=src.acl_group,
                meta={
                    "citation": cite + (f", section \"{section}\"" if section else ""),
                    "page_id": str(meta.get("id", "")),
                    "space_key": meta.get("space_key", ""),
                    "space_name": meta.get("space_name", ""),
                    "page_title": meta["title"],
                    "last_modified": str(meta.get("last_modified", "")),
                    "labels": meta.get("labels") or [],
                },
            )


# ---- HTML -> Markdown (stdlib only) --------------------------------------------

class _Html2Md(HTMLParser):
    """Small converter for Confluence 'view' HTML: headings, paragraphs, lists,
    code blocks, tables and links. Good enough for retrieval; not a renderer."""

    BLOCK = {"p", "div", "br", "tr", "table", "ul", "ol", "pre", "blockquote", "section"}

    def __init__(self, base_url: str = ""):
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.out: list[str] = []
        self.lists: list[str] = []
        self.pre = 0
        self.skip = 0
        self.href: str | None = None
        self.cell = False

    def _nl(self, n: int = 1):
        cur = "".join(self.out[-3:])
        need = n - (len(cur) - len(cur.rstrip("\n")))
        if self.out and need > 0:
            self.out.append("\n" * need)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style"):
            self.skip += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self._nl(2)
            self.out.append("#" * int(tag[1]) + " ")
        elif tag == "pre":
            self._nl(2)
            self.out.append("```\n")
            self.pre += 1
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("ul", "ol"):
            self.lists.append(tag)
            self._nl()
        elif tag == "li":
            self._nl()
            self.out.append("  " * (len(self.lists) - 1) + ("1. " if self.lists[-1:] == ["ol"] else "- "))
        elif tag in ("td", "th"):
            self.out.append("| ")
            self.cell = True
        elif tag == "a":
            self.href = a.get("href")
            self.out.append("[")
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("p", "div", "tr", "table", "blockquote", "section"):
            self._nl(2 if tag in ("p", "table") else 1)
        elif tag == "br":
            self.out.append("\n")
        elif tag == "img" and a.get("alt"):
            self.out.append(f"[image: {a['alt']}]")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        elif re.fullmatch(r"h[1-6]", tag):
            self._nl(2)
        elif tag == "pre":
            self._nl()
            self.out.append("```")
            self._nl(2)
            self.pre = max(0, self.pre - 1)
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in ("ul", "ol"):
            if self.lists:
                self.lists.pop()
            self._nl(2 if not self.lists else 1)
        elif tag in ("td", "th"):
            self.out.append(" ")
        elif tag == "tr":
            self.out.append("|")
            self._nl()
        elif tag == "a":
            href = self.href or ""
            if href and not href.startswith(("http", "mailto:", "#")):
                href = urllib.parse.urljoin(self.base, href)
            self.out.append(f"]({href})" if href and not href.startswith("#") else "]")
            self.href = None
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("p", "div", "table", "blockquote", "section"):
            self._nl(2 if tag in ("p", "table") else 1)

    def handle_data(self, data):
        if self.skip:
            return
        if self.pre:
            self.out.append(data)
        else:
            self.out.append(re.sub(r"\s+", " ", data))

    def markdown(self) -> str:
        text = "".join(self.out)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"\[\]\([^)]*\)", "", text)  # empty links
        return text.strip()


def html_to_markdown(body: str, base_url: str = "") -> str:
    p = _Html2Md(base_url)
    p.feed(html.unescape(body) if "&lt;" in body and "<" not in body else body)
    p.close()
    return p.markdown()


# ---- REST fetch --------------------------------------------------------------

def _auth_header() -> dict:
    """Cloud: CONFLUENCE_EMAIL + CONFLUENCE_API_TOKEN (basic). Data Center: CONFLUENCE_PAT."""
    if os.environ.get("CONFLUENCE_PAT"):
        return {"Authorization": f"Bearer {os.environ['CONFLUENCE_PAT']}"}
    email, token = os.environ.get("CONFLUENCE_EMAIL"), os.environ.get("CONFLUENCE_API_TOKEN")
    if email and token:
        raw = base64.b64encode(f"{email}:{token}".encode()).decode()
        return {"Authorization": f"Basic {raw}"}
    return {}


def _get(url: str, headers: dict, tries: int = 4) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json", **headers})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt + 1 < tries:
                time.sleep(int(e.headers.get("Retry-After", 2 ** (attempt + 1))))
                continue
            raise
    raise RuntimeError("unreachable")


def build_cql(src: SourceConfig) -> str:
    if src.options.get("cql"):
        return src.options["cql"]
    spaces = src.options.get("spaces") or []
    if not spaces:
        raise ValueError(f"confluence source {src.name!r} needs `spaces` or `cql`")
    keys = ",".join(f'"{s}"' for s in spaces)
    return f"type = page AND space in ({keys}) ORDER BY lastmodified DESC"


def page_from_api(r: dict, wiki_base: str) -> tuple[dict, str]:
    """Map a REST v1 content object (expanded) to (front matter, markdown body)."""
    links = r.get("_links", {})
    space = r.get("space") or {}
    version = r.get("version") or {}
    meta = {
        "id": str(r["id"]),
        "title": r.get("title", ""),
        "space_key": space.get("key", "") or (r.get("_expandable", {}).get("space", "").rsplit("/", 1)[-1]),
        "space_name": space.get("name", ""),
        "url": wiki_base.rstrip("/") + links.get("webui", f"/pages/viewpage.action?pageId={r['id']}"),
        "version": version.get("number"),
        "last_modified": version.get("when", ""),
        "ancestors": [a.get("title", "") for a in r.get("ancestors") or []],
        "labels": [lb["name"] for lb in (r.get("metadata", {}).get("labels", {}).get("results") or [])],
    }
    body = (r.get("body", {}).get("view") or r.get("body", {}).get("export_view") or {}).get("value", "")
    return meta, html_to_markdown(body, wiki_base)


def page_from_mcp(data: dict, wiki_base: str, spaces: dict[str, tuple[str, str]],
                  ancestors: list[str] | None = None) -> tuple[dict, str]:
    """Map an Atlassian MCP `getConfluenceContent` result (markdown, detail=full)
    to (front matter, markdown body). `spaces` maps spaceId -> (key, name)."""
    d = data.get("data", data)
    key, name = spaces.get(str(d.get("spaceId")), ("", ""))
    ver = (d.get("metadata") or {}).get("version") or {}
    meta = {
        "id": str(d["id"]),
        "title": d.get("title", ""),
        "space_key": key,
        "space_name": name,
        # /spaces/<KEY>/pages/<id> resolves without the title slug.
        "url": f"{wiki_base.rstrip('/')}/spaces/{key}/pages/{d['id']}",
        "version": ver.get("number"),
        "last_modified": ver.get("createdAt", ""),
        "ancestors": ancestors or [],
        "labels": [],
    }
    return meta, unescape_markdown((d.get("body") or {}).get("value", ""))


_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!<>|~])")


def unescape_markdown(md: str) -> str:
    """Drop Markdown backslash escapes outside code fences (`MOAB\\_ROOT` -> `MOAB_ROOT`)
    so identifiers match keyword search."""
    out, fence = [], False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        out.append(line if fence else _MD_ESCAPE.sub(r"\1", line))
    return "\n".join(out)


def fetch_confluence(src: SourceConfig, max_pages: int | None = None, since: str | None = None) -> dict:
    """Snapshot pages matching the source's spaces/cql. Unchanged versions are skipped."""
    base = (src.url or "").rstrip("/")
    if not base:
        raise ValueError(f"confluence source {src.name!r} needs `url` (e.g. https://e3sm.atlassian.net/wiki)")
    headers = _auth_header()
    if not headers:
        log.warning("no CONFLUENCE_EMAIL/CONFLUENCE_API_TOKEN or CONFLUENCE_PAT set: only anonymous pages will be visible")
    cql = build_cql(src)
    if since:
        cql = re.sub(r"(?i)\s+ORDER BY.*$", "", cql) + f' AND lastmodified >= "{since}"'
    expand = "body.view,version,space,ancestors,metadata.labels"
    limit = 25
    url = f"{base}/rest/api/content/search?" + urllib.parse.urlencode(
        {"cql": cql, "limit": limit, "expand": expand})
    stats = {"seen": 0, "written": 0, "unchanged": 0}
    while url:
        data = _get(url, headers)
        for r in data.get("results", []):
            stats["seen"] += 1
            sp = (r.get("space") or {}).get("key", "")
            ver = (r.get("version") or {}).get("number")
            if ver is not None and snapshot_version(src.local_path, sp, str(r["id"])) == ver:
                stats["unchanged"] += 1
            else:
                meta, body = page_from_api(r, base)
                write_page(src.local_path, meta, body)
                stats["written"] += 1
            if max_pages and stats["seen"] >= max_pages:
                return stats
        nxt = data.get("_links", {}).get("next")
        url = next_url(base, nxt)
    return stats


def next_url(base: str, nxt: str | None) -> str | None:
    """`_links.next` is relative to the wiki context path (e.g. /wiki on Cloud)."""
    if not nxt:
        return None
    if nxt.startswith("http"):
        return nxt
    ctx = urllib.parse.urlparse(base).path.rstrip("/")  # "/wiki" or ""
    root = base[: len(base) - len(ctx)] if ctx else base
    return root + (nxt if ctx and nxt.startswith(ctx + "/") else ctx + nxt)
