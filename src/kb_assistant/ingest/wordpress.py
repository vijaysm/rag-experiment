"""WordPress: import a WXR export to Markdown, then index it with permalink citations.

Sites behind a bot challenge (Cloudflare) cannot be crawled, but a site admin can
export everything from Tools -> Export as one WXR XML file. Two steps, like the
Confluence source:

1. Import (`kb wordpress import --file export.xml`): keep published pages and
   posts that match the source's selection rules and write one Markdown file per
   item to <local_path>/<page|post>/<post_id>.md. The front matter holds what is
   needed to cite it (title, permalink, dates, categories) plus the license the
   source declares, so downstream fine-tuning can filter on `license_tier`.

2. Ingest (`kb ingest --only <source>`): one chunk per heading section, each
   carrying the permalink and a citation such as
   `SIGMA post: "Building MOAB" (modified 2024-05-01)`.

Selection (source options; all optional):
  pages:             URL path prefixes of pages to keep, e.g. ["/moab-library/"]
  categories_always: keep a post with any of these categories
  categories_any:    keep a post with any of these ...
  categories_none:   ... unless it also has one of these (and none of `always`)

The XML is parsed with the standard library, which does not resolve external
entities; exports with a DOCTYPE are refused.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

import yaml

from ..chunking import Chunk, split_markdown
from ..config import SourceConfig
from .confluence import FRONT, html_to_markdown, read_page

log = logging.getLogger(__name__)

NS = {
    "wp": "http://wordpress.org/export/1.2/",
    "content": "http://purl.org/rss/1.0/modules/content/",
}

# Shortcodes are stripped by name only: a generic [word] pattern would also eat
# C code (a[i]) and prose. Wrapping shortcodes keep their inner text.
WRAPPING_SHORTCODES = ("caption",)
DROPPED_SHORTCODES = ("foogallery", "gallery", "embed", "playlist", "video", "audio")

_BLOCK = re.compile(
    r"</?(p|h[1-6]|ul|ol|li|dl|dt|dd|pre|div|blockquote|table|thead|tbody|tr|td|th|hr|figure"
    r"|figcaption|section)\b", re.I)


# ---- parse -------------------------------------------------------------------

def parse_wxr(path: Path) -> list[dict]:
    """Published pages and posts from a WXR export."""
    raw = Path(path).read_bytes()
    if b"<!DOCTYPE" in raw[:4096].upper():
        raise ValueError(f"{path}: WXR exports have no DOCTYPE; refusing to parse")
    channel = ET.fromstring(raw).find("channel")
    site = (channel.findtext("title") or "").strip()
    items = []
    for it in channel.findall("item"):
        ptype = it.findtext("wp:post_type", namespaces=NS)
        if ptype not in ("page", "post") or it.findtext("wp:status", namespaces=NS) != "publish":
            continue
        cats = []
        for c in it.findall("category"):
            if c.get("domain") == "category" and c.text and c.text not in cats:
                cats.append(c.text)
        items.append({
            "id": (it.findtext("wp:post_id", namespaces=NS) or "").strip(),
            "type": ptype,
            "title": (it.findtext("title") or "").strip(),
            "url": (it.findtext("link") or "").strip(),
            "date": it.findtext("wp:post_date", namespaces=NS) or "",
            "modified": it.findtext("wp:post_modified", namespaces=NS) or "",
            "categories": cats,
            "site": site,
            "html": it.findtext("content:encoded", namespaces=NS) or "",
        })
    return items


def selected(item: dict, opts: dict) -> bool:
    if item["type"] == "page":
        path = urlparse(item["url"]).path or "/"
        return any(path.startswith(p) for p in opts.get("pages") or [])
    cats = set(item["categories"])
    if cats & set(opts.get("categories_always") or []):
        return True
    return bool(cats & set(opts.get("categories_any") or [])) and \
        not cats & set(opts.get("categories_none") or [])


# ---- HTML cleanup --------------------------------------------------------------

def _autop(html: str) -> str:
    """Minimal wpautop: blank lines separate paragraphs, single newlines are <br>,
    lines holding block tags are left alone. <pre> must already be protected."""
    out = []
    for block in re.split(r"\n\s*\n", html):
        para: list[str] = []
        for line in block.split("\n"):
            if not line.strip():
                continue
            if _BLOCK.search(line) or line.strip().startswith("\0PRE"):
                if para:
                    out.append("<p>" + "<br />".join(para) + "</p>")
                    para = []
                out.append(line)
            else:
                para.append(line.strip())
        if para:
            out.append("<p>" + "<br />".join(para) + "</p>")
    return "\n".join(out)


def wp_to_markdown(html: str, base_url: str = "") -> str:
    pres: list[str] = []

    def _keep(m):
        pres.append(m.group(0))
        return f"\0PRE{len(pres) - 1}\0"

    text = re.sub(r"(?is)<pre\b.*?</pre>", _keep, html)
    text = re.sub(r"<!--\s*/?wp:.*?-->", "", text, flags=re.S)
    for name in WRAPPING_SHORTCODES:
        text = re.sub(rf"(?s)\[{name}\b[^\]]*\](.*?)\[/{name}\]", r"\1", text)
    for name in DROPPED_SHORTCODES:
        text = re.sub(rf"(?s)\[{name}\b[^\]]*\](?:.*?\[/{name}\])?", "", text)
    text = _autop(text)
    text = re.sub(r"\0PRE(\d+)\0", lambda m: pres[int(m.group(1))], text)
    return html_to_markdown(text, base_url)


# ---- topic filter ----------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s")
_LABEL = re.compile(r"^\*\*[^*]+\*\*:?\s*$")  # a bold line used as a sub-heading
_ITEM = re.compile(r"^(\s*)(?:[-*+]|\d+\.)(?:\s|$)")
_LABEL_LEVEL = 7  # below every real heading


def _blocks(lines: list[str]):
    """Split Markdown into (kind, lines, level_or_indent) blocks."""
    i = 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip())
        if not line.strip():
            yield "blank", [line], 0
            i += 1
        elif line.lstrip().startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].lstrip().startswith("```"):
                j += 1
            yield "fence", lines[i : j + 1], indent
            i = j + 1
        elif m := _HEADING.match(line):
            yield "heading", [line], len(m.group(1))
            i += 1
        elif _LABEL.match(line.strip()):
            yield "heading", [line], _LABEL_LEVEL
            i += 1
        elif _ITEM.match(line):
            yield "item", [line], indent
            i += 1
        else:
            j = i + 1
            while j < len(lines) and lines[j].strip() and not (
                    _HEADING.match(lines[j]) or _ITEM.match(lines[j])
                    or lines[j].lstrip().startswith("```") or _LABEL.match(lines[j].strip())):
                j += 1
            yield "para", lines[i:j], indent
            i = j


def filter_topics(md: str, drop: list[str], keep: list[str]) -> str:
    """Remove headed sections, list items and paragraphs about other topics.

    A block that names a `drop` topic (whole word, any case) and no `keep` topic
    is removed. A heading (or a bold line used as one) takes its section with
    it, up to the next heading of the same or higher level; a list item takes
    its nested items. Fenced code is never inspected: it stays or goes with the
    section or item around it."""
    if not drop:
        return md

    def _words(ws):
        return re.compile(r"\b(?:" + "|".join(map(re.escape, ws)) + r")\b", re.I) if ws else None

    drop_re, keep_re = _words(drop), _words(keep)

    def off_topic(text: str) -> bool:
        return bool(drop_re.search(text)) and not (keep_re and keep_re.search(text))

    out: list[str] = []
    skip_level = None   # level of the heading whose section is being dropped
    skip_indent = None  # indent of the list item being dropped
    for kind, lines, n in _blocks(md.split("\n")):
        if kind == "heading":
            if skip_level is not None and n > skip_level:
                continue
            skip_indent = None
            skip_level = n if off_topic(lines[0]) else None
            if skip_level is None:
                out.extend(lines)
            continue
        if skip_level is not None:
            continue
        if kind == "blank":
            out.extend(lines)
            continue
        if skip_indent is not None:
            if n > skip_indent:
                continue  # nested under the dropped item
            skip_indent = None
        if kind == "item" and off_topic(lines[0]):
            skip_indent = n
        elif kind == "para" and off_topic(" ".join(lines)):
            pass
        else:
            out.extend(lines)
    return "\n".join(out)


# ---- snapshot -------------------------------------------------------------------

def page_citation(meta: dict) -> str:
    when = f" (modified {str(meta['modified'])[:10]})" if meta.get("modified") else ""
    return f'{meta.get("site") or "WordPress"} {meta.get("type", "page")}: "{meta.get("title", "")}"{when}'


def import_wxr(src: SourceConfig, xml_path: Path) -> dict:
    """Write selected items to <local_path>/<type>/<id>.md; drop files no longer selected."""
    opts = src.options
    root = Path(src.local_path)
    items = parse_wxr(xml_path)
    keep, written, unchanged = set(), 0, 0
    for it in items:
        if not selected(it, opts) or not it["url"] or not it["title"]:
            continue
        meta = {k: it[k] for k in ("id", "type", "title", "url", "site", "date", "modified", "categories")}
        for k in ("license", "license_tier", "license_note"):
            if opts.get(k):
                meta[k] = opts[k]
        path = root / it["type"] / f"{it['id']}.md"
        keep.add(path)
        head = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
        body = filter_topics(wp_to_markdown(it["html"], src.url),
                             opts.get("drop_topics") or [], opts.get("keep_topics") or [])
        content = f"{FRONT}\n{head}\n{FRONT}\n{body.strip()}\n"
        if path.exists() and path.read_text() == content:
            unchanged += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        written += 1
    stats = {"items": len(items), "selected": len(keep), "written": written, "unchanged": unchanged}
    stale = [p for p in root.glob("*/*.md") if p not in keep] if root.exists() else []
    for p in stale:
        p.unlink()
    if stale:
        stats["removed"] = len(stale)
    return stats


# ---- ingest --------------------------------------------------------------------

def ingest_wordpress(src: SourceConfig, domain: str):
    root = Path(src.local_path)
    if not root.exists():
        return
    for path in sorted(root.glob("*/*.md")):
        meta, body, first = read_page(path)
        if not meta.get("url") or not meta.get("title"):
            log.warning("skipping %s: no url/title front matter, so it cannot be cited", path)
            continue
        cite = page_citation(meta)
        site = meta.get("site") or "WordPress"
        rel = path.relative_to(root).as_posix()
        for sp in split_markdown(body, meta["title"]):
            text = "\n".join(body[sp.start - 1 : sp.end]).strip()
            if len(text) < 40:
                continue
            section = sp.title.split(" > ", 1)[1] if " > " in sp.title else ""
            section = re.sub(r"\*\*|`", "", section).strip()
            yield Chunk(
                domain=domain,
                source=src.name,
                kind="doc",
                path=rel,
                title=f"{site}: {meta['title']}" + (f" > {section}" if section else ""),
                text=text,
                start_line=sp.start + first - 1,
                end_line=sp.end + first - 1,
                url=meta["url"],
                version=str(meta.get("modified", ""))[:10],
                acl_group=src.acl_group,
                meta={
                    "citation": cite + (f', section "{section}"' if section else ""),
                    "post_id": str(meta.get("id", "")),
                    "post_type": meta.get("type", ""),
                    "categories": meta.get("categories") or [],
                    "license": meta.get("license", ""),
                    "license_tier": meta.get("license_tier", ""),
                },
            )
