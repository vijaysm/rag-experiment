"""Published Doxygen documentation links, harvested from the site's search index.

Doxygen anchors are hashes that cannot be recomputed locally, so links come only from
the index the site itself serves (search/searchdata.js and search/<section>_<n>.js).
A symbol the index does not list gets no URL.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

SECTIONS = ("classes", "namespaces", "files", "functions", "pages")
KINDS = ("imoab_c", "imoab_fortran", "class", "member", "file", "page")

_VERSION_RE = re.compile(r'projectnumber">\(version(?:&nbsp;|&#160;|\s)+([\w.\-]+)\)')
_OBJ_RE = r"var\s+%s\s*=\s*\{(.*?)\}\s*;"
_PAIR_RE = re.compile(r'(\d+)\s*:\s*"([^"]*)"')


@dataclass(frozen=True)
class ApiDocEntry:
    symbol: str
    section: str
    scope: str
    url: str
    descriptor: str


def _js_object(text: str, name: str) -> dict[int, str]:
    m = re.search(_OBJ_RE % name, text, re.S)
    return {int(k): v for k, v in _PAIR_RE.findall(m.group(1))} if m else {}


def section_files(searchdata: str, wanted=SECTIONS) -> list[str]:
    """File names (`functions_3.js`, `functions_1b.js`) the index declares for the wanted sections.

    Doxygen numbers a section's files in hexadecimal.
    """
    names = _js_object(searchdata, "indexSectionNames")
    content = _js_object(searchdata, "indexSectionsWithContent")
    out = []
    for n, section in sorted(names.items()):
        if section in wanted:
            out.extend(f"{section}_{i:x}.js" for i in range(len(content.get(n, ""))))
    return out


def _parse_js(s: str, i: int = 0):
    """Parse a JS literal made of nested arrays, single-quoted strings and integers."""
    while s[i].isspace():
        i += 1
    if s[i] == "[":
        items, i = [], i + 1
        while True:
            while s[i].isspace() or s[i] == ",":
                i += 1
            if s[i] == "]":
                return items, i + 1
            item, i = _parse_js(s, i)
            items.append(item)
    if s[i] == "'":
        out, i = [], i + 1
        while s[i] != "'":
            if s[i] == "\\":
                i += 1
            out.append(s[i])
            i += 1
        return "".join(out), i + 1
    m = re.compile(r"-?\d+").match(s, i)
    if not m:
        raise ValueError(f"unexpected {s[i]!r} at {i}")
    return int(m.group()), m.end()


def parse_search_file(text: str, section: str, base_url: str, count_skipped: bool = False):
    """Entries of one search/<section>_<n>.js file; one per distinct (symbol, url)."""
    base = base_url.rstrip("/") + "/"
    entries: list[ApiDocEntry] = []
    seen: set[tuple[str, str]] = set()
    skipped = 0
    start = text.find("var searchData")
    body = text[text.find("[", start) + 1 :] if start >= 0 else ""
    for line in body.splitlines():
        line = line.strip().rstrip(",")
        if not line.startswith("['"):
            continue
        try:
            (_key, payload), _ = _parse_js(line)
            name, targets = payload[0], payload[1:]
            parsed = [(t[0], t[2]) for t in targets]
            if not isinstance(name, str) or not all(isinstance(x, str) for t in parsed for x in t):
                raise ValueError("unexpected entry shape")
        except (ValueError, IndexError, TypeError):
            skipped += 1
            continue
        symbol = html.unescape(name)
        for target, descriptor in parsed:
            url = base + re.sub(r"^(\.\./)+", "", target)
            if (symbol, url) in seen:
                continue
            seen.add((symbol, url))
            desc = html.unescape(descriptor)
            entries.append(ApiDocEntry(symbol, section, desc, url, desc))
    return (entries, skipped) if count_skipped else entries


def fetch_apidocs(base_url: str, cache_dir: Path, opener=urllib.request.urlopen) -> dict:
    """Download the search index into cache_dir and write manifest.json."""
    base = base_url.rstrip("/") + "/"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def get(rel: str) -> bytes:
        with_ctx = opener(base + rel, timeout=60)
        try:
            return with_ctx.read()
        finally:
            close = getattr(with_ctx, "close", None)
            if close:
                close()

    index_html = get("index.html")
    searchdata = get("search/searchdata.js")
    (cache_dir / "index.html").write_bytes(index_html)
    (cache_dir / "searchdata.js").write_bytes(searchdata)
    m = _VERSION_RE.search(index_html.decode("utf-8", "replace"))
    manifest = {
        "base_url": base,
        "version": m.group(1) if m else "unknown",
        "fetched_files": [],
        "missing": [],
        "sha256": {},
    }
    for name in section_files(searchdata.decode("utf-8", "replace")):
        try:
            data = get("search/" + name)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            manifest["missing"].append(name)
            continue
        (cache_dir / name).write_bytes(data)
        manifest["fetched_files"].append(name)
        manifest["sha256"][name] = hashlib.sha256(data).hexdigest()
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


@dataclass
class ApiDocIndex:
    version: str = ""
    base_url: str = ""
    available: bool = False
    entries: list[ApiDocEntry] = field(default_factory=list)
    skipped: int = 0

    def __post_init__(self):
        self._by_symbol: dict[str, list[ApiDocEntry]] = {}
        for e in self.entries:
            self._by_symbol.setdefault(e.symbol.lower(), []).append(e)

    @classmethod
    def load(cls, cache_dir: Path | None) -> "ApiDocIndex":
        cache_dir = Path(cache_dir) if cache_dir else None
        if not cache_dir or not (cache_dir / "manifest.json").is_file() or not (cache_dir / "searchdata.js").is_file():
            return cls()
        manifest = json.loads((cache_dir / "manifest.json").read_text())
        base = manifest["base_url"]
        entries, skipped = [], 0
        for name in section_files((cache_dir / "searchdata.js").read_text(errors="replace")):
            path = cache_dir / name
            if not path.is_file():
                continue
            got, bad = parse_search_file(path.read_text(errors="replace"), name.rsplit("_", 1)[0], base, True)
            entries.extend(got)
            skipped += bad
        return cls(manifest.get("version", "unknown"), base, True, entries, skipped)

    def lookup(self, symbol: str) -> list[ApiDocEntry]:
        return list(self._by_symbol.get(symbol.lower(), []))

    def resolve(self, symbol: str, kind: str, scope: str = "") -> tuple[str | None, str]:
        """(url, "") when the published index lists the symbol, else (None, reason)."""
        if kind not in KINDS:
            raise ValueError(f"unknown api doc kind {kind!r}")
        if not self.available:
            return None, "api docs cache missing"
        cands = self._by_symbol.get(symbol.lower(), [])
        if kind == "page":
            cands = [e for e in self.entries if e.section == "pages" and _page_id(e.url) == symbol]
        elif kind == "imoab_c":
            cands = [
                e for e in cands
                if e.section == "functions" and e.symbol == symbol and not e.descriptor.startswith("imoab::")
            ]
        elif kind == "imoab_fortran":
            cands = [e for e in cands if e.section == "functions" and e.descriptor.startswith("imoab::")]
        elif kind == "class":
            cands = [
                e for e in cands
                if e.section == "classes" and e.symbol == symbol and (not scope or e.scope == scope)
            ]
        elif kind == "member":
            pat = re.compile(re.escape(f"{scope}::{symbol}") + r"(?!\w)")
            cands = [e for e in cands if e.section == "functions" and pat.match(e.descriptor)]
        elif kind == "file":
            cands = [e for e in cands if e.section == "files" and e.symbol == symbol]
            if len({e.url for e in cands}) > 1:
                return None, f"ambiguous in published docs {self.version}"
        if not cands:
            return None, f"not in published docs {self.version}"
        return cands[0].url, ""


def _page_id(url: str) -> str:
    return url.rsplit("/", 1)[-1].split("#")[0].removesuffix(".html")
