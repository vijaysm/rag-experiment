"""Publications: build a citable catalog of papers, then index it.

Google Scholar has no API and its terms forbid automated crawling (it also
CAPTCHAs scripts), so the catalog is built from open scholarly indexes that
return the same literature with DOIs and abstracts:

* OpenAlex (https://openalex.org): free, no key; search "E3SM" etc.; gives
  abstracts and open-access PDF links.
* BibTeX import: export your Google Scholar library (or any reference manager)
  as .bib; entries are matched to OpenAlex by DOI or title to fill gaps.

Catalog = JSONL, one paper per line. Ingestion makes one chunk per paper
(citation + abstract) plus one chunk per PDF page when an open-access PDF was
downloaded. Every chunk carries a formatted citation and the DOI link.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from ..chunking import Chunk, _window
from ..config import SourceConfig
from .oa import license_tier, normalize_license, pdf_candidates, title_matches

log = logging.getLogger(__name__)

OPENALEX = "https://api.openalex.org/works"
UA = "kb-assistant/0.1 (E3SM knowledge assistant)"


# ---- formatting ---------------------------------------------------------------

def format_citation(p: dict) -> str:
    """'Golaz, J.-C. et al. (2019). Title. Venue. https://doi.org/...'"""
    authors = p.get("authors") or []
    if not authors:
        who = "Anon."
    elif len(authors) == 1:
        who = authors[0]
    elif len(authors) == 2:
        who = f"{authors[0]} and {authors[1]}"
    else:
        who = f"{authors[0]} et al."
    parts = [f"{who} ({p.get('year') or 'n.d.'}). {p.get('title', '').rstrip('.')}."]
    if p.get("venue"):
        parts.append(f"{p['venue']}.")
    if p.get("doi"):
        parts.append(doi_url(p["doi"]))
    elif p.get("landing_url"):
        parts.append(p["landing_url"])
    return " ".join(parts)


def doi_url(doi: str) -> str:
    doi = doi.strip()
    return doi if doi.startswith("http") else f"https://doi.org/{doi}"


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi.strip(), flags=re.I).lower()


def paper_key(p: dict) -> str:
    if p.get("doi"):
        return "doi:" + normalize_doi(p["doi"])
    return "title:" + re.sub(r"[^a-z0-9]+", " ", p.get("title", "").lower()).strip()


# ---- OpenAlex -----------------------------------------------------------------

def abstract_from_inverted(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = sorted((i, w) for w, idxs in inv.items() for i in idxs)
    return " ".join(w for _, w in pos)


def paper_from_openalex(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    best = w.get("best_oa_location") or {}
    return {
        "openalex_id": w.get("id", ""),
        "doi": normalize_doi(w.get("doi")),
        "title": w.get("display_name") or w.get("title") or "",
        "year": w.get("publication_year"),
        "authors": [a["author"]["display_name"] for a in w.get("authorships", [])
                    if a.get("author", {}).get("display_name")],
        "venue": src.get("display_name") or "",
        "abstract": abstract_from_inverted(w.get("abstract_inverted_index")),
        "pdf_url": best.get("pdf_url") or (w.get("open_access") or {}).get("oa_url") or "",
        "cited_by": w.get("cited_by_count", 0),
        "type": w.get("type", ""),
        "license": normalize_license(best.get("license")) if best.get("license") else "",
        "oa_status": (w.get("open_access") or {}).get("oa_status", ""),
        "landing_url": best.get("landing_page_url") or loc.get("landing_page_url") or "",
    }


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # network hiccup or 429
            if attempt == 3:
                raise
            log.warning("retrying %s after %s", url, e)
            time.sleep(2 ** attempt)
    return {}


def fetch_openalex(query: str, max_results: int = 200, since_year: int | None = None,
                   mailto: str | None = None) -> list[dict]:
    """Search OpenAlex (title, abstract and full text) and return catalog records."""
    papers, cursor = [], "*"
    filters = ["type:article|preprint|review|book-chapter|proceedings-article"]
    if since_year:
        filters.append(f"from_publication_date:{since_year}-01-01")
    while cursor and len(papers) < max_results:
        params = {"search": query, "filter": ",".join(filters), "per-page": "100",
                  "cursor": cursor, "sort": "cited_by_count:desc"}
        if mailto:
            params["mailto"] = mailto  # OpenAlex "polite pool"
        data = _get_json(f"{OPENALEX}?{urllib.parse.urlencode(params)}")
        results = data.get("results", [])
        if not results:
            break
        papers.extend(paper_from_openalex(w) for w in results)
        cursor = data.get("meta", {}).get("next_cursor")
    return papers[:max_results]


def lookup_openalex(p: dict, mailto: str | None = None) -> dict | None:
    """Find one paper by DOI, else by exact-ish title."""
    extra = f"&mailto={urllib.parse.quote(mailto)}" if mailto else ""
    if p.get("doi"):
        try:
            return paper_from_openalex(_get_json(f"{OPENALEX}/doi:{normalize_doi(p['doi'])}?{extra}"))
        except Exception:
            pass
    if p.get("title"):
        q = urllib.parse.quote(p["title"][:250])
        res = _get_json(f"{OPENALEX}?filter=title.search:{q}&per-page=1{extra}").get("results", [])
        if res:
            return paper_from_openalex(res[0])
    return None


# ---- BibTeX (e.g. Google Scholar export) ---------------------------------------

_BIB_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,]*),(.*?)\n\}\s*(?=@|\Z)", re.S)
_BIB_FIELD = re.compile(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)\s*,?", re.S)


def parse_bibtex(text: str) -> list[dict]:
    papers = []
    for m in _BIB_ENTRY.finditer(text.strip() + "\n"):
        fields = {k.lower(): re.sub(r"[{}\"]", "", v).strip() for k, v in _BIB_FIELD.findall(m.group(3))}
        authors = [" ".join(reversed([s.strip() for s in a.split(",", 1)])) if "," in a else a.strip()
                   for a in fields.get("author", "").split(" and ") if a.strip()]
        year = fields.get("year", "")
        papers.append({
            "bibkey": m.group(2).strip(),
            "doi": normalize_doi(fields.get("doi")),
            "title": " ".join(fields.get("title", "").split()),
            "year": int(year) if year.isdigit() else None,
            "authors": authors,
            "venue": fields.get("journal") or fields.get("booktitle") or fields.get("publisher", ""),
            "abstract": fields.get("abstract", ""),
            "pdf_url": "",
        })
    return papers


# ---- catalog ----------------------------------------------------------------------

def load_catalog(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def merge_into_catalog(path: Path, new: list[dict], prefer_new: bool = False) -> tuple[int, int]:
    """Add or update papers keyed by DOI (or normalized title). Returns (added, updated).

    By default existing values win and blanks are filled from the new record;
    prefer_new=True lets the new record's non-empty values win (curated seeds,
    license lookups). In a curated record, `field: null` removes the field, so a
    corrected reference (e.g. a wrong osti_id) does not linger in the catalog."""
    cat = {paper_key(p): p for p in load_catalog(path)}
    added = updated = 0
    for p in new:
        k = paper_key(p)
        if k in cat:
            if prefer_new:
                cat[k].update({f: v for f, v in p.items() if v not in (None, "", [], "unknown")})
                if p.get("curated"):
                    for f in [f for f, v in p.items() if v is None]:
                        cat[k].pop(f, None)
            else:  # keep existing values, fill blanks (an "unknown" license counts as blank)
                cat[k].update({f: v for f, v in p.items()
                               if v and (not cat[k].get(f) or cat[k].get(f) == "unknown")})
            updated += 1
        else:
            cat[k] = p
            added += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(p) + "\n" for p in cat.values()))
    return added, updated


def pdf_filename(p: dict) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", normalize_doi(p.get("doi")) or p.get("title", "")[:80]) + ".pdf"


def _first_pages_text(body: bytes) -> str | None:
    """Text of the first two pages, or None when the PDF is unreadable.

    pypdf is imported outside the try: if it is missing, the title check must fail
    loudly rather than be skipped, or a wrong PDF would be kept."""
    import io

    from pypdf import PdfReader

    try:
        return " ".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(body)).pages[:2])
    except Exception:
        return None


def download_pdfs(path: Path, pdf_dir: Path, limit: int | None = None,
                  tiers: tuple[str, ...] = ("train", "index"), fetch=None) -> int:
    """Download open-access PDFs for catalog entries whose license tier is in `tiers`.

    Tries every candidate URL (pdf_url, alt_pdf_urls, arXiv, OSTI, publisher
    patterns) until one returns a real PDF. Records pdf_path, pdf_source_url,
    pdf_sha256, pdf_bytes and pdf_fetched so the corpus is reproducible.
    `fetch(url) -> bytes` is injectable for tests."""
    import datetime
    import hashlib

    def _fetch(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    fetch = fetch or _fetch
    papers = load_catalog(path)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in papers:
        if limit is not None and n >= limit:
            break
        if p.get("pdf_path") and Path(p["pdf_path"]).exists():
            continue
        if license_tier(p.get("license")) not in tiers:
            continue
        dest = pdf_dir / pdf_filename(p)
        errors = []
        for url in pdf_candidates(p):
            try:
                body = fetch(url)
            except Exception as e:
                errors.append(f"{url}: {e}")
                continue
            if not body.startswith(b"%PDF"):
                errors.append(f"{url}: not a PDF (landing page or paywall)")
                continue
            first = _first_pages_text(body)
            if first is not None and not title_matches(p.get("title", ""), first):
                errors.append(f"{url}: PDF title does not match (wrong document?)")
                continue
            dest.write_bytes(body)
            p.update(pdf_path=str(dest), pdf_source_url=url, pdf_bytes=len(body),
                     pdf_sha256=hashlib.sha256(body).hexdigest(),
                     pdf_fetched=datetime.date.today().isoformat())
            p.pop("pdf_error", None)
            n += 1
            break
        else:
            if errors:
                p["pdf_error"] = errors[-1][:300]
                log.info("no PDF for %s: %s", p.get("doi") or p.get("title"), "; ".join(errors))
    path.write_text("".join(json.dumps(p) + "\n" for p in papers))
    return n


def attach_texts(path: Path, text_dir: Path) -> int:
    """Link pre-extracted full texts (`<doi_with_underscores>.txt`, the PDF name with
    .txt) to catalog entries as text_path. Used when PDFs were converted elsewhere
    (GROBID, a web reader) or cannot be downloaded from this machine."""
    papers = load_catalog(path)
    n = 0
    for p in papers:
        t = Path(text_dir) / (pdf_filename(p)[:-4] + ".txt")
        if t.exists() and t.stat().st_size > 1000:
            p["text_path"] = str(t.resolve())
            n += 1
    path.write_text("".join(json.dumps(p) + "\n" for p in papers))
    return n


# ---- curated reference lists -------------------------------------------------------

def load_references(path: Path) -> list[dict]:
    """Read a curated reference list (YAML list or JSONL) into catalog records.

    Fields: doi, title, authors, year, venue, license, pdf_url, landing_url,
    arxiv, osti_id, topics, note. Licenses are normalized; `curated: true` marks
    the entry as checked by a person (or by the list builder)."""
    import yaml

    text = Path(path).read_text()
    rows = (yaml.safe_load(text) or []) if path.suffix in (".yaml", ".yml") else \
        [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    out = []
    for r in rows:
        r = dict(r)
        r["doi"] = normalize_doi(r.get("doi"))
        if isinstance(r.get("authors"), str):
            r["authors"] = [a.strip() for a in r["authors"].split(";") if a.strip()]
        if isinstance(r.get("topics"), str):
            r["topics"] = [r["topics"]]
        r["license"] = normalize_license(r.get("license"))
        r.setdefault("curated", True)
        out.append(r)
    return out


def to_bibtex(papers: list[dict]) -> str:
    """BibTeX for the catalog, so the corpus has a citable reference list."""
    out, used = [], set()
    for p in papers:
        first = (p.get("authors") or ["anon"])[0].split()[-1]
        base = re.sub(r"[^a-z]", "", first.lower()) + str(p.get("year") or "")
        key, i = base, 1
        while key in used:
            key, i = f"{base}{chr(96 + i)}", i + 1
        used.add(key)
        fields = {"title": p.get("title", ""), "author": " and ".join(p.get("authors", [])),
                  "year": p.get("year") or "", "journal": p.get("venue", ""), "doi": p.get("doi", ""),
                  "url": doi_url(p["doi"]) if p.get("doi") else p.get("landing_url", ""),
                  "note": f"License: {p.get('license') or 'unknown'}"}
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
        out.append(f"@article{{{key},\n{body}\n}}\n")
    return "\n".join(out)


# ---- ingestion ---------------------------------------------------------------------

def _text_pages(path: Path) -> list[str]:
    """Pre-extracted full text (e.g. GROBID or a web reader): pages split by form feed,
    otherwise ~4000-character blocks on paragraph boundaries."""
    text = Path(path).read_text(errors="replace")
    if "\f" in text:
        return text.split("\f")
    pages, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) > 4000:
            pages.append(cur)
            cur = ""
        cur += para + "\n\n"
    return pages + ([cur] if cur.strip() else [])


def ingest_publications(src: SourceConfig, domain: str):
    """Chunks from a catalog JSONL at src.local_path: one per paper (citation +
    abstract) plus one per full-text page when a PDF (pdf_path) or extracted text
    (text_path) is present and the license tier allows full-text indexing
    (source option `fulltext_tiers`, default train + index)."""
    from .local_docs import _pdf_pages

    fulltext_tiers = set(src.options.get("fulltext_tiers", ["train", "index"]))
    for p in load_catalog(src.local_path):
        cite = format_citation(p)
        url = doi_url(p["doi"]) if p.get("doi") else (p.get("landing_url") or p.get("openalex_id") or "")
        lic = p.get("license") or "unknown"
        tier = license_tier(lic)
        meta = {"citation": cite, "doi": p.get("doi", ""), "year": p.get("year"),
                "license": lic, "license_tier": tier, "venue": p.get("venue", ""),
                "topics": p.get("topics", [])}
        key = normalize_doi(p.get("doi")) or p.get("title", "")[:80]
        header = (f"{p.get('title', '')}\nAuthors: {', '.join(p.get('authors', [])[:12])}"
                  f"\nPublished: {p.get('venue', '')} {p.get('year') or ''}")
        yield Chunk(domain=domain, source=src.name, kind="paper", path=key,
                    title=p.get("title", ""), text=f"{header}\n\n{p.get('abstract', '')}".strip(),
                    url=url, acl_group=src.acl_group, meta=meta)
        if tier not in fulltext_tiers:
            continue
        # PDF pages are real page numbers; extracted text has no pages, so its
        # blocks are cited as "part N" to avoid inventing page numbers.
        pages: list[str] = []
        unit = "page"
        if p.get("pdf_path") and Path(p["pdf_path"]).exists():
            pages = _pdf_pages(p["pdf_path"])
        elif p.get("text_path") and Path(p["text_path"]).exists():
            pages, unit = _text_pages(Path(p["text_path"])), "part"
        for page_no, text in enumerate(pages, 1):
            if len(text.strip()) < 200:
                continue
            label = f"p.{page_no}" if unit == "page" else f"part {page_no}"
            # A long page is split at line boundaries into pieces of at most MAX_CHARS,
            # each still cited by its page, so the prompt never cuts a passage short.
            lines = text.strip().splitlines()
            spans = _window(1, len(lines), label, lines)
            for n, sp in enumerate(spans, 1):
                piece = "\n".join(lines[sp.start - 1 : sp.end]).strip()
                if not piece:
                    continue
                tag = label if len(spans) == 1 else f"{label}, piece {n}/{len(spans)}"
                yield Chunk(domain=domain, source=src.name, kind="paper", path=key,
                            title=f"{p.get('title', '')} ({tag})", text=piece,
                            start_line=page_no, end_line=page_no, url=url,
                            acl_group=src.acl_group, meta={**meta, unit: page_no})
