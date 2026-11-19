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

from ..chunking import Chunk
from ..config import SourceConfig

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


def merge_into_catalog(path: Path, new: list[dict]) -> tuple[int, int]:
    """Add or update papers keyed by DOI (or normalized title). Returns (added, updated)."""
    cat = {paper_key(p): p for p in load_catalog(path)}
    added = updated = 0
    for p in new:
        k = paper_key(p)
        if k in cat:
            # Keep existing values, fill blanks from the new record.
            cat[k].update({f: v for f, v in p.items() if v and not cat[k].get(f)})
            updated += 1
        else:
            cat[k] = p
            added += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(p) + "\n" for p in cat.values()))
    return added, updated


def download_pdfs(path: Path, pdf_dir: Path, limit: int | None = None) -> int:
    """Download open-access PDFs for catalog entries that have a pdf_url."""
    papers = load_catalog(path)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in papers:
        if limit is not None and n >= limit:
            break
        if not p.get("pdf_url") or p.get("pdf_path"):
            continue
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", normalize_doi(p.get("doi")) or p["title"][:80]) + ".pdf"
        dest = pdf_dir / name
        try:
            req = urllib.request.Request(p["pdf_url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            if not body.startswith(b"%PDF"):
                log.info("not a PDF (landing page?): %s", p["pdf_url"])
                continue
            dest.write_bytes(body)
            p["pdf_path"] = str(dest)
            n += 1
        except Exception as e:
            log.info("PDF download failed for %s: %s", p.get("doi") or p["title"], e)
    path.write_text("".join(json.dumps(p) + "\n" for p in papers))
    return n


# ---- ingestion ---------------------------------------------------------------------

def ingest_publications(src: SourceConfig, domain: str):
    """Chunks from a catalog JSONL at src.local_path (one per paper + PDF pages)."""
    from .local_docs import _pdf_pages

    for p in load_catalog(src.local_path):
        cite = format_citation(p)
        url = doi_url(p["doi"]) if p.get("doi") else (p.get("openalex_id") or "")
        meta = {"citation": cite, "doi": p.get("doi", ""), "year": p.get("year")}
        key = normalize_doi(p.get("doi")) or p.get("title", "")[:80]
        header = (f"{p.get('title', '')}\nAuthors: {', '.join(p.get('authors', [])[:12])}"
                  f"\nPublished: {p.get('venue', '')} {p.get('year') or ''}")
        yield Chunk(domain=domain, source=src.name, kind="paper", path=key,
                    title=p.get("title", ""), text=f"{header}\n\n{p.get('abstract', '')}".strip(),
                    url=url, acl_group=src.acl_group, meta=meta)
        pdf = p.get("pdf_path")
        if pdf and Path(pdf).exists():
            for page_no, text in enumerate(_pdf_pages(pdf), 1):
                if len(text.strip()) < 200:
                    continue
                yield Chunk(domain=domain, source=src.name, kind="paper", path=key,
                            title=f"{p.get('title', '')} (p.{page_no})", text=text.strip(),
                            start_line=page_no, end_line=page_no, url=url,
                            acl_group=src.acl_group, meta={**meta, "page": page_no})
