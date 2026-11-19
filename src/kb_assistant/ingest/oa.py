"""Open-access metadata: licenses, where to get the PDF, and what we may do with it.

Every paper in a catalog carries a `license`. The license decides three things:

* tier "train":    CC BY, CC BY-SA, CC0, public domain (incl. US-government works).
                   Full text may be indexed, quoted, and used to build fine-tuning
                   data, as long as the citation travels with it.
* tier "index":    CC BY-NC*, CC BY-ND*, arXiv non-exclusive, DOE public-access
                   accepted manuscripts (OSTI), publisher "free to read".
                   Full text may be downloaded and indexed for retrieval with
                   citations; it is kept OUT of fine-tuning data by default.
* tier "metadata": unknown or closed. Only citation + abstract are indexed.

Metadata sources (all free, none need a key):
* Crossref   https://api.crossref.org/works/{doi}        license URLs, PDF links
* Unpaywall  https://api.unpaywall.org/v2/{doi}?email=   best OA copy + license
* OSTI       https://www.osti.gov/servlets/purl/{id}     DOE public-access PDFs
* arXiv      https://arxiv.org/pdf/{id}                  preprints
"""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)

UA = "kb-assistant/0.1 (E3SM knowledge assistant; mailto via --mailto)"

TRAIN_LICENSES = {"cc-by", "cc-by-sa", "cc0", "public-domain"}
INDEX_LICENSES = {"cc-by-nc", "cc-by-nc-sa", "cc-by-nc-nd", "cc-by-nd", "arxiv-nonexclusive",
                  "doe-public-access", "free-to-read", "publisher-oa"}


def normalize_license(raw: str | None) -> str:
    """Map license strings and URLs ('CC-BY-4.0', 'http://creativecommons.org/licenses/by-nc/4.0/',
    'cc by-nc-nd', 'public-domain', 'arXiv.org perpetual, non-exclusive license') to a short id."""
    if not raw:
        return "unknown"
    s = raw.strip().lower()
    if "creativecommons.org/publicdomain/zero" in s or re.search(r"\bcc[ -]?0\b|cc-zero", s):
        return "cc0"
    if "publicdomain" in s or "public domain" in s or "public-domain" in s or s in {"pd", "us-gov"}:
        return "public-domain"
    m = re.search(r"creativecommons\.org/licenses/([a-z-]+)/", s)
    if m:
        return "cc-" + m.group(1)
    m = re.search(r"\bcc[ _-]?(by(?:[ _-](?:nc|sa|nd))*)", s)
    if m:
        return "cc-" + re.sub(r"[ _]", "-", m.group(1))
    if "arxiv" in s:
        return "arxiv-nonexclusive"
    if "osti" in s or "doe public access" in s or "doe-public-access" in s:
        return "doe-public-access"
    if "free-to-read" in s or "free to read" in s or s in {"bronze", "free"}:
        return "free-to-read"
    if s in {"publisher-specific-oa", "publisher-oa", "implied-oa", "acs-specific: authorchoice/editors choice usage agreement"}:
        return "publisher-oa"
    return "unknown"


def license_tier(lic: str | None) -> str:
    if lic not in TRAIN_LICENSES | INDEX_LICENSES:
        lic = normalize_license(lic)
    if lic in TRAIN_LICENSES:
        return "train"
    if lic in INDEX_LICENSES:
        return "index"
    return "metadata"


def _get_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ---- Crossref -------------------------------------------------------------------

def paper_from_crossref(msg: dict) -> dict:
    lic = ""
    for item in msg.get("license", []) or []:
        # Prefer the version-of-record license over the TDM one.
        if item.get("content-version") in ("vor", None) or not lic:
            lic = item.get("URL", "")
    pdfs = [ln["URL"] for ln in msg.get("link", []) or []
            if ln.get("content-type") == "application/pdf" and ln.get("URL")]
    date = (msg.get("published") or msg.get("issued") or {}).get("date-parts", [[None]])[0]
    authors = [" ".join(x for x in (a.get("given"), a.get("family")) if x)
               for a in msg.get("author", []) or []]
    abstract = re.sub(r"<[^>]+>", " ", msg.get("abstract", "") or "")
    return {
        "doi": (msg.get("DOI") or "").lower(),
        "title": " ".join((msg.get("title") or [""])[0].split()),
        "year": date[0] if date else None,
        "authors": [a for a in authors if a],
        "venue": (msg.get("container-title") or [""])[0],
        "abstract": " ".join(abstract.split()),
        "license": normalize_license(lic) if lic else "",
        "license_url": lic,
        "alt_pdf_urls": pdfs,
        "landing_url": msg.get("URL", ""),
    }


def lookup_crossref(doi: str, mailto: str | None = None) -> dict | None:
    q = f"?mailto={urllib.parse.quote(mailto)}" if mailto else ""
    try:
        return paper_from_crossref(_get_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}{q}")["message"])
    except Exception as e:
        log.info("crossref lookup failed for %s: %s", doi, e)
        return None


# ---- Unpaywall ------------------------------------------------------------------

def oa_from_unpaywall(rec: dict) -> dict:
    best = rec.get("best_oa_location") or {}
    out = {"oa_status": rec.get("oa_status", "")}
    if best.get("url_for_pdf"):
        out["pdf_url"] = best["url_for_pdf"]
    if best.get("license"):
        out["license"] = normalize_license(best["license"])
    elif best and rec.get("oa_status") == "bronze":
        out["license"] = "free-to-read"
    if best.get("url_for_landing_page"):
        out["landing_url"] = best["url_for_landing_page"]
    others = [loc["url_for_pdf"] for loc in rec.get("oa_locations", []) or []
              if loc.get("url_for_pdf") and loc.get("url_for_pdf") != best.get("url_for_pdf")]
    if others:
        out["alt_pdf_urls"] = others
    return out


def lookup_unpaywall(doi: str, email: str) -> dict | None:
    try:
        return oa_from_unpaywall(_get_json(
            f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email={urllib.parse.quote(email)}"))
    except Exception as e:
        log.info("unpaywall lookup failed for %s: %s", doi, e)
        return None


# ---- where to download from ---------------------------------------------------------

def pdf_candidates(p: dict) -> list[str]:
    """Ordered, de-duplicated list of URLs that may serve this paper's PDF."""
    urls = [p.get("pdf_url", "")] + list(p.get("alt_pdf_urls") or [])
    if p.get("arxiv"):
        urls.append(f"https://arxiv.org/pdf/{p['arxiv']}")
    if p.get("osti_id"):
        urls.append(f"https://www.osti.gov/servlets/purl/{p['osti_id']}")
    doi = (p.get("doi") or "").lower()
    if doi.startswith("10.5194/"):  # Copernicus (GMD, TC, ACP, ESD ...): predictable PDF path
        m = re.match(r"10\.5194/([a-z]+)-(\d+)-(\d+)-(\d{4})$", doi)
        if m:
            j, vol, page, yr = m.groups()
            urls.append(f"https://{j}.copernicus.org/articles/{vol}/{page}/{yr}/{j}-{vol}-{page}-{yr}.pdf")
    if doi.startswith("10.1029/") or doi.startswith("10.1002/"):  # AGU / Wiley OA articles
        urls.append(f"https://agupubs.onlinelibrary.wiley.com/doi/pdfdirect/{doi}")
    seen, out = set(), []
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


_STOP = {"the", "and", "for", "with", "from", "using", "model", "of", "in", "a", "an", "on", "to", "its",
         "at", "by", "version", "system", "earth", "energy", "exascale", "e3sm"}


def title_matches(title: str, text: str, head_chars: int = 6000) -> bool:
    """Does `text` (first page / start of a full text) look like the paper titled `title`?
    Guards against repository links that point at a different document."""
    words = [w for w in re.findall(r"[a-z0-9]+", (title or "").lower()) if w not in _STOP and len(w) > 2]
    head = re.sub(r"\s+", " ", text[:head_chars].lower()).replace("- ", "")
    hit = sum(1 for w in words if w in head)
    return not words or hit >= max(2, int(0.6 * len(words)))
