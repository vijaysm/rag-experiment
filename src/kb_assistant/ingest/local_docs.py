"""Ingest a local folder of manuscripts, talks and notes (PDF, Markdown, text)."""

from __future__ import annotations

import logging
import re

import yaml

from ..chunking import Chunk, enrich_text, split_markdown, _window
from ..config import SourceConfig
from . import iter_files

log = logging.getLogger(__name__)


def _pdf_pages(path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("PDF ingestion needs pypdf; reinstall with `pip install -e .`") from e
    try:
        pages = list(PdfReader(str(path)).pages)
    except Exception as e:  # truncated or corrupt file: skip it, keep indexing the rest
        log.warning("%s: unreadable PDF, skipped: %s", path, e)
        return []
    texts = []
    for i, page in enumerate(pages, 1):
        try:
            texts.append(page.extract_text() or "")
        except Exception as e:  # one bad page (e.g. pypdf's stream limits) must not stop indexing
            log.warning("%s: page %d skipped, text extraction failed: %s", path, i, e)
            texts.append("")  # keep page numbers aligned for citations
    return texts


def _sidecar(path) -> tuple[dict, str]:
    """Optional `<file>.meta.yaml` with doi/title/authors/year/venue (or a ready citation).
    Returns (meta for chunks, link to cite)."""
    side = path.with_name(path.name + ".meta.yaml")
    if not side.exists():
        return {}, ""
    from .publications import doi_url, format_citation

    m = yaml.safe_load(side.read_text()) or {}
    cite = m.get("citation") or format_citation(m)
    return {"citation": cite, "doi": m.get("doi", "")}, (doi_url(m["doi"]) if m.get("doi") else m.get("url", ""))


def _is_scanned_pdf(pages: list[str]) -> bool:
    # If >70% pages have <200 chars, likely scanned
    if not pages:
        return False
    sparse = sum(1 for p in pages if len(p.strip()) < 200)
    return sparse / len(pages) > 0.7


def ingest_local_docs(src: SourceConfig, domain: str):
    root = src.local_path
    if not root.exists():
        return
    for abs_path, rel in iter_files(root, src.include, src.exclude, max_kb=200_000):
        side_meta, side_url = _sidecar(abs_path)
        if rel.lower().endswith(".pdf"):
            pages = _pdf_pages(abs_path)
            if _is_scanned_pdf(pages):
                # Log hint but still yield what little text we have
                import logging
                logging.getLogger(__name__).warning(
                    "%s appears scanned (%.0f%% empty pages) - consider OCR with ocrmypdf",
                    abs_path, sum(1 for p in pages if len(p.strip()) < 200)/len(pages)*100)
            # One chunk per page keeps citations precise ("paper.pdf p.7").
            for page_no, text in enumerate(pages, 1):
                text = text.strip()
                if len(text) < 100:  # lowered from 200 to keep more tables
                    continue
                # Clean headers/footers artifacts
                text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.M).strip()
                yield Chunk(
                    domain=domain,
                    source=src.name,
                    kind="paper",
                    path=rel,
                    title=f"{abs_path.stem} p.{page_no}",
                    text=text,
                    start_line=page_no,
                    end_line=page_no,
                    url=side_url or f"file://{abs_path}#page={page_no}",
                    acl_group=src.acl_group,
                    meta={**side_meta, "page": page_no},
                )
            continue
        lines = abs_path.read_text(errors="replace").splitlines()
        spans = (
            split_markdown(lines, abs_path.stem)
            if rel.endswith(".md")
            else _window(1, len(lines), abs_path.stem, lines)
        )
        for sp in spans:
            body = "\n".join(lines[sp.start - 1 : sp.end]).strip()
            if body:
                enriched = enrich_text(rel, sp.title, body)
                yield Chunk(
                    domain=domain,
                    source=src.name,
                    kind="paper",
                    path=rel,
                    title=sp.title,
                    text=enriched,
                    start_line=sp.start,
                    end_line=sp.end,
                    url=side_url or f"file://{abs_path}",
                    acl_group=src.acl_group,
                    meta=dict(side_meta),
                )
