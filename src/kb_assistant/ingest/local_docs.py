"""Ingest a local folder of manuscripts, talks and notes (PDF, Markdown, text)."""

from __future__ import annotations

from ..chunking import Chunk, split_markdown, _window
from ..config import SourceConfig
from . import iter_files


def _pdf_pages(path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("PDF ingestion needs `pip install kb-assistant[pdf]`") from e
    return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def ingest_local_docs(src: SourceConfig, domain: str):
    root = src.local_path
    if not root.exists():
        return
    for abs_path, rel in iter_files(root, src.include, src.exclude, max_kb=200_000):
        if rel.lower().endswith(".pdf"):
            # One chunk per page keeps citations precise ("paper.pdf p.7").
            for page_no, text in enumerate(_pdf_pages(abs_path), 1):
                text = text.strip()
                if len(text) < 200:
                    continue
                yield Chunk(
                    domain=domain,
                    source=src.name,
                    kind="paper",
                    path=rel,
                    title=f"{abs_path.stem} p.{page_no}",
                    text=text,
                    start_line=page_no,
                    end_line=page_no,
                    url=f"file://{abs_path}#page={page_no}",
                    acl_group=src.acl_group,
                    meta={"page": page_no},
                )
            continue
        lines = abs_path.read_text(errors="replace").splitlines()
        spans = (
            split_markdown(lines, abs_path.stem)
            if rel.endswith(".md")
            else _window(1, len(lines), abs_path.stem)
        )
        for sp in spans:
            body = "\n".join(lines[sp.start - 1 : sp.end]).strip()
            if body:
                yield Chunk(
                    domain=domain,
                    source=src.name,
                    kind="paper",
                    path=rel,
                    title=sp.title,
                    text=body,
                    start_line=sp.start,
                    end_line=sp.end,
                    url=f"file://{abs_path}",
                    acl_group=src.acl_group,
                )
