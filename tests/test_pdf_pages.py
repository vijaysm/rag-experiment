"""One unreadable PDF page must not abort indexing of the whole knowledge base."""

import sys
import types

from kb_assistant.ingest import local_docs


class _Page:
    def __init__(self, text, fail=False):
        self.text, self.fail = text, fail

    def extract_text(self):
        if self.fail:
            raise RuntimeError("Reached maximum number of tokens per stream.")
        return self.text


def test_failing_page_becomes_empty_and_others_survive(monkeypatch, caplog):
    pages = [_Page("page one"), _Page("", fail=True), _Page("page three")]
    fake = types.SimpleNamespace(PdfReader=lambda path: types.SimpleNamespace(pages=pages))
    monkeypatch.setitem(sys.modules, "pypdf", fake)
    out = local_docs._pdf_pages("paper.pdf")
    assert out == ["page one", "", "page three"]          # page numbers stay aligned
    assert "paper.pdf" in caplog.text and "page 2" in caplog.text


def test_unopenable_pdf_yields_no_pages_and_a_warning(tmp_path, caplog):
    bad = tmp_path / "truncated.pdf"
    bad.write_bytes(b"%PDF-1.4\ngarbage")
    assert local_docs._pdf_pages(bad) == []
    assert "truncated.pdf" in caplog.text
