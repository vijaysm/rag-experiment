"""Paper pages longer than the chunk cap are split into pieces that keep the page
citation, so the prompt (which shows MAX_CHARS per passage) sees every piece whole."""

import json

from kb_assistant import chunking
from kb_assistant.config import SourceConfig
from kb_assistant.ingest import publications as pub
from kb_assistant.store import Store, _same_passage


def _src(tmp_path, pages):
    cat = tmp_path / "cat.jsonl"
    txt = tmp_path / "paper.txt"
    txt.write_text("\f".join(pages))
    cat.write_text(json.dumps({"doi": "10.1/x", "title": "A Paper", "license": "cc-by",
                               "authors": ["A. Author"], "year": 2020, "text_path": str(txt)}) + "\n")
    return SourceConfig(name="papers", type="publications", local_path=cat, options={})


def test_long_page_is_split_into_cited_pieces(tmp_path, monkeypatch):
    long_page = "\n".join(f"Sentence {i} about MOAB remapping weights and meshes." for i in range(150))
    monkeypatch.setattr(pub, "_text_pages", lambda path: [long_page, "short second page " * 20])
    chunks = [c for c in pub.ingest_publications(_src(tmp_path, []), "moab") if c.meta.get("part")]
    first = [c for c in chunks if c.meta["part"] == 1]
    assert len(first) > 1                                         # page 1 was split
    assert all(len(c.text) <= chunking.MAX_CHARS for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)              # distinct ids
    assert len({_same_passage(c) for c in chunks}) == len(chunks)  # search keeps every piece
    joined = "\n".join(c.text for c in first)
    assert "Sentence 0 " in joined and "Sentence 149 " in joined   # nothing lost


def test_pieces_survive_search_fusion(tmp_path, monkeypatch):
    long_page = "\n".join(f"Line {i}: tempest remapping of fields on cubed sphere grids." for i in range(150))
    monkeypatch.setattr(pub, "_text_pages", lambda path: [long_page])
    s = Store(tmp_path / "kb.sqlite")
    s.add_chunks(list(pub.ingest_publications(_src(tmp_path, []), "moab")))
    hits = s.search("tempest remapping cubed sphere", k=10)
    assert sum(1 for h in hits if h.chunk.meta.get("part") == 1) > 1
