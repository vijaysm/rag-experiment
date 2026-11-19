"""Papers held out for evaluation (e.g. by the teacher set) must not enter the
continued-pretraining corpus."""

import csv
import json
import sys
from pathlib import Path

from kb_assistant.chunking import Chunk
from kb_assistant.store import Store

sys.path.insert(0, str(Path(__file__).parents[1] / "finetune"))
import build_paper_corpus as bpc  # noqa: E402


def _db(tmp_path):
    s = Store(tmp_path / "kb.sqlite")
    for doi in ("10.1/keep", "10.1/held"):
        meta = {"doi": doi, "license": "cc-by", "license_tier": "train", "page": 1,
                "citation": f"Paper {doi}"}
        s.add_chunks([Chunk(domain="e3sm", source="p", kind="paper", path=doi, title=doi,
                            text=f"Body text of {doi} about remapping. " * 20, start_line=1, end_line=1,
                            url=f"https://doi.org/{doi}", meta=meta)])
    s.db.commit()
    return tmp_path / "kb.sqlite"


def test_holdout_manifest_keeps_eval_papers_out(tmp_path):
    hold = tmp_path / "passages_manifest.jsonl"
    hold.write_text(json.dumps({"id": "P1", "group": "10.1/held", "split": "eval"}) + "\n"
                    + json.dumps({"id": "P2", "group": "10.1/keep", "split": "train"}) + "\n")
    out = tmp_path / "sft"
    assert bpc.main(["--db", str(_db(tmp_path)), "--out", str(out), "--holdout", str(hold)]) == 0
    dois = {json.loads(x)["meta"]["doi"] for x in (out / "papers_cpt.jsonl").read_text().splitlines()}
    assert dois == {"10.1/keep"}
    split = {r["doi"]: r["split"] for r in csv.DictReader((out / "papers_manifest.csv").open())}
    assert split == {"10.1/keep": "train", "10.1/held": "eval"}


def test_holdout_plain_doi_list(tmp_path):
    hold = tmp_path / "dois.txt"
    hold.write_text("10.1/HELD\n")                       # DOIs compare case-insensitively
    out = tmp_path / "sft"
    bpc.main(["--db", str(_db(tmp_path)), "--out", str(out), "--holdout", str(hold)])
    dois = {json.loads(x)["meta"]["doi"] for x in (out / "papers_cpt.jsonl").read_text().splitlines()}
    assert dois == {"10.1/keep"}


def test_generated_qa_never_uses_held_out_text_as_distractors(tmp_path, monkeypatch):
    import kb_assistant.llm as llm
    monkeypatch.setattr(llm, "chat", lambda *a, **k: '[{"question": "What is remapped?", "answer": "Fields."}]')
    hold = tmp_path / "dois.txt"
    hold.write_text("10.1/held\n")
    out = tmp_path / "sft"
    bpc.main(["--db", str(_db(tmp_path)), "--out", str(out), "--holdout", str(hold),
              "--qa", "1", "--eval-frac", "0"])
    qa = (out / "papers_qa.jsonl").read_text()
    assert qa and "Body text of 10.1/keep" in qa
    assert "10.1/held" not in qa
