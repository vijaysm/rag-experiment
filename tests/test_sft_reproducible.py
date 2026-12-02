"""build_sft_dataset.py takes --seed; the same seed must give the same dataset."""

import sys
from pathlib import Path

from kb_assistant.chunking import Chunk
from kb_assistant.ingest.cime_xml import Fact
from kb_assistant.store import Store

sys.path.insert(0, str(Path(__file__).parents[1] / "finetune"))
import build_sft_dataset as bsd  # noqa: E402


def _db(tmp_path):
    db = tmp_path / "kb.sqlite"
    s = Store(db)
    s.add_chunks([Chunk(domain="e3sm", source="E3SM", kind="doc", path=f"d{i}.md", title=f"T{i}",
                        text=f"distractor passage number {i} " * 5) for i in range(60)]
                 + [Chunk(domain="e3sm", source="E3SM", kind="fact", path="cfg.xml", title="grid",
                          text="Grid alias g1: atm=ne4, ocn=oQU240", start_line=3, end_line=3)])
    s.add_facts("e3sm", [Fact("grid", "g1", "cfg.xml", 3, {"grids": {"atm": "ne4", "ocnice": "oQU240"}})], "v1")
    s.db.commit()
    return db


def test_same_seed_same_dataset(tmp_path):
    db = _db(tmp_path)
    outs = []
    for name in ("a.jsonl", "b.jsonl"):
        out = tmp_path / name
        bsd.main(["--db", str(db), "--out", str(out), "--seed", "3"])
        outs.append(out.read_text())
    assert outs[0] and outs[0] == outs[1]


def test_moab_templates_use_the_extractor_fact_kinds():
    tool = {"description": "Reports mesh sizes.", "options": [
        {"flag": "--verbose", "type": "flag", "help": "print more"}, {"flag": "file", "help": "positional"}]}
    assert list(bsd.templates("tool", "mbsize", tool)) == [
        ("What does the `--verbose` option of mbsize do?", "`mbsize --verbose` (flag): print more"),
        ("What is the mbsize tool for?", "`mbsize`: Reports mesh sizes."),
    ]
    fn = {"brief": "Register an application.", "operations": "Collective"}
    assert list(bsd.templates("imoab_function", "iMOAB_RegisterApplication", fn)) == [
        ("What does `iMOAB_RegisterApplication` do?",
         "`iMOAB_RegisterApplication`: Register an application. It is a collective operation.")]
    assert list(bsd.templates("tool_option", "x", {"desc": "d"})) == []
