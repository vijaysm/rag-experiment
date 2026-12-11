"""Teacher Q&A -> RAFT examples: only verifiable, standalone items survive, and the
format matches build_sft_dataset so both files train together."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "finetune"))
import build_teacher_set as bts  # noqa: E402

PASSAGES = {
    "P0": {"id": "P0", "group": "10.1/a", "kind": "paper", "cite": "A et al. (2020), p.3", "url": "u0",
           "license": "cc-by", "split": "train",
           "text": "MOAB stores mesh entities in sequences of contiguous handles to reduce memory use."},
    "P1": {"id": "P1", "group": "sigma:post/1.md", "kind": "sigma", "cite": "SIGMA post", "url": "u1",
           "license": "project-authorized", "split": "train",
           "text": "Run mbtempest with --order 2 to build second-order conservative maps."},
    "P2": {"id": "P2", "group": "10.1/b", "kind": "paper", "cite": "B et al. (2021), p.1", "url": "u2",
           "license": "cc-by", "split": "eval",
           "text": "E3SMv2 uses the pg2 physics grid, which halves physics cost relative to np4."},
    "P3": {"id": "P3", "group": "10.1/c", "kind": "paper", "cite": "C (2019), p.2", "url": "u3",
           "license": "cc-by", "split": "train", "text": "A distractor passage about ocean spin-up."},
}
ITEMS = [
    {"id": "P0", "question": "How does MOAB reduce memory use for mesh entities?",
     "answer": "It stores entities in sequences of contiguous handles.",
     "evidence": "sequences of contiguous handles"},
    {"id": "P1", "question": "Which mbtempest option gives second-order maps?",
     "answer": "Use --order 2.", "evidence": "--order 2 to build second-order"},
    {"id": "P1", "question": "What does Figure 3 in this paper show?", "answer": "x", "evidence": "mbtempest"},
    {"id": "P0", "question": "Fabricated?", "answer": "y", "evidence": "not in the passage at all"},
    {"id": "P2", "question": "Which physics grid does E3SMv2 use?", "answer": "The pg2 grid.",
     "evidence": "uses the pg2 physics grid"},
    {"id": "P9", "question": "Unknown passage?", "answer": "z", "evidence": "zzz"},
    {"id": "P3", "skip": "no fact"},
]


def test_validate_keeps_only_verifiable_standalone_items():
    kept, rejected = bts.validate(ITEMS, PASSAGES)
    assert [(k["id"], k["question"][:10]) for k in kept] == [
        ("P0", "How does M"), ("P1", "Which mbte"), ("P2", "Which phys")]
    assert rejected == {"deictic": 1, "evidence": 1, "unknown_id": 1, "skip": 1}


def test_assemble_matches_sft_format_and_splits_by_passage(tmp_path):
    kept, _ = bts.validate(ITEMS, PASSAGES)
    train, evals = bts.assemble(kept, PASSAGES, distractors=2, p_no_gold=0.0, seed=0)
    assert len(train) == 2 and len(evals) == 1
    ex = train[0]
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    user, ans = ex["messages"][1]["content"], ex["messages"][2]["content"]
    gold = int(ans.rsplit("[", 1)[1].rstrip("]"))
    block = user.split(f"[{gold}] ", 1)[1]
    assert PASSAGES[ex["meta"]["passage"]]["text"] in block      # cited number points at the gold
    assert ex["meta"]["license"] in ("cc-by", "project-authorized")
    assert "P2" not in {e["meta"]["passage"] for e in train}     # eval paper never in training
    assert evals[0]["id"] and evals[0]["expect_paths"] == ["10.1/b"]


def test_distractors_never_include_eval_passages():
    kept, _ = bts.validate(ITEMS, PASSAGES)
    train, _ = bts.assemble(kept, PASSAGES, distractors=3, p_no_gold=0.0, seed=1)
    for ex in train:
        assert PASSAGES["P2"]["text"] not in ex["messages"][1]["content"]


def test_no_gold_variant_says_so():
    kept, _ = bts.validate(ITEMS, PASSAGES)
    train, _ = bts.assemble(kept, PASSAGES, distractors=2, p_no_gold=1.0, seed=0)
    assert all(e["messages"][2]["content"] == bts.NO_ANSWER for e in train)
    assert all(PASSAGES[e["meta"]["passage"]]["text"] not in e["messages"][1]["content"] for e in train)


def test_assemble_is_deterministic():
    kept, _ = bts.validate(ITEMS, PASSAGES)
    assert bts.assemble(kept, PASSAGES, 2, 0.3, 5) == bts.assemble(kept, PASSAGES, 2, 0.3, 5)


def test_context_budget_drops_long_distractors_but_keeps_gold():
    big = dict(PASSAGES)
    for i in range(4):
        big[f"L{i}"] = {"id": f"L{i}", "group": f"10.9/{i}", "kind": "paper", "cite": "L", "url": "",
                        "license": "cc-by", "split": "train", "text": "long distractor " * 400}
    kept, _ = bts.validate(ITEMS, big)
    train, _ = bts.assemble(kept, big, distractors=3, p_no_gold=0.0, seed=0, max_context_chars=4000)
    for ex in train:
        user = ex["messages"][1]["content"]
        assert big[ex["meta"]["passage"]]["text"] in user                 # gold always kept
        assert len(user) <= 4000 + 500 or user.count("\n\n[") == 1         # within budget, or gold + 1
        gold = int(ex["messages"][2]["content"].rsplit("[", 1)[1].rstrip("]"))
        assert big[ex["meta"]["passage"]]["text"] in user.split(f"[{gold}] ", 1)[1]


def test_from_manifest_rebuilds_passages_by_hash(tmp_path):
    import hashlib
    import sqlite3

    import pytest

    db = tmp_path / "kb.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE chunks (kind TEXT, text TEXT)")
    con.executemany("INSERT INTO chunks VALUES (?, ?)",
                    [("paper", "Page two, piece one: the overlap mesh is built first."),
                     ("doc", "A SIGMA page about mbtempest options."), ("code", "int main() {}")])
    con.commit()
    con.close()

    def entry(pid, text, split):
        return {"id": pid, "group": "g", "kind": "paper", "cite": "c", "url": "u", "license": "cc-by",
                "split": split, "text_sha256": hashlib.sha256(text.encode()).hexdigest()}

    man = tmp_path / "manifest.jsonl"
    man.write_text("".join(json.dumps(e) + "\n" for e in [
        entry("P0001-1", "Page two, piece one: the overlap mesh is built first.", "eval"),
        entry("P0002", "A SIGMA page about mbtempest options.", "train")]))
    got = bts.from_manifest(str(db), str(man))
    assert [(p["id"], p["split"]) for p in got] == [("P0001-1", "eval"), ("P0002", "train")]
    assert got[1]["text"] == "A SIGMA page about mbtempest options."

    man.write_text(man.read_text() + json.dumps(entry("P0003", "int main() {}", "train")) + "\n")
    with pytest.raises(SystemExit, match="P0003"):
        bts.from_manifest(str(db), str(man))
