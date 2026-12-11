import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))
import retriever_raft as rr  # noqa: E402
from kb_assistant.chunking import Chunk  # noqa: E402
from kb_assistant.store import Hit  # noqa: E402


def _ex(user_ctx: str, question: str, reply: str, meta: dict) -> dict:
    return {"messages": [{"role": "system", "content": "old"},
                         {"role": "user", "content": f"Context:\n{user_ctx}\n\nQuestion: {question}"},
                         {"role": "assistant", "content": reply}], "meta": meta}


def test_parse_teacher_and_fact_examples():
    t = rr.parse_example(_ex("[1] noise\n\n[2] The map uses vos areas.", "Which area method?",
                             "The default is vos. [2]", {"kind": "teacher-confluence", "evidence": "vos areas"}))
    assert t["answer"] == "The default is vos." and t["gold_block"] == "The map uses vos areas."
    f = rr.parse_example(_ex("[1] config.xml (part 3)\n<lname>1850SOI_EAM</lname>", "Long name of X?",
                             "`X` expands to `1850SOI_EAM`. [1]", {"kind": "compset"}))
    assert f["evidence"] == "1850SOI_EAM" and f["gold_block"].startswith("config.xml")
    assert rr.parse_example(_ex("[1] a", "q?", rr.NO_ANSWER, {})) is None


def test_holds_ignores_whitespace():
    assert rr.holds("the overlap\n mesh is   built", "overlap mesh is built")
    assert not rr.holds("the overlap mesh", "underlap")


class FakeStore:
    def __init__(self, hits, extra=()):
        self.hits, self.extra = hits, list(extra)

    def search(self, q, k=8, embedder=None, acl_groups=None):
        return self.hits[:k]

    def search_bm25(self, q, k=30, acl_groups=None):
        return self.extra


def _hit(i, text, path=None):
    return Hit(Chunk(domain="e3sm", source="s", kind="doc", path=path or f"p{i}", title=f"T{i}", text=text,
                     url=f"u{i}"), 1.0)


ITEM = {"question": "What is the default area method?", "answer": "vos (Van Oosterom-Strackee).",
        "gold_block": "Default area method is vos.", "evidence": "area method is vos",
        "meta": {"kind": "teacher-confluence", "source": "Page (E3SM Confluence DOC, v3)", "url": "u"}}


def _builder(store, **kw):
    return rr.Builder(store, "E3SM.", k=4, p_no_gold=0.0, **kw)


def test_retrieved_gold_keeps_its_rank_and_prompt_is_the_serving_one():
    hits = [_hit(1, "noise"), _hit(2, "The default area method is vos here."), _hit(3, "x"), _hit(4, "y")]
    ex = _builder(FakeStore(hits)).build(ITEM, 0)
    assert ex["meta"]["context"] == "retrieved" and ex["messages"][-1]["content"].endswith("[2]")
    sys_msg, user = ex["messages"][0]["content"], ex["messages"][1]["content"]
    assert sys_msg.startswith("You are an assistant for E3SM.")
    assert "[2] T2 | s: p2" in user and user.endswith("Question: What is the default area method?")


def test_missing_gold_is_inserted_from_the_index_or_synthesized():
    hits = [_hit(i, f"noise {i}") for i in range(1, 9)]
    gold = _hit(9, "Here the area method is vos.")
    ex = _builder(FakeStore(hits, [gold])).build(ITEM, 3)
    assert ex["meta"]["context"] == "inserted"
    user = ex["messages"][1]["content"]
    assert user.count("\n\n[") == 3 and "Here the area method is vos." in user
    ex2 = _builder(FakeStore(hits)).build(ITEM, 3)
    assert ex2["meta"]["context"] == "synthetic" and "Default area method is vos." in ex2["messages"][1]["content"]


def test_no_gold_removes_every_passage_holding_the_evidence():
    hits = [_hit(1, "the area method is vos"), _hit(2, "a"), _hit(3, "b"), _hit(4, "c"), _hit(5, "d")]
    ex = rr.Builder(FakeStore(hits), "E3SM.", k=4, p_no_gold=1.0).build(ITEM, 0)
    assert ex["messages"][-1]["content"] == rr.NO_ANSWER
    assert "area method is vos" not in ex["messages"][1]["content"]


def test_heldout_paths_never_appear_and_choices_are_seeded_per_example():
    hits = [_hit(1, "held-out paper text", path="10.1/heldout"), _hit(2, "a"), _hit(3, "b"), _hit(4, "c"),
            _hit(5, "d")]
    b = _builder(FakeStore(hits, [_hit(9, "the area method is vos")]), exclude_paths={"10.1/heldout"})
    ex = b.build(ITEM, 7)
    assert "held-out paper text" not in ex["messages"][1]["content"]
    assert ex == _builder(FakeStore(hits, [_hit(9, "the area method is vos")]),
                          exclude_paths={"10.1/heldout"}).build(ITEM, 7)


def test_heldout_paths_from_yaml_and_passages(tmp_path):
    import json

    y = tmp_path / "h.yaml"
    y.write_text("- id: t1\n  question: q\n  expect_paths: [10.1/paper]\n")
    j = tmp_path / "p.json"
    j.write_text(json.dumps({"C5-1": {"split": "eval", "kind": "confluence", "space": "DOC", "group": "confluence:5"},
                             "C6-1": {"split": "train", "kind": "confluence", "space": "DOC", "group": "confluence:6"},
                             "P1": {"split": "eval", "kind": "paper", "group": "10.2/x"}}))
    assert rr.heldout_paths([str(y), str(j)]) == {"10.1/paper", "DOC/5.md", "10.2/x"}
