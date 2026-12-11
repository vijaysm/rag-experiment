"""Sentence units and topic-shift grouping for long prose sections."""

import os
import unittest
from unittest import mock

from kb_assistant import semantic_chunks as sc
from kb_assistant.chunking import MAX_CHARS, span_body, split_markdown


def _para(topic: str, n: int, words: str) -> list[str]:
    return [f"The {topic} {words} step {i} keeps the {topic} consistent across ranks." for i in range(n)]


class Sentences(unittest.TestCase):
    def test_abbreviations_and_decimals_do_not_end_sentences(self):
        text = ("Use e.g. the bilinear map, i.e. bilin. The tolerance is 1.0e-3 in Fig. 2 of Smith et al. "
                "Then call iMOAB_ApplyScalarProjectionWeights. Done!")
        self.assertEqual(sc._split_sentences(text), [
            "Use e.g. the bilinear map, i.e. bilin. ",
            "The tolerance is 1.0e-3 in Fig. 2 of Smith et al. Then call iMOAB_ApplyScalarProjectionWeights. ",
            "Done!"])

    def test_pieces_reassemble_the_paragraph(self):
        text = "One. Two? Three! Four (five). Six."
        self.assertEqual("".join(sc._split_sentences(text)), text)


class Units(unittest.TestCase):
    def test_blocks_stay_whole_and_sentences_carry_lines(self):
        lines = ["First sentence here. Second one",
                 "wraps onto a new line.",
                 "",
                 "```fortran",
                 "call foo()",
                 "```",
                 "- a list item",
                 "  continued",
                 "| a | b |",
                 "| 1 | 2 |"]
        us = sc.units(lines, 1, len(lines))
        self.assertEqual([(u.start, u.end, u.whole) for u in us],
                         [(1, 1, False), (1, 2, False), (4, 6, True), (7, 8, True), (9, 10, True)])
        self.assertEqual(us[1].text, "Second one\nwraps onto a new line.")

    def test_lines_holding_newlines_keep_line_numbers_in_range(self):
        # HTML converted to Markdown can give one list element with embedded newlines.
        lines = ["Intro.\nStill the first element. More here.", "Second element. And more."]
        us = sc.units(lines, 1, 2)
        self.assertEqual([(u.start, u.end) for u in us], [(1, 1), (1, 1), (1, 1), (2, 2), (2, 2)])


class Grouping(unittest.TestCase):
    def test_cut_falls_at_the_topic_shift(self):
        a = _para("coverage mesh", 6, "gathers source cells for the intersection")
        b = _para("normalization weight", 6, "divides mapped fields by norm8wt values")
        us = [sc.Unit(i + 1, i + 1, t) for i, t in enumerate(a + b)]
        groups = sc.group(us, max_chars=sum(len(t) + 1 for t in a + b) - 1, min_chars=100)
        self.assertEqual([len(g) for g in groups], [6, 6])

    def test_oversized_unit_is_alone_and_rest_fits(self):
        us = [sc.Unit(1, 1, "x" * 50), sc.Unit(2, 9, "y" * 500, True), sc.Unit(10, 10, "z" * 50)]
        self.assertEqual([len(g) for g in sc.group(us, max_chars=200, min_chars=10)], [1, 1, 1])

    def test_embedding_similarity_is_used_when_set(self):
        class Emb:
            def embed(self, texts):  # two orthogonal topics
                return [[1.0, 0.0] if "alpha" in t else [0.0, 1.0] for t in texts]
        us = [sc.Unit(i, i, ("alpha " if i < 3 else "beta ") * 30) for i in range(6)]
        sc.set_embedder(Emb())
        try:
            scores = sc.gap_scores(us)
        finally:
            sc.set_embedder(None)
        self.assertEqual(min(range(len(scores)), key=scores.__getitem__), 2)


class MarkdownSections(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"KB_PROSE_CHUNKING": "semantic"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _long_doc(self):
        a = " ".join(_para("coverage mesh", 25, "gathers source cells for the intersection"))
        b = " ".join(_para("normalization weight", 25, "divides mapped fields by norm8wt values"))
        return ["# Remapping", "", a + " " + b]  # one very long line, as crawled HTML often gives

    def test_long_section_splits_by_sentences_with_exact_text(self):
        lines = self._long_doc()
        spans = split_markdown(lines, "doc")
        self.assertGreater(len(spans), 1)
        for sp in spans:
            body = span_body(lines, sp)
            self.assertLessEqual(len(body), MAX_CHARS + 200)
            self.assertTrue(1 <= sp.start <= sp.end <= len(lines))
        joined = " ".join(span_body(lines, sp) for sp in spans)
        for sentence in sc._split_sentences(lines[2]):  # nothing lost, nothing repeated
            self.assertEqual(joined.count(sentence.strip()), 1, sentence)

    def test_short_sections_are_unchanged(self):
        lines = ["# A", "short text.", "# B", "more text."]
        self.assertEqual([(s.start, s.end, s.text) for s in split_markdown(lines, "d")],
                         [(1, 2, None), (3, 4, None)])

    def test_lines_mode_is_the_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KB_PROSE_CHUNKING", None)
            spans = split_markdown(self._long_doc(), "doc")
        self.assertTrue(all(sp.text is None for sp in spans))


if __name__ == "__main__":
    unittest.main()
