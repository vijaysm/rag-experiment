import tempfile
import textwrap
import unittest
from pathlib import Path

from fixtures import FILES, build_fixture, fixture_sources
from kb_assistant.chunking import language_of, split_doxygen_guide, split_file
from kb_assistant.ingest.git_repo import ingest_git_repo


def _lines(key: str) -> list[str]:
    return textwrap.dedent(FILES[key]).splitlines()


class DoxygenGuideTest(unittest.TestCase):
    def test_guide_split(self):
        spans = split_doxygen_guide("\n".join(_lines("moab/doc/details/a_userguide.h")))
        self.assertEqual(
            [s.title for s in spans],
            ["User's Guide", "User's Guide > 1. Introduction", "User's Guide > 1. Introduction > 2.1. MOAB Interface"],
        )
        self.assertEqual(spans[0].meta, {"page": "userguide", "anchor": ""})
        self.assertEqual(spans[1].meta, {"page": "userguide", "anchor": "introduction"})
        self.assertEqual([(s.start, s.end) for s in spans], [(1, 2), (3, 6), (7, 11)])

    def test_heading_stack_and_prefixes(self):
        text = "\n".join(
            [
                "// licence text",
                "/** @page devguide Developer's Guide",
                " *\\section a  One  ",
                "  \\subsection a1 One.One",
                "  \\subsubsection a1x Deep",
                " * @section b Two",
                "see \\ref a and the \\section word in prose",
                "*/",
            ]
        )
        spans = split_doxygen_guide(text)
        self.assertEqual(
            [s.title for s in spans],
            [
                "(preamble)",
                "Developer's Guide",
                "Developer's Guide > One",
                "Developer's Guide > One > One.One",
                "Developer's Guide > One > One.One > Deep",
                "Developer's Guide > Two",
            ],
        )
        self.assertEqual(spans[0].meta, {})
        self.assertEqual(spans[4].meta, {"page": "devguide", "anchor": "a1x"})
        self.assertEqual((spans[5].start, spans[5].end), (6, 8))

    def test_plain_header_not_guide(self):
        kind, spans = split_file(_lines("moab/src/moab/iMOAB.h"), "src/moab/iMOAB.h", "src/moab/iMOAB.h")
        self.assertEqual(kind, "code")
        self.assertTrue(all(s.meta == {} for s in spans))

    def test_guide_file_is_doc(self):
        kind, spans = split_file(_lines("moab/doc/details/a_userguide.h"), "doc/details/a_userguide.h", "x")
        self.assertEqual(kind, "doc")
        self.assertEqual(spans[2].meta["anchor"], "twoone")
        kind, _ = split_file(["@page p Title", "text"], "doc/extra.dox", "x")
        self.assertEqual(kind, "doc")

    def test_long_section_windows(self):
        lines = ["/*! \\page big Big Page", "\\section long Long Section"] + [f"line {i}" for i in range(300)] + ["*/"]
        _, spans = split_file(lines, "doc/details/big.h", "x")
        long = [s for s in spans if s.title.startswith("Big Page > Long Section")]
        self.assertGreater(len(long), 1)
        self.assertTrue(all(s.meta == {"page": "big", "anchor": "long"} for s in long))
        self.assertEqual(long[-1].end, 303)

    def test_languages(self):
        self.assertEqual(language_of("doc/user.dox"), "doxygen")
        self.assertEqual(language_of("src/legacy.F"), "fortran")
        self.assertEqual(language_of("main/hdf5_init_workaround.c"), "cpp")

    def test_chunk_meta_carries_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = build_fixture(Path(tmp))
            moab = next(s for s in fixture_sources(dirs) if s.name == "moab")
            chunks = [c for c in ingest_git_repo(moab, "moab") if c.path == "doc/details/a_userguide.h"]
        self.assertEqual([c.kind for c in chunks], ["doc"] * 3)
        self.assertEqual({k: chunks[1].meta[k] for k in ("page", "anchor")}, {"page": "userguide", "anchor": "introduction"})
        self.assertEqual(chunks[1].title, "User's Guide > 1. Introduction")


if __name__ == "__main__":
    unittest.main()
