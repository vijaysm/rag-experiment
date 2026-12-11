"""Bitbucket permalinks and the publications pipeline (offline)."""

import json
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from kb_assistant.config import SourceConfig
from kb_assistant.ingest import publications as pub
from kb_assistant.ingest.git_repo import blob_url
from kb_assistant.ingest.local_docs import ingest_local_docs
from kb_assistant.store import Store

OPENALEX_WORK = {
    "id": "https://openalex.org/W1",
    "doi": "https://doi.org/10.1029/2018MS001603",
    "display_name": "The DOE E3SM Coupled Model Version 1: Overview and Evaluation",
    "publication_year": 2019,
    "authorships": [{"author": {"display_name": "Jean-Christophe Golaz"}},
                    {"author": {"display_name": "Peter M. Caldwell"}},
                    {"author": {"display_name": "Luke Van Roekel"}}],
    "primary_location": {"source": {"display_name": "Journal of Advances in Modeling Earth Systems"}},
    "abstract_inverted_index": {"E3SM": [1], "This": [0], "paper": [2], "describes": [3]},
    "best_oa_location": {"pdf_url": "https://example.org/golaz.pdf"},
    "cited_by_count": 900,
    "type": "article",
}

BIB = textwrap.dedent('''\
    @article{golaz2019doe,
      title={The DOE E3SM coupled model version 1: Overview and evaluation at standard resolution},
      author={Golaz, Jean-Christophe and Caldwell, Peter M and Van Roekel, Luke P},
      journal={Journal of Advances in Modeling Earth Systems},
      volume={11},
      year={2019},
      doi={10.1029/2018MS001603}
    }
    @inproceedings{example2021,
      title={A fictional study of remapping weights for testing},
      author={Example, Alice B and Sample, Bob},
      booktitle={Proceedings of Test Fixtures},
      year={2021}
    }
    ''')


class Permalinks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_bitbucket_and_github_permalinks(self):
        self.assertEqual(blob_url("https://bitbucket.org/fathomteam/moab", "abc", "tools/x.cpp", 3, 9),
                         "https://bitbucket.org/fathomteam/moab/src/abc/tools/x.cpp#lines-3:9")
        self.assertEqual(blob_url("https://github.com/E3SM-Project/E3SM", "abc", "a.md", 5, 5),
                         "https://github.com/E3SM-Project/E3SM/blob/abc/a.md#L5")


class Publications(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cat = self.dir / "e3sm.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_openalex_record_and_citation(self):
        p = pub.paper_from_openalex(OPENALEX_WORK)
        self.assertEqual(p["doi"], "10.1029/2018ms001603")
        self.assertEqual(p["abstract"], "This E3SM paper describes")
        self.assertEqual(pub.format_citation(p),
                         "Jean-Christophe Golaz et al. (2019). The DOE E3SM Coupled Model Version 1: "
                         "Overview and Evaluation. Journal of Advances in Modeling Earth Systems. "
                         "https://doi.org/10.1029/2018ms001603")

    def test_fetch_paginates_and_stops(self):
        pages = [{"results": [OPENALEX_WORK], "meta": {"next_cursor": "c2"}},
                 {"results": [dict(OPENALEX_WORK, id="W2", doi=None)], "meta": {"next_cursor": "c3"}},
                 {"results": [], "meta": {}}]
        with mock.patch.object(pub, "_get_json", side_effect=pages) as get:
            papers = pub.fetch_openalex("E3SM", max_results=10, since_year=2014, mailto="me@x.org")
        self.assertEqual(len(papers), 2)
        url = get.call_args_list[0].args[0]
        self.assertIn("search=E3SM", url)
        self.assertIn("from_publication_date%3A2014-01-01", url)
        self.assertIn("mailto=me%40x.org", url)

    def test_bibtex_and_merge_dedupes_by_doi(self):
        bib = pub.parse_bibtex(BIB)
        self.assertEqual(len(bib), 2)
        self.assertEqual(bib[0]["authors"][0], "Jean-Christophe Golaz")
        self.assertEqual(bib[1]["venue"], "Proceedings of Test Fixtures")
        self.assertEqual(bib[1]["authors"], ["Alice B Example", "Bob Sample"])
        pub.merge_into_catalog(self.cat, [pub.paper_from_openalex(OPENALEX_WORK)])
        added, updated = pub.merge_into_catalog(self.cat, bib)
        self.assertEqual((added, updated), (1, 1))
        cat = pub.load_catalog(self.cat)
        self.assertEqual(len(cat), 2)
        # the OpenAlex title is kept; BibTeX only fills blanks
        self.assertTrue(cat[0]["title"].startswith("The DOE E3SM Coupled Model Version 1: Overview"))

    def test_ingest_and_search_carry_citation(self):
        pub.merge_into_catalog(self.cat, [pub.paper_from_openalex(OPENALEX_WORK)])
        src = SourceConfig(name="e3sm-papers", type="publications", local_path=self.cat)
        chunks = list(pub.ingest_publications(src, "e3sm"))
        self.assertEqual(len(chunks), 1)  # no PDF downloaded
        c = chunks[0]
        self.assertEqual(c.url, "https://doi.org/10.1029/2018ms001603")
        self.assertTrue(c.cite.startswith("Jean-Christophe Golaz et al. (2019)"))
        store = Store(self.dir / "kb.sqlite")
        store.add_chunks(chunks)
        hit = store.search("E3SM coupled model version 1 overview", k=1)[0]
        self.assertEqual(hit.chunk.cite, c.cite)
        store.db.close()

    def test_local_doc_sidecar_citation(self):
        docs = self.dir / "manuscripts"
        docs.mkdir()
        (docs / "notes.md").write_text("# Remapping notes\nUse mbtempest for weights.\n")
        (docs / "notes.md.meta.yaml").write_text(
            "doi: 10.0000/fixture.1\ntitle: Remapping notes for testing\n"
            "authors: [Alice Example]\nyear: 2021\nvenue: Test Journal\n")
        src = SourceConfig(name="manuscripts", type="local_docs", local_path=docs, include=["**/*.md"])
        (c,) = list(ingest_local_docs(src, "e3sm"))
        self.assertEqual(c.url, "https://doi.org/10.0000/fixture.1")
        self.assertEqual(c.cite, "Alice Example (2021). Remapping notes for testing. Test Journal. "
                                 "https://doi.org/10.0000/fixture.1")

    def test_knowledge_page_frontmatter_becomes_meta(self):
        kb = self.dir / "knowledge"
        kb.mkdir()
        (kb / "comm-graphs.md").write_text(textwrap.dedent("""\
            ---
            id: comm-graphs
            title: Communication graphs
            summary: How iMOAB matches GLOBAL_ID values between two applications.
            kind: concept
            level: intermediate
            tags:
              component: [imoab]
              topic: [comm-graph, field-transfer]
            sources: [moab:src/iMOAB.cpp]
            status: reviewed
            reviewed_by: Jane Expert
            reviewed_on: 2026-12-11
            ---

            # Communication graphs

            ParCommGraph objects are built by a hashed rendezvous.
            """))
        src = SourceConfig(name="knowledge", type="local_docs", local_path=kb, include=["**/*.md"])
        chunks = list(ingest_local_docs(src, "moab"))
        self.assertTrue(chunks)
        c = chunks[0]
        self.assertEqual(c.kind, "doc")
        self.assertNotIn("status: reviewed", c.text)  # frontmatter is not indexed as text
        self.assertEqual((c.meta["status"], c.meta["reviewed_by"], c.meta["reviewed_on"]),
                         ("reviewed", "Jane Expert", "2026-12-11"))
        self.assertIn("Tags: comm-graph, field-transfer, imoab", c.text)
        self.assertIn("ParCommGraph", c.text)
        self.assertEqual(c.meta["id"], "comm-graphs")
        self.assertEqual(c.meta["tags"], ["component:imoab", "topic:comm-graph", "topic:field-transfer"])
        self.assertEqual(c.start_line, 16)  # the heading's line in the file, frontmatter counted

    def test_plain_markdown_without_frontmatter_unchanged(self):
        docs = self.dir / "plain"
        docs.mkdir()
        (docs / "a.md").write_text("---\n\n# Title\nbody text here\n")  # a rule, not frontmatter
        src = SourceConfig(name="plain", type="local_docs", local_path=docs, include=["**/*.md"])
        chunks = list(ingest_local_docs(src, "e3sm"))
        self.assertTrue(chunks)
        for c in chunks:
            self.assertEqual(c.kind, "paper")
            self.assertNotIn("Page:", c.text)


if __name__ == "__main__":
    unittest.main()
