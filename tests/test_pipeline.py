"""End-to-end ingest of the tiny fake MOAB/TempestRemap/MCT/E3SM trees."""

import shutil
import tempfile
import textwrap
import unittest
from pathlib import Path

from fixtures import DOCS_BASE as BASE
from fixtures import FILES, build_fixture, fixture_domain
from kb_assistant.chunking import split_code, split_markdown
from kb_assistant.ingest import matches
from kb_assistant.pipeline import ingest_domain
from kb_assistant.store import Store


def _search(store, domain, query, **kw):
    """Search hits as the dicts these tests compare."""
    return [{"path": h.chunk.path, "url": h.chunk.url, "kind": h.chunk.kind, "source": h.chunk.source, "text": h.chunk.text,
             "doc_url": h.chunk.meta.get("doc_url") or None} for h in store.search(query, domain=domain, **kw)]


class UnitTests(unittest.TestCase):
    def test_glob(self):
        self.assertTrue(matches("docs/a/b.md", ["docs/**/*.md"]))
        self.assertTrue(matches("docs/b.md", ["docs/**/*.md"]))
        self.assertFalse(matches("src/b.md", ["docs/**/*.md"]))
        self.assertTrue(matches("components/eam/cime_config/x.xml", ["components/*/cime_config/**/*.xml"]))

    def test_markdown_sections(self):
        lines = ["# A", "x", "## B", "y", "### C", "z", "## D", "w"]
        titles = [s.title for s in split_markdown(lines, "doc")]
        self.assertEqual(titles, ["A", "A > B", "A > B > C", "A > D"])

    def test_fortran_units(self):
        lines = textwrap.dedent(FILES["mct/mct/m_Rearranger.F90"]).splitlines()
        titles = [s.title for s in split_code(lines, "fortran", "f")]
        self.assertEqual(titles, ["f: module m_Rearranger", "f: subroutine init_"])


class _Ingested(unittest.TestCase):
    apidocs = True
    drop = ()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.dirs = build_fixture(base)
        for name in self.drop:
            shutil.rmtree(self.dirs[name])
        self.cfg = fixture_domain(self.dirs, apidocs=self.apidocs)
        self.store = Store(base / "kb.sqlite")
        self.addCleanup(self.store.db.close)
        self.rep = ingest_domain(self.cfg, self.store)

    def chunks(self, source, path):
        rows = self.store.db.execute(
            "SELECT id FROM chunks WHERE domain='moab' AND source=? AND path=?", (source, path)).fetchall()
        return [r[0] for r in rows]

    def hit_for(self, query, path, **kw):
        return next(h for h in _search(self.store, "moab", query, k=10, **kw) if h["path"] == path)


class EndToEnd(_Ingested):
    def test_report_counts(self):
        rep = self.rep
        self.assertEqual(rep["sources"]["moab"]["status"], "ok")
        self.assertEqual(rep["sources"]["mct"], {"status": "ok", "files": 1, "chunks": 2, "revision": "",
                                                 "rev_mismatch": None})
        self.assertTrue(rep["apidocs"]["available"])
        self.assertEqual(rep["apidocs"]["version"], "5.6.0")
        self.assertEqual(rep["tools_unparsed"], ["mbsize"])
        self.assertEqual(rep["extractors"]["imoab_api"], {"facts": 4, "failures": []})
        self.assertEqual(rep["extractors"]["driver_pairs"]["facts"], 3)
        self.assertEqual(self.store.stats()["facts"]["tool"], 4)

    def test_apidocs_version_recorded_as_source(self):
        rows = {s["source"]: s for s in self.store.stats()["sources"]}
        self.assertEqual((rows["apidocs"]["version"], rows["apidocs"]["chunks"]), ("5.6.0", 0))

    def test_apidocs_version_dropped_when_cache_goes_missing(self):
        ingest_domain(fixture_domain(self.dirs, apidocs=False), self.store)
        self.assertNotIn("apidocs", {s["source"] for s in self.store.stats()["sources"]})

    def test_partial_ingest_without_apidocs_cache_keeps_api_doc_facts(self):
        before = self.store.stats()["facts"].get("api_doc", 0)
        self.assertGreater(before, 0)
        rep = ingest_domain(fixture_domain(self.dirs, apidocs=False), self.store, only=["mct"])
        self.assertEqual(self.store.stats()["facts"].get("api_doc", 0), before)
        self.assertIn("kept", rep)
        self.assertIn("apidocs", {s["source"] for s in self.store.stats()["sources"]})

    def test_excluded_and_contains(self):
        self.assertEqual(self.chunks("moab", "test/unrelated.cpp"), [])
        self.assertEqual(self.chunks("e3sm", "components/eam/src/physics/zm_conv.F90"), [])
        self.assertTrue(self.chunks("e3sm", "components/eam/src/cpl/atm_comp_mct.F90"))

    def test_guide_chunk_doc_url(self):
        hit = _search(self.store, "moab", "MOAB Interface data model", k=5)[0]
        self.assertEqual(hit["path"], "doc/details/a_userguide.h")
        self.assertEqual(hit["doc_url"], BASE + "userguide.html#twoone")

    def test_guide_page_chunk_has_no_anchor(self):
        rows = self.store.db.execute(
            "SELECT title, meta FROM chunks WHERE path='doc/details/a_userguide.h' ORDER BY start_line").fetchall()
        import json
        urls = {title: json.loads(meta).get("doc_url") for title, meta in rows}
        self.assertEqual(urls["User's Guide"], BASE + "userguide.html")
        self.assertEqual(urls["User's Guide > 1. Introduction"], BASE + "userguide.html#introduction")

    def test_code_chunk_doc_url_file_page(self):
        self.assertEqual(self.hit_for("print_usage input_file", "tools/size.cpp", kind="code")["doc_url"],
                         BASE + "size_8cpp.html")
        self.assertIsNone(self.hit_for("computeDual imeshType", "tools/mbtempest.cpp", kind="code")["doc_url"])

    def test_tool_doc_markdown_uses_page_id(self):
        self.assertEqual(self.hit_for("entity types counts size statistics", "tools/docs/mbsize.md")["doc_url"],
                         BASE + "tools_mbsize.html")
        # tools_mbtempest is not a page of the published docs
        self.assertIsNone(self.hit_for("remapping weights TempestRemap", "tools/docs/mbtempest.md")["doc_url"])

    def test_doc_url_only_for_apidocs_source(self):
        hit = self.hit_for("seq_mctext_gsmapInit", "driver-mct/main/cplcomp_exchange_mod.F90", kind="code")
        self.assertIsNone(hit["doc_url"])
        self.assertGreater(self.rep["doc_url"]["resolved"], 0)
        self.assertGreater(self.rep["doc_url"]["unresolved"], 0)

    def test_lookup_multi_row(self):
        self.assertEqual(len(self.store.lookup("imoab_call", "imoab_getmeshinfo", "moab")), 2)
        self.assertEqual(self.store.count_facts("imoab_call", "iMOAB_GetMeshInfo", "moab"), {"e3sm": 1, "moab": 1})

    def test_identifier_query_hits_fact_first(self):
        hit = _search(self.store, "moab", "what does iMOAB_RegisterApplication do", k=5)[0]
        self.assertEqual(hit["path"], "src/moab/iMOAB.h")
        self.assertEqual((hit["kind"], hit["source"]), ("fact", "moab:facts"))
        self.assertIn("Signature: ErrCode iMOAB_RegisterApplication(", hit["text"])

    def test_fact_chunk_carries_doc_url(self):
        hit = _search(self.store, "moab", "iMOAB_GetMeshInfo", k=5)[0]
        self.assertEqual(hit["kind"], "fact")
        self.assertEqual(hit["doc_url"], BASE + "group__iMOABQuery.html#ga696c0")
        self.assertIn("/src/moab/iMOAB.h#lines-", hit["url"])

    def test_call_sites_and_api_docs_are_lookup_only(self):
        kinds = {r[0] for r in self.store.db.execute(
            "SELECT DISTINCT substr(title, 1, instr(title, ' ') - 1) FROM chunks WHERE kind='fact'")}
        self.assertEqual(kinds, {"imoab_function", "tool", "driver_pair"})

    def test_tool_alias_lookup(self):
        rows = self.store.lookup("tool", "compareFiles", "moab")
        self.assertEqual([r["key"] for r in rows], ["mbcmpfiles"])
        self.assertEqual(rows[0]["doc_url"], BASE + "tools_compareFiles.html")

    def test_api_doc_facts(self):
        rows = self.store.lookup("api_doc", "load_file", "moab")
        self.assertEqual(sorted(r["doc_url"] for r in rows),
                         [BASE + "classmoab_1_1Core.html#a11", BASE + "classmoab_1_1Interface.html#a22"])
        self.assertEqual({r["data"]["section"] for r in rows}, {"functions"})
        core = self.store.lookup("api_doc", "core", "moab")
        self.assertEqual([(r["key"], r["data"]["scope"]) for r in core], [("Core", "moab")])

    def test_search_source_filter_includes_its_facts(self):
        hits = _search(self.store, "moab", "iMOAB_GetMeshInfo", k=10, source="e3sm")
        self.assertTrue(hits)
        self.assertEqual({h["source"] for h in hits}, {"e3sm"})
        hits = _search(self.store, "moab", "iMOAB_GetMeshInfo", k=10, source="moab")
        self.assertEqual({h["source"] for h in hits}, {"moab", "moab:facts"})

    def test_acl_filter(self):
        self.assertEqual(_search(self.store, "moab", "iMOAB_GetMeshInfo", k=3, acl_groups=["internal"]), [])
        self.assertTrue(_search(self.store, "moab", "iMOAB_GetMeshInfo", k=3, acl_groups=["public"]))

    def test_other_domain_is_empty(self):
        self.assertEqual(_search(self.store, "other", "iMOAB_GetMeshInfo", k=3), [])

    def test_reingest_idempotent(self):
        before = self.store.stats()
        again = ingest_domain(self.cfg, self.store)
        after = self.store.stats()
        for s in before["sources"] + after["sources"]:
            s.pop("ingested_at")
        self.assertEqual(after, before)
        self.assertEqual(again["extractors"], self.rep["extractors"])

    def test_only_reingests_one_source_and_keeps_facts(self):
        before = self.store.stats()
        rep = ingest_domain(self.cfg, self.store, only=["mct"])
        self.assertEqual(list(rep["sources"]), ["mct"])
        after = self.store.stats()
        self.assertEqual((after["chunks"], after["facts"]), (before["chunks"], before["facts"]))


class MissingSourceAndNoApidocs(_Ingested):
    apidocs = False
    drop = ("mct",)

    def test_missing_source_and_no_apidocs(self):
        rep = self.rep
        self.assertEqual(rep["sources"]["mct"]["status"], "missing")
        self.assertEqual(rep["sources"]["moab"]["status"], "ok")
        self.assertFalse(rep["apidocs"]["available"])
        self.assertIsNone(_search(self.store, "moab", "MOAB Interface", k=1)[0]["doc_url"])
        self.assertEqual(rep["doc_url"]["resolved"], 0)
        self.assertEqual(rep["extractors"]["apidocs"]["facts"], 0)
        self.assertNotIn("apidocs", {s["source"] for s in self.store.stats()["sources"]})
        self.assertEqual(rep["extractors"]["imoab_api"]["facts"], 4)
        fn = self.store.lookup("imoab_function", "iMOAB_GetMeshInfo", "moab")[0]
        self.assertIsNone(fn["doc_url"])
        self.assertEqual(fn["data"]["doc_url_reason"], "api docs cache missing")


class MissingExtractorSource(_Ingested):
    drop = ("e3sm",)

    def test_extractor_on_missing_source_is_reported_not_fatal(self):
        self.assertEqual(self.rep["sources"]["e3sm"]["status"], "missing")
        self.assertEqual(self.rep["extractors"]["driver_pairs"]["facts"], 0)
        self.assertTrue(self.rep["extractors"]["driver_pairs"]["failures"])
        self.assertEqual(self.store.count_facts("imoab_call", "iMOAB_GetMeshInfo", "moab"), {"moab": 1})


if __name__ == "__main__":
    unittest.main()


class IncrementalVectorTest(unittest.TestCase):
    """An edited file can keep a chunk's id (same path, start line and title); its vector must not outlive its text."""

    def setUp(self):
        import numpy as np
        from kb_assistant.chunking import Chunk
        self.np, self.Chunk = np, Chunk
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = Store(Path(self._tmp.name) / "kb.sqlite")
        self.addCleanup(self.store.db.close)

    def chunk(self, text, version="A", path="src/iMOAB.cpp"):
        return self.Chunk("moab", "moab", "code", path, "iMOAB_SendMesh", text, 10, 40, version=version)

    def ingest(self, chunks):
        from kb_assistant.pipeline import _replace_chunks
        _replace_chunks(self.store, "moab", "moab", chunks, incremental=True)
        self.store.commit()

    def embed_all(self):
        ids = [i for i, _ in self.store.chunks_without_vectors("moab")]
        self.store.add_vectors(ids, self.np.ones((len(ids), 2), dtype=self.np.float32))

    def test_changed_text_drops_vector(self):
        first, other = self.chunk("sends the mesh"), self.chunk("unchanged", path="src/other.cpp")
        self.ingest([first, other])
        self.embed_all()
        edited = self.chunk("a rewritten algorithm", version="B")
        self.assertEqual(first.id, edited.id)
        self.ingest([edited, other])
        self.assertEqual(self.store.chunks_without_vectors("moab"),
                         [(edited.id, "iMOAB_SendMesh\na rewritten algorithm")])
        (row,) = self.store.db.execute("SELECT text, version FROM chunks WHERE id=?", (edited.id,))
        self.assertEqual(row, ("a rewritten algorithm", "B"))

    def test_unchanged_text_keeps_vector(self):
        self.ingest([self.chunk("sends the mesh")])
        self.embed_all()
        self.ingest([self.chunk("sends the mesh", version="B")])  # new revision, same text
        self.assertEqual(self.store.chunks_without_vectors("moab"), [])

    def test_chunks_without_hash_compare_text(self):
        same, edited = self.chunk("same text"), self.chunk("old text", path="src/b.cpp")
        self.ingest([same, edited])
        self.embed_all()
        self.store.db.execute("UPDATE chunks SET text_hash = NULL")  # as in an index from before text_hash
        self.ingest([self.chunk("same text"), self.chunk("new text", path="src/b.cpp")])
        self.assertEqual([i for i, _ in self.store.chunks_without_vectors("moab")], [edited.id])
