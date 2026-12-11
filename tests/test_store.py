import sqlite3
import tempfile
import unittest
from pathlib import Path

from kb_assistant.facts import Fact
from kb_assistant.store import SCHEMA_VERSION, Store, content_hash, fts_query, identifiers

OLD_FACTS_DDL = """
CREATE TABLE facts (
    domain TEXT, kind TEXT, key TEXT, key_lower TEXT, path TEXT, line INT, url TEXT,
    version TEXT, data TEXT, extra_keys TEXT,
    PRIMARY KEY (domain, kind, key, path, line)
);
"""

# chunks as written before schema versioning (no text_hash column, user_version 0)
OLD_CHUNKS_DDL = """
CREATE TABLE chunks (
    id TEXT PRIMARY KEY, domain TEXT, source TEXT, kind TEXT, path TEXT, title TEXT,
    text TEXT, start_line INT, end_line INT, url TEXT, version TEXT, acl_group TEXT,
    meta TEXT
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(title, path, text, chunk_id UNINDEXED, tokenize = 'porter unicode61');
"""


class QueryHelpersTest(unittest.TestCase):
    def test_identifiers(self):
        found = identifiers("how does iMOAB_GetMeshInfo relate to GenerateOfflineMap and mbtempest")
        self.assertLessEqual({"iMOAB_GetMeshInfo", "GenerateOfflineMap", "mbtempest"}, set(found))
        self.assertNotIn("relate", found)
        self.assertNotIn("how", found)

    def test_identifiers_keep_snake_case_and_class_names(self):
        found = identifiers("is seq_map_mod related to ParallelComm?")
        self.assertIn("seq_map_mod", found)
        self.assertIn("ParallelComm", found)

    def test_fts_query_adds_identifier_phrase(self):
        q = fts_query("what does iMOAB_GetMeshInfo do?")
        self.assertIn('"imoab getmeshinfo"', q)
        self.assertNotIn('"what"', q)


class StoreFactsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = Store(Path(self._tmp.name) / "kb.sqlite")
        self.addCleanup(self.store.db.close)
        self.store.add_facts(
            "moab",
            [
                Fact("imoab_call", "iMOAB_GetMeshInfo", "a.F90", 3, {"routine": "r"}, source="e3sm"),
                Fact("imoab_call", "iMOAB_GetMeshInfo", "a.F90", 9, {"routine": "r"}, source="e3sm"),
                Fact("imoab_call", "iMOAB_GetMeshInfo", "t.cpp", 3, {}, source="moab", doc_url="https://x/y.html"),
                Fact("imoab_call", "iMOAB_GetMeshInfoX", "t.cpp", 4, {}, source="moab"),
                Fact("tool", "mbcmpfiles", "tools/compareFiles.cpp", 1, {}, source="moab",
                     extra_keys=["mbcmpfiles", "comparefiles"]),
                Fact("tool", "x_y", "tools/xy.cpp", 1, {}, source="moab", extra_keys=["x_y"]),
            ],
            {"moab": "v1", "e3sm": "v2"},
        )

    def test_lookup_all_rows_case_insensitive(self):
        rows = self.store.lookup("imoab_call", "IMOAB_getmeshinfo", "moab")
        self.assertEqual([(r["source"], r["path"], r["line"]) for r in rows],
                         [("e3sm", "a.F90", 3), ("e3sm", "a.F90", 9), ("moab", "t.cpp", 3)])
        self.assertEqual(rows[2]["doc_url"], "https://x/y.html")
        self.assertIsNone(rows[0]["doc_url"])
        self.assertEqual(set(rows[0]), {"kind", "key", "path", "line", "url", "doc_url", "source", "data",
                                        "version", "domain", "cite"})

    def test_lookup_source_filter_and_limit(self):
        self.assertEqual(len(self.store.lookup("imoab_call", "iMOAB_GetMeshInfo", "moab", source="e3sm")), 2)
        self.assertEqual(len(self.store.lookup("imoab_call", "iMOAB_GetMeshInfo", "moab", limit=1)), 1)
        self.assertEqual(self.store.lookup("imoab_call", "iMOAB_GetMeshInfo", "other"), [])

    def test_lookup_by_extra_key(self):
        self.assertEqual([r["key"] for r in self.store.lookup("tool", "compareFiles", "moab")], ["mbcmpfiles"])

    def test_lookup_treats_like_wildcards_literally(self):
        # "_" and "%" must not act as wildcards in the alias match
        self.assertEqual(self.store.lookup("tool", "xzy", "moab"), [])
        self.assertEqual(self.store.lookup("tool", "%", "moab"), [])
        self.assertEqual(self.store.lookup("tool", "compare", "moab"), [])

    def test_count_facts_per_source(self):
        self.assertEqual(self.store.count_facts("imoab_call", "imoab_getmeshinfo", "moab"), {"e3sm": 2, "moab": 1})
        self.assertEqual(self.store.count_facts("imoab_call", "nope", "moab"), {})

    def test_list_facts(self):
        self.assertEqual([r["key"] for r in self.store.list_facts("tool", "moab")], ["mbcmpfiles", "x_y"])
        self.assertEqual(len(self.store.list_facts("imoab_call", "moab", source="moab")), 2)

    def test_same_key_and_location_in_two_sources_kept(self):
        self.store.add_facts("moab", [Fact("imoab_call", "iMOAB_GetMeshInfo", "a.F90", 3, {}, source="moab")], {})
        self.assertEqual(self.store.count_facts("imoab_call", "iMOAB_GetMeshInfo", "moab"), {"e3sm": 2, "moab": 2})


class SchemaTest(unittest.TestCase):
    def test_old_facts_table_migrated_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.sqlite"
            db = sqlite3.connect(path)
            db.executescript(OLD_FACTS_DDL)
            db.execute("INSERT INTO facts VALUES ('e3sm','compset','WCYCL1850','wcycl1850','c.xml',3,'u','v1',"
                       "'{}','[\"1850_EAM\"]')")
            db.commit()
            db.close()
            store = Store(path)
            self.addCleanup(store.db.close)
            (row,) = store.lookup("compset", "1850_eam", "e3sm")
            self.assertEqual((row["key"], row["source"], row["doc_url"], row["version"]), ("WCYCL1850", "", None, "v1"))
            self.assertEqual(store.schema_version(), SCHEMA_VERSION)

    def test_fresh_index_has_current_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "kb.sqlite")
            self.addCleanup(store.db.close)
            self.assertEqual(store.schema_version(), SCHEMA_VERSION)

    def test_unversioned_index_without_text_hash_upgrades(self):
        from kb_assistant.chunking import Chunk
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.sqlite"
            db = sqlite3.connect(path)
            db.executescript(OLD_CHUNKS_DDL)
            db.execute("INSERT INTO chunks VALUES ('c1','moab','moab','code','a.cpp','T','mesh text',1,9,'u','v','public','{}')")
            db.execute("INSERT INTO chunks_fts VALUES ('T','a.cpp','mesh text','c1')")
            db.commit()
            db.close()
            store = Store(path)
            self.addCleanup(store.db.close)
            self.assertEqual(store.schema_version(), SCHEMA_VERSION)
            (hit,) = store.search_bm25("mesh")
            self.assertEqual((hit.chunk.path, hit.chunk.text), ("a.cpp", "mesh text"))
            self.assertIsNone(store.db.execute("SELECT text_hash FROM chunks WHERE id='c1'").fetchone()[0])
            new = Chunk("moab", "moab", "code", "b.cpp", "U", "more text")
            store.add_chunks([new])
            self.assertEqual(store.db.execute("SELECT text_hash FROM chunks WHERE id=?", (new.id,)).fetchone()[0],
                             content_hash("U", "more text"))
            store.db.close()
            self.assertEqual(Store(path).schema_version(), SCHEMA_VERSION)  # reopening is a no-op

    def test_newer_index_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.sqlite"
            db = sqlite3.connect(path)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
            db.close()
            with self.assertRaisesRegex(RuntimeError, "schema version"):
                Store(path)


class VectorSearchTest(unittest.TestCase):
    """search_vector keeps the vectors in memory; filters must still apply before ranking."""

    def setUp(self):
        import numpy as np
        from kb_assistant.chunking import Chunk
        self.np = np
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = Store(Path(self._tmp.name) / "kb.sqlite")
        self.chunks = [
            Chunk("e3sm", "docs", "doc", "a.md", "A", "public text"),
            Chunk("e3sm", "confluence", "doc", "b.md", "B", "internal text", acl_group="e3sm-internal"),
            Chunk("moab", "docs", "doc", "c.md", "C", "moab text"),
        ]
        self.store.add_chunks(self.chunks)
        self.store.add_vectors([c.id for c in self.chunks],
                               np.array([[1, 0], [0.99, 0.1], [0.5, 0.5]], dtype=np.float32))

    def paths(self, **kw):
        return [h.chunk.path for h in self.store.search_vector(self.np.array([1, 0], dtype=self.np.float32), **kw)]

    def test_rank_and_filters(self):
        self.assertEqual(self.paths(k=3), ["a.md", "b.md", "c.md"])
        self.assertEqual(self.paths(k=3, acl_groups=["public"]), ["a.md", "c.md"])
        self.assertEqual(self.paths(k=3, domain="moab"), ["c.md"])
        self.assertEqual(self.paths(k=3, source="confluence"), ["b.md"])
        self.assertEqual(self.paths(k=3, acl_groups=[]), [])
        self.assertEqual(self.store.search_vector(self.np.ones(3, dtype=self.np.float32)), [])

    def test_cache_follows_writes(self):
        self.paths(k=3)  # fill the cache
        self.store.clear_source("e3sm", "docs")
        self.assertEqual(self.paths(k=3), ["b.md", "c.md"])
        self.store.add_vectors([self.chunks[2].id], self.np.array([[2, 0]], dtype=self.np.float32))
        self.assertEqual(self.paths(k=1), ["c.md"])


class CapPerDocument(unittest.TestCase):
    def _hits(self, paths, kind="doc"):
        from kb_assistant.chunking import Chunk
        from kb_assistant.store import Hit
        return [Hit(Chunk(domain="d", source="s", kind=kind, path=p, title=f"{p}#{i}", text="t",
                          start_line=i + 1, end_line=i + 1), 1.0 / (i + 1)) for i, p in enumerate(paths)]

    def test_extra_chunks_of_one_document_move_behind_others(self):
        from kb_assistant.store import cap_per_document
        hits = self._hits(["a.md", "a.md", "a.md", "b.F90", "a.md", "c.h"])
        out = [h.chunk.title for h in cap_per_document(hits, 2)]
        self.assertEqual(out, ["a.md#0", "a.md#1", "b.F90#3", "c.h#5", "a.md#2", "a.md#4"])

    def test_cap_off_and_facts_uncapped(self):
        from kb_assistant.store import cap_per_document
        hits = self._hits(["a.md", "a.md", "a.md"])
        self.assertEqual(cap_per_document(hits, 0), hits)
        for kind in ("fact", "paper"):
            same = self._hits(["x"] * 3, kind=kind)
            self.assertEqual(cap_per_document(same, 1), same)

    def test_search_applies_the_cap(self):
        from kb_assistant.chunking import Chunk
        with tempfile.TemporaryDirectory() as d:
            s = Store(Path(d) / "kb.sqlite")
            s.add_chunks([Chunk(domain="d", source="s", kind="doc", path="long.md", title=f"part {i}",
                                text="coverage mesh intersection on the sphere", start_line=i * 10 + 1,
                                end_line=i * 10 + 9) for i in range(5)]
                         + [Chunk(domain="d", source="s", kind="code", path="iMOAB.cpp", title="intx",
                                  text="ComputeMeshIntersectionOnSphere coverage mesh intersection",
                                  start_line=1, end_line=9)])
            s.commit()
            top = [h.chunk.path for h in s.search("coverage mesh intersection", k=3, max_per_doc=2)]
            self.assertEqual(sorted(top), ["iMOAB.cpp", "long.md", "long.md"])
            uncapped = [h.chunk.path for h in s.search("coverage mesh intersection", k=6, max_per_doc=0)]
            self.assertEqual(uncapped.count("long.md"), 5)
            s.db.close()
