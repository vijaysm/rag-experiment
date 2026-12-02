import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

from fixtures import DOCS_BASE as BASE
from fixtures import build_fixture
from kb_assistant.apidocs import ApiDocIndex, fetch_apidocs, parse_search_file, section_files


class ApiDocsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.cache = build_fixture(self.root)["apidocs"]
        self.idx = ApiDocIndex.load(self.cache)

    def test_loaded(self):
        self.assertTrue(self.idx.available)
        self.assertEqual(self.idx.version, "5.6.0")

    def test_imoab_c_link(self):
        self.assertEqual(
            self.idx.resolve("iMOAB_GetMeshInfo", "imoab_c"), (BASE + "group__iMOABQuery.html#ga696c0", "")
        )

    def test_fortran_entry_separate_from_c(self):
        self.assertEqual(
            self.idx.resolve("iMOAB_GetMeshInfo", "imoab_fortran")[0],
            BASE + "interfaceimoab_1_1iMOAB__GetMeshInfo.html#a041f9",
        )
        # the lower-case Fortran name must not satisfy a C lookup
        self.assertIsNone(self.idx.resolve("imoab_getmeshinfo", "imoab_c")[0])

    def test_absent_symbol_reports_reason(self):
        self.assertEqual(
            self.idx.resolve("iMOAB_ResolveSharedEntities", "imoab_c"), (None, "not in published docs 5.6.0")
        )

    def test_member_and_class(self):
        self.assertEqual(self.idx.resolve("load_file", "member", "moab::Core")[0], BASE + "classmoab_1_1Core.html#a11")
        self.assertEqual(
            self.idx.resolve("load_file", "member", "moab::Interface")[0], BASE + "classmoab_1_1Interface.html#a22"
        )
        self.assertEqual(self.idx.resolve("Core", "class")[0], BASE + "classmoab_1_1Core.html")
        self.assertIsNone(self.idx.resolve("Core", "class", "other")[0])

    def test_file_and_page(self):
        self.assertEqual(self.idx.resolve("iMOAB.h", "file")[0], BASE + "iMOAB_8h.html")
        self.assertEqual(self.idx.resolve("tools_mbsize", "page")[0], BASE + "tools_mbsize.html")
        self.assertEqual(self.idx.resolve("userguide", "page")[0], BASE + "userguide.html")

    def test_ambiguous_file(self):
        text = (
            "var searchData=\n[\n"
            "  ['main_2ecpp_1',['main.cpp',['../a_2main_8cpp.html',1,'(Global Namespace)'],"
            "['../b_2main_8cpp.html',1,'(Global Namespace)']]]\n];\n"
        )
        (self.cache / "files_0.js").write_text(text)
        idx = ApiDocIndex.load(self.cache)
        self.assertEqual(idx.resolve("main.cpp", "file"), (None, "ambiguous in published docs 5.6.0"))

    def test_missing_cache(self):
        empty = self.root / "empty"
        empty.mkdir()
        idx = ApiDocIndex.load(empty)
        self.assertFalse(idx.available)
        self.assertEqual(idx.resolve("Core", "class"), (None, "api docs cache missing"))
        self.assertEqual(idx.lookup("Core"), [])

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            self.idx.resolve("Core", "klass")

    def test_html_entities_unescaped(self):
        syms = [e.symbol for e in self.idx.entries if e.section == "pages"]
        self.assertIn("User's Guide", syms)

    def test_duplicate_targets_collapse(self):
        hits = [e for e in self.idx.entries if e.symbol == "iMOAB_GetMeshInfo"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].descriptor, "iMOAB_GetMeshInfo(iMOAB_AppID pid, int *n):\xa0iMOAB.cpp")

    def test_lookup_case_insensitive_all_sections(self):
        urls = {e.url for e in self.idx.lookup("IMOAB_GETMESHINFO")}
        self.assertEqual(len(urls), 2)

    def test_malformed_entry_skipped_and_counted(self):
        text = "var searchData=\n[\n  ['ok_1',['Ok',['../ok.html',1,'']]],\n  ['bad_2',['Bad',[oops]]]\n];\n"
        entries, skipped = parse_search_file(text, "classes", BASE, count_skipped=True)
        self.assertEqual([e.symbol for e in entries], ["Ok"])
        self.assertEqual(skipped, 1)

    def test_section_files_numbered_in_hex(self):
        searchdata = (
            'var indexSectionsWithContent =\n{\n  0: "abcdefghijklmnopqrs"\n};\n'
            'var indexSectionNames =\n{\n  0: "functions"\n};\n'
        )
        files = section_files(searchdata)
        self.assertEqual(len(files), 19)
        self.assertEqual(files[9:12], ["functions_9.js", "functions_a.js", "functions_b.js"])
        self.assertEqual(files[15:17], ["functions_f.js", "functions_10.js"])
        self.assertEqual(files[-1], "functions_12.js")

    def test_fetch_writes_manifest(self):
        served = {
            "index.html": (self.cache / "index.html").read_bytes(),
            "search/searchdata.js": (self.cache / "searchdata.js").read_bytes(),
        }
        for name in ("classes_0.js", "files_0.js", "functions_0.js", "pages_0.js"):
            served["search/" + name] = (self.cache / name).read_bytes()
        requested = []

        def opener(url, timeout=None):
            requested.append(url)
            assert url.startswith(BASE), url
            key = url[len(BASE):]
            if key not in served:
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
            return io.BytesIO(served[key])

        out = self.root / "out"
        m = fetch_apidocs(BASE, out, opener=opener)
        self.assertEqual(m["version"], "5.6.0")
        self.assertIn("functions_0.js", m["fetched_files"])
        # functions has 2 letters ("il") -> functions_1.js requested, 404 recorded not raised
        self.assertIn("functions_1.js", m["missing"])
        self.assertNotIn(BASE + "search/all_0.js", requested)
        self.assertEqual(json.loads((out / "manifest.json").read_text())["base_url"], BASE)
        self.assertEqual(len(m["sha256"]["functions_0.js"]), 64)
        idx = ApiDocIndex.load(out)
        self.assertEqual(idx.resolve("Core", "class")[0], BASE + "classmoab_1_1Core.html")


if __name__ == "__main__":
    unittest.main()
