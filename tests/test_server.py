import shutil
import tempfile
import unittest
from pathlib import Path

from fixtures import DOCS_BASE as BASE
from fixtures import build_fixture, fixture_domain
from kb_assistant.pipeline import ingest_domain
from kb_assistant.server import MAX_READ_LINES, build_server, build_tools
from kb_assistant.store import Store


class _Base(unittest.TestCase):
    apidocs = True
    extra_files: dict[str, str] = {}  # written into the fixture tree before indexing

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.dirs = build_fixture(base)
        for rel, content in self.extra_files.items():
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            (base / rel).write_text(content)
        self.cfg = fixture_domain(self.dirs, apidocs=self.apidocs)
        self.db = base / "kb.sqlite"
        self.store = Store(self.db)
        self.addCleanup(self.store.db.close)
        ingest_domain(self.cfg, self.store)
        self.tools = build_tools(self.store, self.cfg)


class ToolsTest(_Base):
    def test_tool_names(self):
        self.assertEqual(sorted(self.tools), [
            "compare_drivers", "find_imoab_calls", "list_sources", "list_tools", "lookup_api_doc",
            "lookup_imoab_function", "lookup_tool", "read_file", "search"])

    def test_search_hit_fields(self):
        hits = self.tools["search"]("MOAB Interface data model", k=3)
        self.assertLessEqual(len(hits), 3)
        self.assertEqual(set(hits[0]), {"title", "path", "source", "kind", "domain", "start_line", "end_line",
                                        "version", "url", "doc_url", "cite", "text"})
        self.assertEqual(hits[0]["doc_url"], BASE + "userguide.html#twoone")

    def test_search_source_filter_and_k_clamp(self):
        hits = self.tools["search"]("iMOAB_GetMeshInfo", k=1000, source="e3sm")
        self.assertTrue(hits)
        self.assertEqual({h["source"] for h in hits}, {"e3sm"})
        self.assertEqual(len(self.tools["search"]("iMOAB_GetMeshInfo", k=0)), 1)
        self.assertEqual(self.tools["search"]("iMOAB_GetMeshInfo", source="nope"),
                         {"error": "unknown source", "sources": ["e3sm", "mct", "moab", "tempestremap"]})

    def test_lookup_imoab_function(self):
        fn = self.tools["lookup_imoab_function"]("imoab_getmeshinfo")
        self.assertEqual(fn["name"], "iMOAB_GetMeshInfo")
        self.assertEqual(fn["call_sites"], {"e3sm": 1, "moab": 1})
        self.assertTrue(fn["doc_url"].startswith(BASE))
        self.assertTrue(fn["fortran_doc_url"].startswith(BASE))
        self.assertEqual(fn["operations"], "Not Collective")
        self.assertIn("iMOAB_GetMeshInfo(", fn["signature"])
        self.assertIn("/src/moab/iMOAB.h#lines-", fn["url"])
        self.assertNotIn("doc_url_reason", fn)

    def test_unknown_function_suggests(self):
        res = self.tools["lookup_imoab_function"]("iMOAB_GetMeshInf")
        self.assertEqual(res["error"], "unknown iMOAB function")
        self.assertEqual(res["suggestions"][0], "iMOAB_GetMeshInfo")
        self.assertLessEqual(len(res["suggestions"]), 5)

    def test_missing_doc_reason_surfaces(self):
        fn = self.tools["lookup_imoab_function"]("iMOAB_ResolveSharedEntities")
        self.assertIsNone(fn["doc_url"])
        self.assertEqual(fn["doc_url_reason"], "not in published docs 5.6.0")

    def test_find_calls_source_filter(self):
        res = self.tools["find_imoab_calls"]("iMOAB_GetMeshInfo", source="e3sm")
        self.assertEqual(res["total"], 1)
        self.assertEqual(res["function"], "iMOAB_GetMeshInfo")
        call = res["calls"][0]
        self.assertEqual(set(call), {"source", "path", "line", "routine", "language", "text", "url"})
        self.assertEqual((call["source"], call["path"], call["line"], call["routine"], call["language"]),
                         ("e3sm", "driver-moab/main/cplcomp_exchange_mod.F90", 6, "cplcomp_moab_Init", "fortran"))

    def test_find_calls_total_exceeds_limit(self):
        res = self.tools["find_imoab_calls"]("imoab_getmeshinfo", limit=1)
        self.assertEqual((res["total"], len(res["calls"])), (2, 1))
        self.assertEqual(len(self.tools["find_imoab_calls"]("iMOAB_GetMeshInfo", limit=-5)["calls"]), 1)

    def test_find_calls_known_function_without_calls(self):
        res = self.tools["find_imoab_calls"]("iMOAB_ResolveSharedEntities")
        self.assertEqual(res, {"function": "iMOAB_ResolveSharedEntities", "total": 0, "calls": []})

    def test_find_calls_unknown_function(self):
        res = self.tools["find_imoab_calls"]("iMOAB_Nope")
        self.assertEqual(res["error"], "unknown iMOAB function")

    def test_lookup_tool(self):
        t = self.tools["lookup_tool"]("mbtempest")
        self.assertEqual((t["name"], t["suite"], t["source"]), ("mbtempest", "moab", "moab"))
        self.assertEqual(t["options"][0]["flag"], "--type")
        self.assertIsNone(t["doc_url"])
        alias = self.tools["lookup_tool"]("compareFiles")
        self.assertEqual(alias["name"], "mbcmpfiles")
        self.assertEqual(alias["doc_url"], BASE + "tools_compareFiles.html")
        res = self.tools["lookup_tool"]("mbsiz")
        self.assertEqual((res["error"], res["suggestions"]), ("unknown tool", ["mbsize"]))

    def test_list_tools_suites(self):
        rows = self.tools["list_tools"]()
        self.assertEqual({r["suite"] for r in rows}, {"moab", "tempestremap"})
        self.assertEqual(set(rows[0]), {"name", "suite", "description", "options_parsed", "url", "doc_url"})
        self.assertEqual({r["name"]: r["url"] for r in rows},
                         {r["name"]: self.tools["lookup_tool"](r["name"])["url"] for r in rows})
        self.assertEqual([r["name"] for r in self.tools["list_tools"](source="tempestremap")],
                         ["GenerateOfflineMap"])
        mbsize = next(r for r in rows if r["name"] == "mbsize")
        self.assertFalse(mbsize["options_parsed"])

    def test_compare_drivers(self):
        pair = self.tools["compare_drivers"]("cplcomp_exchange_mod")
        self.assertEqual(pair["status"], "both")
        self.assertEqual(pair["name"], "cplcomp_exchange_mod")
        by_path = self.tools["compare_drivers"]("driver-mct/main/cplcomp_exchange_mod.F90")
        self.assertEqual(by_path["name"], "cplcomp_exchange_mod")
        self.assertEqual(self.tools["compare_drivers"]("nope_mod")["error"], "unknown driver file")

    def test_lookup_api_doc(self):
        res = self.tools["lookup_api_doc"]("load_file")
        self.assertEqual(res["docs_version"], "5.6.0")
        self.assertEqual(sorted(m["url"] for m in res["matches"]),
                         [BASE + "classmoab_1_1Core.html#a11", BASE + "classmoab_1_1Interface.html#a22"])
        self.assertEqual(set(res["matches"][0]), {"symbol", "section", "scope", "url"})
        none = self.tools["lookup_api_doc"]("NoSuchSymbol")
        self.assertEqual((none["matches"], none["reason"]), ([], "not in published docs 5.6.0"))

    def test_read_file_guards(self):
        read = self.tools["read_file"]
        self.assertEqual(read("src/iMOAB.cpp", source="nope")["error"], "unknown source")
        self.assertEqual(read("../e3sm/driver-moab/main/cplcomp_exchange_mod.F90")["error"],
                         "path escapes source root")
        self.assertEqual(read(str(self.dirs["e3sm"] / "driver-moab/main/cplcomp_exchange_mod.F90"))["error"],
                         "path escapes source root")
        self.assertEqual(read("src/absent.cpp")["error"], "not a file")
        self.assertEqual(read("src")["error"], "not a file")
        ok = read("src/iMOAB.cpp")
        self.assertIn("iMOAB_GetMeshInfo", ok["text"])
        self.assertEqual((ok["source"], ok["path"], ok["start_line"]), ("moab", "src/iMOAB.cpp", 1))
        self.assertIn("/src/iMOAB.cpp#lines-1:", ok["url"])

    def test_read_file_refuses_git_metadata(self):
        git_dir = self.dirs["moab"] / ".git"
        git_dir.mkdir(exist_ok=True)
        (git_dir / "config").write_text("[remote]\n\turl = https://user:token@example.org/moab\n")
        (self.dirs["moab"] / "src/.git").mkdir()
        (self.dirs["moab"] / "src/.git/HEAD").write_text("ref: refs/heads/master\n")
        read = self.tools["read_file"]
        self.assertEqual(read(".git/config"), {"error": "not an indexed file"})
        self.assertEqual(read("src/.git/HEAD"), {"error": "not an indexed file"})
        self.assertEqual(read("src/../.git/config"), {"error": "not an indexed file"})

    def test_read_file_symlink_out_of_root(self):
        link = self.dirs["moab"] / "src/link.F90"
        link.symlink_to(self.dirs["e3sm"] / "driver-moab/main/cplcomp_exchange_mod.F90")
        self.assertEqual(self.tools["read_file"]("src/link.F90")["error"], "path escapes source root")

    def test_read_file_line_window(self):
        big = self.dirs["moab"] / "src/big.txt"
        big.write_text("".join(f"line {i}\n" for i in range(1, 1001)))
        read = self.tools["read_file"]
        res = read("src/big.txt", start_line=10, end_line=5000)
        self.assertEqual((res["start_line"], res["end_line"], res["total_lines"]), (10, 10 + MAX_READ_LINES - 1, 1000))
        self.assertEqual(res["text"].splitlines()[0], "line 10")
        self.assertEqual(len(read("src/big.txt")["text"].splitlines()), 200)
        res = read("src/big.txt", start_line=-3, end_line=2)
        self.assertEqual(res["text"], "line 1\nline 2")
        res = read("src/big.txt", start_line=2000)
        self.assertEqual((res["text"], res["total_lines"]), ("", 1000))

    def test_list_sources(self):
        rows = {r["name"]: r for r in self.tools["list_sources"]()}
        self.assertEqual(sorted(rows), ["apidocs", "e3sm", "mct", "moab", "tempestremap"])
        self.assertEqual(set(rows["moab"]), {"name", "domain", "revision", "url", "chunks"})
        self.assertGreater(rows["moab"]["chunks"], 0)
        self.assertEqual(rows["moab"]["url"], "https://bitbucket.org/fathomteam/moab")
        self.assertEqual((rows["apidocs"]["revision"], rows["apidocs"]["url"]), ("5.6.0", BASE))

    def test_acl_hides_sources(self):
        tools = build_tools(self.store, self.cfg, acl=["internal"])
        self.assertEqual(tools["search"]("iMOAB_GetMeshInfo"), [])
        self.assertEqual(tools["read_file"]("src/iMOAB.cpp")["error"], "unknown source")

    def test_two_domains_offer_both_tool_sets(self):
        from kb_assistant.config import DomainConfig, SourceConfig

        e3sm = DomainConfig("e3sm", "", [SourceConfig("E3SM", "git_repo", self.dirs["e3sm"])], {"repo": "E3SM"})
        tools = build_tools(self.store, [self.cfg, e3sm])
        self.assertLessEqual({"lookup_compset", "lookup_grid", "lookup_machine", "lookup_namelist_variable",
                              "lookup_imoab_function", "compare_drivers"}, set(tools))
        self.assertEqual(tools["lookup_imoab_function"]("iMOAB_GetMeshInfo")["name"], "iMOAB_GetMeshInfo")
        self.assertIn(("E3SM", "e3sm"), {(r["name"], r["domain"]) for r in tools["list_sources"]()})
        self.assertEqual(tools["read_file"]("src/iMOAB.cpp")["source"], "moab")

    def test_server_builds(self):
        server = build_server(self.db, [self.cfg])
        self.assertEqual(server.name, "e3sm-moab-kb")


class NoApidocsTest(_Base):
    apidocs = False

    def test_reasons_without_docs_cache(self):
        fn = self.tools["lookup_imoab_function"]("iMOAB_GetMeshInfo")
        self.assertIsNone(fn["doc_url"])
        self.assertEqual(fn["doc_url_reason"], "api docs cache missing")
        res = self.tools["lookup_api_doc"]("Core")
        self.assertEqual((res["matches"], res["docs_version"], res["reason"]), ([], None, "api docs cache missing"))


class MissingCheckoutTest(_Base):
    def test_read_file_after_checkout_removed(self):
        shutil.rmtree(self.dirs["moab"])
        self.assertEqual(self.tools["read_file"]("src/iMOAB.cpp")["error"], "not a file")
        # the index still answers
        self.assertEqual(self.tools["lookup_imoab_function"]("iMOAB_GetMeshInfo")["name"], "iMOAB_GetMeshInfo")


if __name__ == "__main__":
    unittest.main()


class DuplicateDriverStemTest(_Base):
    """A stem present twice: a real pair in shr/ and an unrelated driver-mct stub."""

    module = "module seq_timemgr_mod\ncontains\n  subroutine clock_init()\n  end subroutine clock_init\nend module\n"
    extra_files = {
        "e3sm/driver-moab/shr/seq_timemgr_mod.F90": module,
        "e3sm/driver-mct/shr/seq_timemgr_mod.F90": module,
        "e3sm/driver-mct/unit_test/stubs/seq_timemgr_mod.F90": "module seq_timemgr_mod\nend module seq_timemgr_mod\n",
    }

    def test_stem_prefers_the_file_present_in_both_drivers(self):
        pair = self.tools["compare_drivers"]("seq_timemgr_mod")
        self.assertEqual(pair["status"], "both")
        self.assertEqual(pair["moab_path"], "driver-moab/shr/seq_timemgr_mod.F90")
        self.assertEqual(pair["other_matches"],
                         [{"path": "driver-mct/unit_test/stubs/seq_timemgr_mod.F90", "status": "mct_only"}])

    def test_path_reaches_the_other_file(self):
        for name in ("unit_test/stubs/seq_timemgr_mod.F90", "driver-mct/unit_test/stubs/seq_timemgr_mod.F90"):
            stub = self.tools["compare_drivers"](name)
            self.assertEqual((stub["status"], stub["mct_path"]),
                             ("mct_only", "driver-mct/unit_test/stubs/seq_timemgr_mod.F90"), name)
            self.assertNotIn("other_matches", stub)

    def test_unique_stem_has_no_other_matches(self):
        self.assertNotIn("other_matches", self.tools["compare_drivers"]("cplcomp_exchange_mod"))
