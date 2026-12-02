import tempfile
import unittest
from pathlib import Path

from fixtures import build_fixture, fixture_context
from kb_assistant.extract.imoab import imoab_api, imoab_calls, parse_header
from kb_assistant.facts import run_extractors


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dirs = build_fixture(Path(self._tmp.name))
        self.ctx = fixture_context(self.dirs)


class ImoabApiTest(_Base):
    def setUp(self):
        super().setUp()
        self.facts = imoab_api(self.ctx, {"source": "moab"})
        self.by_key = {f.key: f for f in self.facts}

    def test_api_four_functions(self):
        self.assertEqual(len(self.facts), 4)
        self.assertEqual({f.kind for f in self.facts}, {"imoab_function"})
        self.assertEqual({f.source for f in self.facts}, {"moab"})

    def test_api_multiline_ifdef_signature(self):
        f = self.by_key["iMOAB_RegisterApplication"]
        self.assertEqual(
            f.data["signature"],
            "ErrCode iMOAB_RegisterApplication( const iMOAB_String app_name, MPI_Comm* comm, "
            "int* compid, iMOAB_AppID pid );",
        )
        self.assertEqual(f.data["conditional_params"], ["MPI_Comm* comm"])
        self.assertEqual(f.data["operations"], "Collective")
        p = f.data["params"][0]
        self.assertEqual((p["name"], p["direction"], p["type"]), ("app_name", "in", "const iMOAB_String"))
        self.assertEqual(p["text"], "Application name (PROTEUS, NEK5000, etc)")
        self.assertEqual([q["name"] for q in f.data["params"]], ["app_name", "comm", "compid", "pid"])
        self.assertEqual(f.data["params"][3]["direction"], "out")
        self.assertEqual((f.path, f.line), ("src/moab/iMOAB.h", 28))
        self.assertEqual(f.extra_keys, ["imoab_registerapplication"])

    def test_api_unconditional_function_has_no_conditional_params(self):
        f = self.by_key["iMOAB_GetMeshInfo"]
        self.assertNotIn("conditional_params", f.data)
        self.assertEqual(f.data["operations"], "Not Collective")
        self.assertEqual(
            f.data["brief"], "Retrieve all the important mesh information related to vertices and elements."
        )
        self.assertIn("\\param[out] num_visible_vertices", f.data["doc"])

    def test_api_doc_url_and_reason(self):
        self.assertTrue(self.by_key["iMOAB_GetMeshInfo"].doc_url.endswith("group__iMOABQuery.html#ga696c0"))
        self.assertTrue(
            self.by_key["iMOAB_GetMeshInfo"].data["fortran_doc_url"].endswith(
                "interfaceimoab_1_1iMOAB__GetMeshInfo.html#a041f9"))
        self.assertEqual(self.by_key["iMOAB_ResolveSharedEntities"].doc_url, "")
        self.assertEqual(
            self.by_key["iMOAB_ResolveSharedEntities"].data["doc_url_reason"], "not in published docs 5.6.0"
        )

    def test_api_doc_found_across_ifdef_and_plain_comment(self):
        h = self.dirs["moab"] / "src/moab/iMOAB.h"
        h.write_text(h.read_text().replace(
            "ErrCode iMOAB_GetMeshInfo(", "#ifdef MOAB_HAVE_MPI\n/* needs MPI. */\nErrCode iMOAB_GetMeshInfo("))
        f = {x.key: x for x in imoab_api(fixture_context(self.dirs), {"source": "moab"})}["iMOAB_GetMeshInfo"]
        self.assertTrue(f.data["brief"].startswith("Retrieve all the important mesh information"))
        self.assertEqual(f.data["operations"], "Not Collective")

    def test_api_without_docs_cache(self):
        facts = imoab_api(fixture_context(self.dirs, apidocs=False), {"source": "moab"})
        self.assertEqual({f.doc_url for f in facts}, {""})
        self.assertEqual({f.data["doc_url_reason"] for f in facts}, {"api docs cache missing"})

    def test_api_source_url(self):
        # the fixture trees are not git checkouts, so the permalink falls back to HEAD
        self.assertEqual(
            self.by_key["iMOAB_Initialize"].url,
            "https://bitbucket.org/fathomteam/moab/src/HEAD/src/moab/iMOAB.h#lines-15:15",
        )


class ParseHeaderTest(unittest.TestCase):
    def test_comments_inside_declaration_dropped(self):
        header = """\
/**
 * \\brief Write a map.
 * \\param[in] pid (iMOAB_AppID) The application.
 * \\param[in] ident (iMOAB_String) The identifier.
 * \\param[in] fname (iMOAB_String) The file.
 */
ErrCode iMOAB_WriteMapFile(
    iMOAB_AppID pid, // application; id
    const iMOAB_String ident, /* "scalar", "flux",
                                 "custom" */
    const iMOAB_String fname );
"""
        (fn,) = parse_header(header.splitlines())
        self.assertEqual(
            fn["signature"],
            "ErrCode iMOAB_WriteMapFile( iMOAB_AppID pid, const iMOAB_String ident, const iMOAB_String fname );",
        )
        self.assertEqual(
            [(p["name"], p["type"]) for p in fn["params"]],
            [("pid", "iMOAB_AppID"), ("ident", "const iMOAB_String"), ("fname", "const iMOAB_String")],
        )


class ImoabCallsTest(_Base):
    def setUp(self):
        super().setUp()
        self.facts = imoab_calls(self.ctx, {"sources": ["moab", "e3sm"]})

    def at(self, suffix):
        return [f for f in self.facts if f.path.endswith(suffix)]

    def test_calls_fortran(self):
        calls = [(f.key, f.line, f.data["routine"]) for f in self.at("driver-moab/main/cplcomp_exchange_mod.F90")]
        # exactly two: GetMeshInfo and the lower-case continued RegisterApplication, canonical case restored
        self.assertEqual(
            sorted(calls),
            [("iMOAB_GetMeshInfo", 6, "cplcomp_moab_Init"), ("iMOAB_RegisterApplication", 7, "cplcomp_moab_Init")],
        )
        f = self.at("driver-moab/main/cplcomp_exchange_mod.F90")[0]
        self.assertEqual((f.kind, f.source, f.data["language"]), ("imoab_call", "e3sm", "fortran"))
        self.assertEqual(f.data["text"], "ierr  = iMOAB_GetMeshInfo ( mbappid, nvert )")

    def test_calls_skip_use_comment_string(self):
        e3sm = [f for f in self.facts if f.source == "e3sm"]
        self.assertNotIn("iMOAB_Initialize", {f.key for f in e3sm})
        self.assertNotIn(4, {f.line for f in self.at("driver-moab/main/cplcomp_exchange_mod.F90")})

    def test_calls_string_literal_not_a_call(self):
        p = self.dirs["e3sm"] / "driver-moab/main/strings.F90"
        p.write_text("subroutine s()\n  write(*,*) 'iMOAB_GetMeshInfo( failed' ! iMOAB_Initialize( x )\n"
                     "  call shr_sys_abort(\"iMOAB_Initialize(\")\nend subroutine s\n")
        facts = imoab_calls(fixture_context(self.dirs), {"sources": ["e3sm"]})
        self.assertEqual([f for f in facts if f.path.endswith("strings.F90")], [])

    def test_calls_c_test_file(self):
        calls = [(f.key, f.line, f.data["language"], f.data["routine"])
                 for f in self.at("test/parallel/imoab_coupler.cpp")]
        self.assertEqual(calls, [("iMOAB_Initialize", 8, "c", "main"), ("iMOAB_GetMeshInfo", 9, "c", "main")])

    def test_calls_c_macros_and_stale_routine(self):
        p = self.dirs["moab"] / "test/parallel/macro.cpp"
        p.write_text("static int helper( int* pid )\n{\n    IMOAB_ASSERT( pid, \"null\" );\n    return 0;\n}\n"
                     "class Session\n{\n    void start()\n    {\n        iMOAB_Finalize();\n    }\n};\n")
        facts = [f for f in imoab_calls(fixture_context(self.dirs), {"sources": ["moab"]})
                 if f.path.endswith("macro.cpp")]
        self.assertEqual([(f.key, f.line, f.data["routine"]) for f in facts], [("iMOAB_Finalize", 10, "")])

    def test_calls_skip_definitions(self):
        self.assertEqual(self.at("src/iMOAB.cpp"), [])
        self.assertEqual(self.at("src/moab/iMOAB.h"), [])

    def test_calls_inside_definition_body_attributed_to_definition(self):
        p = self.dirs["moab"] / "src/iMOAB.cpp"
        p.write_text(p.read_text().replace(
            "    // iMOAB_Initialize( argc, argv ) must", "    iMOAB_GetMeshInfo( pid, compid ); /* iMOAB_Initialize( a,\n b ) */ //"))
        facts = [f for f in imoab_calls(fixture_context(self.dirs), {"sources": ["moab"]})
                 if f.path == "src/iMOAB.cpp"]
        self.assertEqual([(f.key, f.data["routine"]) for f in facts],
                         [("iMOAB_GetMeshInfo", "iMOAB_RegisterApplication")])

    def test_calls_component_file(self):
        calls = self.at("components/eam/src/cpl/atm_comp_mct.F90")
        self.assertEqual([(f.key, f.data["routine"]) for f in calls],
                         [("iMOAB_RegisterApplication", "atm_init_mct")])
        self.assertEqual(self.at("zm_conv.F90"), [])

    def test_calls_fortran_interface_block_skipped(self):
        p = self.dirs["moab"] / "src/other_iface.F90"
        p.write_text("module iMOAB\ninterface\n  integer(c_int) function iMOAB_GetMeshInfo(pid, n) bind(C)\n"
                     "  end function iMOAB_GetMeshInfo\nend interface\nend module iMOAB\n")
        facts = imoab_calls(fixture_context(self.dirs), {"sources": ["moab"]})
        self.assertEqual([f for f in facts if f.path.endswith("other_iface.F90")], [])

    def test_calls_fixed_form_comment(self):
        p = self.dirs["e3sm"] / "driver-moab/main/old.F"
        p.write_text("      subroutine old()\nc     ierr = iMOAB_GetMeshInfo(a, b)\n"
                     "call iMOAB_Initialize(a, b)\n      end\n")
        facts = imoab_calls(fixture_context(self.dirs), {"sources": ["e3sm"]})
        self.assertEqual([(f.key, f.line, f.data["routine"]) for f in facts if f.path.endswith("old.F")],
                         [("iMOAB_Initialize", 3, "old")])

    def test_calls_keep_written_name_without_header(self):
        (self.dirs["moab"] / "src/moab/iMOAB.h").unlink()
        facts = imoab_calls(fixture_context(self.dirs), {"sources": ["e3sm"]})
        self.assertIn("imoab_registerapplication", {f.key for f in facts})

    def test_calls_carry_doc_url(self):
        f = self.at("test/parallel/imoab_coupler.cpp")[1]
        self.assertTrue(f.doc_url.endswith("group__iMOABQuery.html#ga696c0"))


class RunExtractorsTest(_Base):
    def test_run_extractors_isolates_failure(self):
        facts, report = run_extractors(
            self.ctx, [{"extractor": "nope"}, {"extractor": "imoab_api", "source": "moab"}]
        )
        self.assertTrue(report["nope"]["failures"])
        self.assertEqual(report["imoab_api"], {"facts": 4, "failures": []})
        self.assertEqual(len(facts), 4)

    def test_run_extractors_catches_exception(self):
        facts, report = run_extractors(
            self.ctx, [{"extractor": "imoab_api", "source": "absent"},
                       {"extractor": "imoab_calls", "sources": ["e3sm"]}]
        )
        self.assertEqual(report["imoab_api"]["facts"], 0)
        self.assertEqual(len(report["imoab_api"]["failures"]), 1)
        self.assertEqual(report["imoab_calls"]["facts"], 3)


if __name__ == "__main__":
    unittest.main()
