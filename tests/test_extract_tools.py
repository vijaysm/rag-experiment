import tempfile
import textwrap
import unittest
from pathlib import Path

from fixtures import build_fixture, fixture_context
from kb_assistant.extract.tools import moab_tools, tempest_cli
from kb_assistant.facts import run_extractors


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dirs = build_fixture(Path(self._tmp.name))

    def write(self, root: str, rel: str, text: str) -> None:
        path = self.dirs[root] / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))

    def moab(self, **spec) -> dict:
        return {f.key: f for f in moab_tools(fixture_context(self.dirs), {"source": "moab", **spec})}

    def tempest(self) -> dict:
        return {f.key: f for f in tempest_cli(fixture_context(self.dirs), {"source": "tempestremap"})}


class MoabToolsTest(_Base):
    def test_three_moab_tools(self):
        tool = self.moab()
        self.assertEqual(sorted(tool), ["mbcmpfiles", "mbsize", "mbtempest"])
        self.assertEqual({f.kind for f in tool.values()}, {"tool"})
        self.assertEqual({f.source for f in tool.values()}, {"moab"})
        self.assertEqual({f.data["suite"] for f in tool.values()}, {"moab"})

    def test_progoptions_parsed(self):
        t = self.moab()["mbtempest"]
        self.assertTrue(t.data["options_parsed"])
        self.assertEqual(
            t.data["options"][0],
            {
                "flag": "--type",
                "short": "-t",
                "type": "int",
                "help": "Type of mesh (default=CS; Choose from [CS=0, RLL=1])",
                "required": False,
                "positional": False,
            },
        )
        self.assertEqual(t.data["options"][1]["type"], "flag")
        self.assertTrue(t.data["options"][2]["positional"])
        self.assertTrue(t.data["options"][2]["required"])
        self.assertEqual(t.data["options"][2]["flag"], "input")
        self.assertEqual(t.data["description"], "mbtempest - A mesh generation and remapping tool")
        self.assertEqual(t.data["doc_title"], "mbtempest")
        # the fixture's published page index does not list an mbtempest page
        self.assertEqual(t.doc_url, "")

    def test_description_falls_back_to_the_first_paragraph_of_the_doc_page(self):
        (self.dirs["moab"] / "tools/docs/mbsize.md").write_text(
            "# mbsize {#tools_mbsize}\n\nList the entity types in a mesh file,\nplus counts.  Useful for\n"
            "quick inspection.\n\n## Synopsis\n\nmbsize [options] input_file\n")
        tools = self.moab()
        self.assertEqual(tools["mbsize"].data["description"],
                         "List the entity types in a mesh file, plus counts. Useful for quick inspection.")

    def test_doc_page_without_a_paragraph_gives_no_description(self):
        for text in ("# mbsize {#tools_mbsize}\n\n## Synopsis\n\nmbsize [options] input_file\n",
                     "# mbsize {#tools_mbsize}\n\n```\nmbsize file\n```\n", "# mbsize {#tools_mbsize}\n", ""):
            (self.dirs["moab"] / "tools/docs/mbsize.md").write_text(text)
            self.assertEqual(self.moab()["mbsize"].data["description"], "", text)

    def test_unparsed_tool_still_recorded(self):
        t = self.moab()["mbsize"]
        self.assertFalse(t.data["options_parsed"])
        self.assertEqual(t.data["options"], [])
        self.assertEqual(t.data["sources"], ["tools/measure.cpp", "tools/measure.hpp", "tools/size.cpp"])
        self.assertTrue(t.path.endswith("tools/size.cpp"))
        self.assertEqual(t.line, 8)
        self.assertTrue(t.doc_url.endswith("tools_mbsize.html"))
        self.assertIn("/src/", t.url)
        self.assertEqual(t.data["condition"], "")

    def test_condition_and_doc_by_source_stem(self):
        t = self.moab()["mbcmpfiles"]
        self.assertEqual(t.data["condition"], "HAVE_HDF5")
        self.assertEqual(t.data["doc_path"], "tools/docs/compareFiles.md")
        self.assertTrue(t.doc_url.endswith("tools_compareFiles.html"))
        self.assertIn("comparefiles", t.extra_keys)
        self.assertIn("mbcmpfiles", t.extra_keys)

    def test_nested_else_continuation_and_variables(self):
        self.write(
            "moab",
            "tools/Makefile.am",
            """\
            bin_PROGRAMS =
            noinst_PROGRAMS = $(parread)
            if HAVE_HDF5
            if HAVE_NETCDF
              bin_PROGRAMS += mbtempest \\
                              mbcmpfiles
            else
              bin_PROGRAMS += mbsize
            endif
            endif
            if ENABLE_metis
              bin_PROGRAMS += mbpart $(extra)
            else
            if ENABLE_zoltan
              bin_PROGRAMS += mbpart
            endif
            endif
            mbsize_SOURCES = measure.cpp \\
                             measure.hpp \\
                             size.cpp
            mbtempest_SOURCES = mbtempest.cpp
            mbcmpfiles_SOURCES = compareFiles.cpp
            """,
        )
        tool = self.moab()
        self.assertEqual(sorted(tool), ["mbcmpfiles", "mbpart", "mbsize", "mbtempest"])
        self.assertEqual(tool["mbtempest"].data["condition"], "HAVE_HDF5 && HAVE_NETCDF")
        self.assertEqual(tool["mbcmpfiles"].data["condition"], "HAVE_HDF5 && HAVE_NETCDF")
        self.assertEqual(tool["mbsize"].data["condition"], "HAVE_HDF5 && !HAVE_NETCDF")
        self.assertEqual(tool["mbsize"].data["sources"], ["tools/measure.cpp", "tools/measure.hpp", "tools/size.cpp"])
        # listed under two branches: one fact, both conditions
        self.assertEqual(tool["mbpart"].data["condition"], "ENABLE_metis || !ENABLE_metis && ENABLE_zoltan")
        # no _SOURCES: the fact points at the Makefile line
        self.assertEqual(tool["mbpart"].data["sources"], [])
        self.assertEqual(tool["mbpart"].path, "tools/Makefile.am")
        self.assertEqual(tool["mbpart"].line, 12)
        self.assertFalse(tool["mbpart"].data["options_parsed"])

    def test_several_makefiles(self):
        self.write("moab", "tools/geometry/Makefile.am", "bin_PROGRAMS = cgm2moab\ncgm2moab_SOURCES = cgm2moab.cpp\n")
        self.write("moab", "tools/geometry/cgm2moab.cpp", "int main( int argc, char* argv[] )\n{\n}\n")
        tool = self.moab(makefile=["tools/Makefile.am", "tools/geometry/Makefile.am", "tools/absent/Makefile.am"])
        self.assertEqual(tool["cgm2moab"].path, "tools/geometry/cgm2moab.cpp")
        self.assertIn("mbsize", tool)

    def test_missing_makefile_reported(self):
        ctx = fixture_context(self.dirs)
        _, report = run_extractors(ctx, [{"extractor": "moab_tools", "source": "moab", "makefile": "tools/nope.am"}])
        self.assertEqual(report["moab_tools"]["facts"], 0)
        self.assertEqual(report["moab_tools"]["failures"], [("tools/nope.am", "makefile not found")])

    def test_commented_and_nonliteral_options(self):
        self.write(
            "moab",
            "tools/compareFiles.cpp",
            """\
            #include "moab/ProgOptions.hpp"
            int main( int argc, char* argv[] )
            {
                ProgOptions opts( LONG_DESC.str(), BRIEF_DESC );
                // opts.addOpt< int >( "old,o", "removed option", &old );
                opts.addOpt< std::string >(
                    "source,s", "source \\"h5m\\" file, with (parens)", &sourceFile );
                opts.addOpt< double >( "tolerance", helpText, &tol );
                opts.addOpt< void >( ",q", "quiet", &quiet );
            }
            """,
        )
        t = self.moab()["mbcmpfiles"]
        # not a literal in the source, so the documentation page supplies it
        self.assertEqual(t.data["description"], "Compare the tag data of two h5m files (installed as mbcmpfiles).")
        self.assertEqual(
            [(o["flag"], o["short"], o["type"], o["help"]) for o in t.data["options"]],
            [
                ("--source", "-s", "std::string", 'source "h5m" file, with (parens)'),
                ("--tolerance", "", "double", ""),
                ("-q", "-q", "flag", "quiet"),
            ],
        )


    def test_nested_template_option_type(self):
        self.write(
            "moab",
            "tools/compareFiles.cpp",
            """\
            #include "moab/ProgOptions.hpp"
            int main( int argc, char* argv[] )
            {
                ProgOptions opts;
                opts.addOpt< std::vector< int > >( "set_l,l", "Load material sets", &set_l );
                opts.addOpt< std::map< int, std::vector<int> > >( "pairs", "nested twice", &pairs );
                opts.addOpt< int >( "dim,d", "dimension", &dim );
            }
            """,
        )
        t = self.moab()["mbcmpfiles"]
        self.assertEqual(
            [(o["flag"], o["short"], o["type"]) for o in t.data["options"]],
            [
                ("--set_l", "-l", "std::vector< int >"),
                ("--pairs", "", "std::map< int, std::vector<int> >"),
                ("--dim", "-d", "int"),
            ],
        )


class TempestCliTest(_Base):
    def test_tempest_cli(self):
        tfacts = self.tempest()
        t = tfacts["GenerateOfflineMap"]
        self.assertEqual([o["flag"] for o in t.data["options"]], ["--in_mesh", "--in_type", "--in_np", "--in_concave"])
        self.assertEqual(t.data["options"][0], {"flag": "--in_mesh", "type": "string", "default": "", "help": ""})
        self.assertEqual(
            t.data["options"][1], {"flag": "--in_type", "type": "string", "default": "fv", "help": "[fv|cgll|dgll]"}
        )
        self.assertEqual(t.data["options"][2]["default"], "4")
        self.assertEqual(t.data["options"][3], {"flag": "--in_concave", "type": "bool", "default": "false", "help": ""})
        self.assertEqual(len(tfacts), 1)
        self.assertEqual(t.data["suite"], "tempestremap")
        self.assertEqual(t.data["sources"], ["src/GenerateOfflineMapExe.cpp"])
        self.assertTrue(t.data["options_parsed"])
        self.assertEqual((t.path, t.line, t.source), ("src/GenerateOfflineMapExe.cpp", 7, "tempestremap"))
        self.assertIn("generateofflinemap", t.extra_keys)

    def test_unlisted_executable_and_commented_lines(self):
        self.write(
            "tempestremap",
            "src/Makefile.gmake",
            """\
            UTIL_FILES= Announce.cpp \\
                        OfflineMap.cpp
            GenerateOfflineMap_FILES= GenerateOfflineMapExe.cpp
            # Old_FILES= Old.cpp
            """,
        )
        self.write(
            "tempestremap",
            "src/ApplyOfflineMapExe.cpp",
            """\
            int main(int argc, char** argv) {
            	BeginCommandLine()
            		//CommandLineString(strOld, "old", "");
            		CommandLineDoubleD(dTol, "tol", 1.0e-12, "Tolerance, (absolute)");
            		CommandLineStringD(strFmt, "out_format","Netcdf4","[Classic|Netcdf4]");
            		ParseCommandLine(argc, argv);
            	EndCommandLine(argv)
            }
            """,
        )
        tfacts = self.tempest()
        self.assertEqual(sorted(tfacts), ["ApplyOfflineMap", "GenerateOfflineMap"])
        self.assertEqual(
            tfacts["ApplyOfflineMap"].data["options"],
            [
                {"flag": "--tol", "type": "double", "default": "1.0e-12", "help": "Tolerance, (absolute)"},
                {"flag": "--out_format", "type": "string", "default": "Netcdf4", "help": "[Classic|Netcdf4]"},
            ],
        )

    def test_library_file_list_is_not_an_executable(self):
        self.write(
            "tempestremap",
            "src/Makefile.gmake",
            """\
            UTIL_FILES= OfflineMap.cpp
            GenerateOfflineMap_FILES= GenerateOfflineMapExe.cpp
            EXEC_TARGETS= GenerateOfflineMap \\
                          Missing
            """,
        )
        self.write(
            "tempestremap",
            "src/OfflineMap.cpp",
            """\
            int GenerateOfflineMap(int argc, char** argv) {
                BeginCommandLine()
                    CommandLineString(strSourceMesh, "in_mesh", "");
                EndCommandLine(argv)
            }
            """,
        )
        self.assertEqual(sorted(self.tempest()), ["GenerateOfflineMap"])


if __name__ == "__main__":
    unittest.main()
