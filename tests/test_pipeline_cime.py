"""End-to-end test of the CIME XML facts on a tiny fake E3SM tree."""

import tempfile
import textwrap
import unittest
from pathlib import Path

from kb_assistant.config import load_domain
from kb_assistant.pipeline import ingest_domain
from kb_assistant.server import build_tools
from kb_assistant.store import Store, fts_query, identifiers

FILES = {
    "docs/user-guide/index.md": """\
        # User Guide
        Intro text.
        ## Running a case
        Use create_newcase then case.submit.
        """,
    "cime_config/allactive/config_compsets.xml": """\
        <compsets>
          <compset>
            <alias>WCYCL1850</alias>
            <lname>1850SOI_EAM%CMIP6_ELM_MPASSI_MPASO_MOSART_SGLC_SWAV</lname>
          </compset>
        </compsets>
        """,
    "cime_config/config_grids.xml": """\
        <grid_data>
          <model_grids>
            <model_grid alias="ne30pg2_r05_IcoswISC30E3r5">
              <grid name="atm">ne30np4.pg2</grid>
              <grid name="ocnice">IcoswISC30E3r5</grid>
              <mask>IcoswISC30E3r5</mask>
            </model_grid>
          </model_grids>
        </grid_data>
        """,
    "cime_config/machines/config_machines.xml": """\
        <config_machines>
          <machine MACH="pm-cpu">
            <DESC>Perlmutter CPU nodes</DESC>
            <MAX_MPITASKS_PER_NODE>128</MAX_MPITASKS_PER_NODE>
          </machine>
        </config_machines>
        """,
    "components/eam/bld/namelist_files/namelist_definition.xml": """\
        <namelist_definition>
        <entry id="se_nsplit" type="integer"
               group="ctl_nl">
        Number of dynamics steps per physics timestep.
        </entry>
        </namelist_definition>
        """,
    "components/eam/src/dyn.F90": """\
        module dyn_mod
        contains
          subroutine dyn_init(x)
            integer :: x
          end subroutine dyn_init
        end module dyn_mod
        """,
}

DOMAIN = """\
name: e3sm
description: test
sources:
  - name: E3SM
    type: git_repo
    url: https://github.com/E3SM-Project/E3SM
    local_path: repo
    include: ["docs/**/*.md", "cime_config/**/*.xml", "components/**/*.F90", "components/*/bld/**/*.xml"]
structured:
  repo: E3SM
  compsets: ["cime_config/allactive/config_compsets.xml"]
  grids: "cime_config/config_grids.xml"
  machines: "cime_config/machines/config_machines.xml"
  namelists: ["components/*/bld/namelist_files/namelist_definition*.xml"]
"""


class QueryHelpers(unittest.TestCase):
    def test_query_helpers(self):
        q = fts_query("ocean grid in ne30pg2_r05_IcoswISC30E3r5?")
        self.assertIn('"ne30pg2 r05 icoswisc30e3r5"', q)
        self.assertIn("ne30pg2_r05_IcoswISC30E3r5", identifiers("ocean grid in ne30pg2_r05_IcoswISC30E3r5?"))



class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        for rel, body in FILES.items():
            p = base / "repo" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(textwrap.dedent(body))
        (base / "e3sm.yaml").write_text(DOMAIN)
        self.cfg = load_domain(base / "e3sm.yaml", base_dir=base)
        self.store = Store(base / "kb.sqlite")
        self.report = ingest_domain(self.cfg, self.store)

    def tearDown(self):
        self.store.db.close()
        self.tmp.cleanup()

    def test_facts(self):
        self.assertEqual(self.report["facts"], 4)
        c = self.store.lookup("compset", "wcycl1850")[0]
        self.assertTrue(c["data"]["lname"].startswith("1850SOI_EAM"))
        self.assertEqual(c["line"], 2)
        g = self.store.lookup("grid", "ne30pg2_r05_IcoswISC30E3r5")[0]
        self.assertEqual(g["data"]["grids"]["ocnice"], "IcoswISC30E3r5")
        m = self.store.lookup("machine", "pm-cpu")[0]
        self.assertEqual(m["data"]["MAX_MPITASKS_PER_NODE"], "128")
        n = self.store.lookup("namelist", "se_nsplit")[0]
        self.assertEqual((n["data"]["component"], n["line"]), ("eam", 2))

    def test_search_ranks_exact_identifier_first(self):
        hits = self.store.search("Which ocean mesh does ne30pg2_r05_IcoswISC30E3r5 use?", k=3)
        self.assertEqual(hits[0].chunk.title, "grid ne30pg2_r05_IcoswISC30E3r5")

    def test_search_docs(self):
        hits = self.store.search("how do I submit a case", k=3)
        self.assertIn("Running a case", [h.chunk.title.split(" > ")[-1] for h in hits])

    def test_acl_filter(self):
        self.assertEqual(self.store.search("submit case", k=3, acl_groups=["internal"]), [])

    def test_reingest_is_idempotent(self):
        before = self.store.stats()["chunks"]
        ingest_domain(self.cfg, self.store)
        self.assertEqual(self.store.stats()["chunks"], before)

    def test_reingest_keeps_one_fts_row_per_chunk(self):
        ingest_domain(self.cfg, self.store)
        fts = self.store.db.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
        self.assertEqual(fts, self.store.stats()["chunks"])

    def test_full_ingest_removes_sources_no_longer_configured(self):
        from kb_assistant.chunking import Chunk

        self.store.add_chunks([Chunk(domain="e3sm", source="MOAB", kind="code", path="src/x.cpp", title="x",
                                     text="old MOAB chunk", url="https://x")])
        self.store.record_source("e3sm", "MOAB", "v", 1)
        self.store.add_chunks([Chunk(domain="moab", source="MOAB", kind="code", path="src/x.cpp", title="x",
                                     text="other domain", url="https://y")])
        partial = ingest_domain(self.cfg, self.store, only=["E3SM"])
        self.assertNotIn("pruned", partial)
        self.assertEqual(partial["unconfigured"], ["MOAB"])
        report = ingest_domain(self.cfg, self.store)
        self.assertEqual(report["pruned"], ["MOAB"])
        self.assertEqual(self.store.indexed_sources("e3sm"), {"E3SM", "E3SM:facts"})
        self.assertIn("MOAB", self.store.indexed_sources("moab"))

    def test_prune_removes_unconfigured_sources_only(self):
        from kb_assistant.chunking import Chunk
        from kb_assistant.pipeline import prune_unconfigured, unconfigured_sources

        before = self.store.stats()["chunks"]
        self.store.add_chunks([Chunk(domain="e3sm", source="OLD", kind="code", path=f"src/{i}.cpp",
                                     title=str(i), text=f"stale chunk {i}", url="https://x") for i in range(3)])
        self.store.record_source("e3sm", "OLD", "v", 3)
        self.assertEqual(unconfigured_sources(self.cfg, self.store), ["OLD"])
        self.assertEqual(prune_unconfigured(self.cfg, self.store), ["OLD"])
        self.assertEqual(self.store.stats()["chunks"], before)
        fts = self.store.db.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
        self.assertEqual(fts, before)
        self.assertEqual(prune_unconfigured(self.cfg, self.store), [])

    def test_cime_facts_carry_their_source(self):
        self.assertEqual(self.store.lookup("machine", "pm-cpu")[0]["source"], "E3SM")

    def test_server_tools_follow_the_domains(self):
        tools = build_tools(self.store, self.cfg)
        self.assertIn("lookup_compset", tools)
        self.assertNotIn("lookup_imoab_function", tools)
        self.assertEqual(tools["lookup_machine"]("pm-cpu")[0]["key"], "pm-cpu")
        self.assertEqual(tools["lookup_compset"]("wcycl")[0]["key"], "WCYCL1850")  # substring fallback
        hits = tools["search"]("Which ocean mesh does ne30pg2_r05_IcoswISC30E3r5 use?", k=3)
        self.assertEqual((hits[0]["title"], hits[0]["domain"]), ("grid ne30pg2_r05_IcoswISC30E3r5", "e3sm"))
        self.assertEqual(tools["search"]("x", domain="nope")["error"], "unknown domain")


if __name__ == "__main__":
    unittest.main()
