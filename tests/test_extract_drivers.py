import tempfile
import textwrap
import unittest
from pathlib import Path

from fixtures import build_fixture, fixture_context
from kb_assistant.extract.drivers import driver_pairs


class DriverPairsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dirs = build_fixture(Path(self._tmp.name))

    def pairs(self) -> dict:
        self.facts = driver_pairs(fixture_context(self.dirs), {"source": "e3sm"})
        return {f.key: f for f in self.facts}

    def write(self, rel: str, text: str) -> None:
        path = self.dirs["e3sm"] / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))

    def test_pair_both(self):
        f = self.pairs()["cplcomp_exchange_mod"]
        self.assertEqual((f.kind, f.source), ("driver_pair", "e3sm"))
        self.assertEqual(f.data["status"], "both")
        self.assertEqual(f.data["routines_common"], ["common_routine"])
        self.assertEqual(f.data["routines_only_moab"], ["cplcomp_moab_init"])
        self.assertEqual(f.data["routines_only_mct"], ["seq_mctext_gsmapinit"])
        self.assertEqual(f.data["imoab_calls"], 2)
        self.assertEqual(f.path, "driver-moab/main/cplcomp_exchange_mod.F90")
        self.assertEqual(f.data["mct_path"], "driver-mct/main/cplcomp_exchange_mod.F90")
        self.assertEqual((f.data["moab_lines"], f.data["mct_lines"]), (13, 8))
        self.assertIn("/blob/", f.data["moab_url"])
        self.assertIn("driver-mct/main/cplcomp_exchange_mod.F90", f.data["mct_url"])
        self.assertEqual(f.url, f.data["moab_url"])
        self.assertIn("main/cplcomp_exchange_mod.f90", f.extra_keys)

    def test_pair_one_sided(self):
        pair = self.pairs()
        self.assertEqual(len(self.facts), 3)
        moab = pair["cplcomp_moab_helpers_mod"]
        self.assertEqual(moab.data["status"], "moab_only")
        self.assertIsNone(moab.data["mct_path"])
        self.assertEqual(moab.data["mct_url"], "")
        self.assertEqual(moab.data["routines_only_moab"], ["moab_helper"])
        mct = pair["hdf5_init_workaround"]
        self.assertEqual(mct.data["status"], "mct_only")
        self.assertIsNone(mct.data["moab_path"])
        self.assertEqual(mct.path, "driver-mct/main/hdf5_init_workaround.c")
        self.assertEqual(mct.data["routines_only_mct"], [])

    def test_suffix_keys_meet(self):
        self.write("driver-moab/main/seq_diag_moab.F90", "subroutine seq_diag_zero_moab()\nend subroutine\n")
        self.write("driver-mct/main/seq_diag_mct.F90", "subroutine seq_diag_zero_mct()\nend subroutine\n")
        self.write("driver-mct/main/notes.txt", "not source\n")
        pair = self.pairs()
        self.assertNotIn("notes", pair)
        self.assertEqual(pair["seq_diag_moab"].data["status"], "moab_only")
        self.assertIn("seq_diag_mct", pair["seq_diag_moab"].extra_keys)
        self.assertIn("seq_diag", pair["seq_diag_moab"].extra_keys)
        self.assertIn("seq_diag_moab", pair["seq_diag_mct"].extra_keys)
        self.assertIn("seq_diag", pair["seq_diag_mct"].extra_keys)

    def test_routine_parsing(self):
        self.write(
            "driver-moab/shr/t_mod.F90",
            """\
            module t_mod
              interface
                subroutine hidden(x)
                end subroutine hidden
              end interface
            contains
              ! subroutine commented()
              pure integer function Count_Things(n) result(c)
              end function Count_Things
              recursive subroutine Walk(x)
                character(len=32) :: s = 'subroutine fake()'
              end subroutine Walk
              module procedure not_a_unit
            end module t_mod
            """,
        )
        self.assertEqual(self.pairs()["t_mod"].data["routines_only_moab"], ["count_things", "walk"])

    def test_missing_directories(self):
        ctx = fixture_context(self.dirs)
        self.assertEqual(driver_pairs(ctx, {"source": "e3sm", "moab_dir": "nope-a", "mct_dir": "nope-b"}), [])
        self.assertEqual(sorted(p for p, _ in ctx.failures), ["nope-a", "nope-b"])


if __name__ == "__main__":
    unittest.main()
