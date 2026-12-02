import tempfile
import unittest
from pathlib import Path

from fixtures import build_fixture


class FixtureTest(unittest.TestCase):
    def test_fixture_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = build_fixture(Path(tmp))
            self.assertEqual(sorted(roots), ["apidocs", "e3sm", "mct", "moab", "tempestremap"])
            for root in roots.values():
                self.assertTrue(root.is_dir())
            self.assertTrue((roots["moab"] / "src/moab/iMOAB.h").is_file())
            self.assertTrue((roots["e3sm"] / "driver-mct/main/cplcomp_exchange_mod.F90").is_file())
            self.assertTrue((roots["apidocs"] / "functions_0.js").is_file())


if __name__ == "__main__":
    unittest.main()
