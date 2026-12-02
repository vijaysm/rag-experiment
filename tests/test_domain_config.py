import unittest
from pathlib import Path

import kb_assistant.extract  # noqa: F401  (registers the extractors)
from kb_assistant.config import load_domain
from kb_assistant.facts import EXTRACTORS

REPO = Path(__file__).resolve().parent.parent


class MoabDomainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_domain(REPO / "config/domains/moab.yaml", base_dir=REPO)

    def test_sources(self):
        self.assertEqual([s.name for s in self.cfg.sources],
                         ["moab", "tempestremap", "mct", "e3sm", "manuscripts", "moab-docs", "sigma-site",
                          "moab-papers", "moab-confluence", "sigma-wordpress"])
        for s in self.cfg.sources:
            self.assertTrue(s.local_path.is_relative_to(REPO / "data"), s.name)
            if s.type == "git_repo":
                self.assertEqual(s.local_path.parent, REPO / "data" / "sources")

    def test_git_sources_pinned(self):
        for s in self.cfg.sources:
            if s.type == "git_repo":
                self.assertRegex(s.rev, r"^[0-9a-f]{40}$", s.name)
                self.assertTrue(s.url.startswith("https://"), s.name)

    def test_structured_entries_resolve(self):
        names = {s.name for s in self.cfg.sources}
        self.assertEqual([e["extractor"] for e in self.cfg.structured],
                         ["imoab_api", "imoab_calls", "moab_tools", "tempest_cli", "driver_pairs", "apidocs"])
        for e in self.cfg.structured:
            self.assertIn(e["extractor"], EXTRACTORS)
            for src in [e["source"]] if "source" in e else e["sources"]:
                self.assertIn(src, names)

    def test_apidocs(self):
        self.assertEqual(self.cfg.apidocs["base_url"], "https://web.cels.anl.gov/projects/sigma/docs/moab/")
        self.assertEqual(self.cfg.apidocs["source"], "moab")
        self.assertEqual(Path(self.cfg.apidocs["cache_dir"]), REPO / "data/apidocs/moab")


if __name__ == "__main__":
    unittest.main()
