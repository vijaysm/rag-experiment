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
                         ["moab", "tempestremap", "mct", "e3sm", "manuscripts", "knowledge", "moab-docs",
                          "sigma-site", "moab-papers", "moab-confluence", "sigma-wordpress"])
        for s in self.cfg.sources:
            if s.name == "knowledge":  # written pages, tracked in the repository
                self.assertEqual(s.local_path, REPO / "knowledge")
                continue
            self.assertTrue(s.local_path.is_relative_to(REPO / "data"), s.name)
            if s.type == "git_repo" and s.name != "e3sm":
                self.assertEqual(s.local_path.parent, REPO / "data" / "sources")

    def test_git_sources_pinned(self):
        for s in self.cfg.sources:
            if s.type == "git_repo" and s.name != "e3sm":
                self.assertRegex(s.rev, r"^[0-9a-f]{40}$", s.name)
                self.assertTrue(s.url.startswith("https://"), s.name)

    def test_e3sm_drivers_share_the_e3sm_domain_checkout(self):
        e3sm = load_domain(REPO / "config" / "domains" / "e3sm.yaml", base_dir=REPO).source("E3SM")
        mine = self.cfg.source("e3sm")
        self.assertEqual((mine.local_path, mine.url, mine.rev, mine.sparse), (e3sm.local_path, e3sm.url, "", []))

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
