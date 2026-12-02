import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from fixtures import build_fixture
from kb_assistant.config import ContainsRule, load_domain
from kb_assistant.ingest import iter_files
from kb_assistant.ingest.git_repo import blob_url, repo_revision, rev_mismatch

DOMAIN_YAML = """\
name: moab
description: test
sources:
  - name: e3sm
    type: git_repo
    local_path: e3sm
    url: https://github.com/E3SM-Project/E3SM
    rev: abc123
    sparse: [driver-moab, driver-mct]
    include: ["driver-moab/**"]
    contains:
      - paths: ["components/**/*.F90"]
        pattern: imoab
  - name: moab
    type: git_repo
    local_path: moab
    web_url: "{url}/src/{sha}/{path}#lines-{start}:{end}"
apidocs:
  base_url: https://example.org/docs/
  cache_dir: apidocs
  source: moab
structured:
  - extractor: imoab_api
    source: moab
    header: src/moab/iMOAB.h
"""


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.roots = build_fixture(self.root)

    def test_contains_rule_filters_by_text(self):
        e3sm = self.roots["e3sm"]
        paths = {
            rel
            for _, rel in iter_files(
                e3sm,
                include=["driver-moab/**"],
                exclude=[],
                max_kb=512,
                contains=[ContainsRule(paths=["components/**/*.F90"], pattern="imoab")],
            )
        }
        self.assertIn("components/eam/src/cpl/atm_comp_mct.F90", paths)
        self.assertNotIn("components/eam/src/physics/zm_conv.F90", paths)
        self.assertIn("driver-moab/main/cplcomp_exchange_mod.F90", paths)
        self.assertNotIn("driver-mct/main/cplcomp_exchange_mod.F90", paths)

    def test_contains_respects_exclude(self):
        e3sm = self.roots["e3sm"]
        paths = [
            rel
            for _, rel in iter_files(
                e3sm, ["driver-moab/**"], ["components/eam/src/cpl/**"], 512,
                contains=[ContainsRule(paths=["components/**/*.F90"], pattern="imoab")],
            )
        ]
        self.assertNotIn("components/eam/src/cpl/atm_comp_mct.F90", paths)

    def test_bitbucket_url_template(self):
        u = blob_url(
            "https://bitbucket.org/fathomteam/moab", "abc", "src/iMOAB.cpp", 3, 9,
            web_url="{url}/src/{sha}/{path}#lines-{start}:{end}",
        )
        self.assertEqual(u, "https://bitbucket.org/fathomteam/moab/src/abc/src/iMOAB.cpp#lines-3:9")

    def test_github_url_unchanged(self):
        self.assertEqual(
            blob_url("https://github.com/o/r", "abc", "a/b.F90", 3, 9),
            "https://github.com/o/r/blob/abc/a/b.F90#L3-L9",
        )

    def test_load_domain_structured_list(self):
        p = self.root / "d.yaml"
        p.write_text(DOMAIN_YAML)
        cfg = load_domain(p, base_dir=self.root)
        self.assertEqual(cfg.structured[0]["extractor"], "imoab_api")
        e3sm = cfg.source("e3sm")
        self.assertEqual(e3sm.contains[0].pattern, "imoab")
        self.assertEqual(e3sm.rev, "abc123")
        self.assertEqual(e3sm.sparse, ["driver-moab", "driver-mct"])
        self.assertEqual(cfg.source("moab").web_url, "{url}/src/{sha}/{path}#lines-{start}:{end}")
        self.assertEqual(cfg.apidocs["cache_dir"], self.root / "apidocs")

    def test_structured_list_or_cime_mapping(self):
        p = self.root / "cime.yaml"
        p.write_text("name: x\nsources: []\nstructured:\n  repo: E3SM\n")
        self.assertEqual(load_domain(p).structured, {"repo": "E3SM"})
        p.write_text("name: x\nsources: []\nstructured: imoab_api\n")
        with self.assertRaisesRegex(ValueError, "structured must be a list"):
            load_domain(p)

    def test_rev_mismatch_none_without_git(self):
        self.assertIsNone(rev_mismatch(self.roots["mct"], "abc"))

    def test_rev_mismatch_in_git_checkout(self):
        repo = self.root / "repo"
        repo.mkdir()
        (repo / "a.txt").write_text("x\n")

        def git(*args):
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                check=True, capture_output=True,
            )

        git("init", "-q")
        git("add", "a.txt")
        git("commit", "-q", "-m", "init")
        sha, _ = repo_revision(repo)
        self.assertEqual(len(sha), 40)
        self.assertIsNone(rev_mismatch(repo, sha))
        self.assertIsNone(rev_mismatch(repo, sha[:7]))
        self.assertIn("deadbeef", rev_mismatch(repo, "deadbeef"))
        # A plain directory inside a checkout must not inherit the parent's revision.
        sub = repo / "sub"
        sub.mkdir()
        self.assertEqual(repo_revision(sub), ("", ""))


if __name__ == "__main__":
    unittest.main()
