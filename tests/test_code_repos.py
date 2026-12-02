"""Code repositories: sync (incl. a submodule pinned by its parent), citations, rst docs.

Builds two local git repositories, "cime" and "e3sm" (which pins cime as a
submodule at `cime`), then runs `sync_domain` and ingests both.
Run: python -m unittest discover tests
"""

import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from kb_assistant.chunking import split_rst
from kb_assistant.config import DomainConfig, SourceConfig, load_domain
from kb_assistant.ingest.repos import head_commit, https_url, sync_domain
from kb_assistant.pipeline import ingest_domain
from kb_assistant.store import Store


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def make_repo(path: Path, files: dict[str, str]) -> str:
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "master")
    git(path, "config", "user.email", "t@example.com")
    git(path, "config", "user.name", "t")
    git(path, "config", "uploadpack.allowAnySHA1InWant", "true")
    for rel, body in files.items():
        p = path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(body))
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "init")
    return git(path, "rev-parse", "HEAD")


CIME_FILES = {
    "doc/source/running.rst": """\
        .. _running:

        Running a Case
        ==============
        Intro.

        Submitting a Case
        -----------------
        Use case.submit to submit the run.
        """,
    "CIME/case/case_submit.py": """\
        import os


        def submit(case, job=None):
            return _submit(case, job)
        """,
}

E3SM_FILES = {
    "docs/index.md": "# E3SM\nRead the docs.\n",
    "driver-moab/main/seq_map_mod.F90": """\
        module seq_map_mod
        contains
          subroutine moab_map_init_rcfile(mapper)
            integer :: mapper
          end subroutine moab_map_init_rcfile
        end module seq_map_mod
        """,
}

DOMAIN = """\
name: e3sm
description: test
sources:
  - name: E3SM
    type: git_repo
    url: {e3sm}
    local_path: data/repos/E3SM
    ref: master
    include: ["docs/**/*.md", "driver-*/**/*.F90", "cime/**"]
  - name: CIME
    type: git_repo
    url: {cime}
    local_path: data/repos/CIME
    submodule_of: E3SM
    submodule_path: cime
    include: ["doc/**/*.rst", "CIME/**/*.py"]
"""


class RstTests(unittest.TestCase):
    def test_rst_headings(self):
        lines = textwrap.dedent(CIME_FILES["doc/source/running.rst"]).splitlines()
        spans = split_rst(lines, "running.rst")
        self.assertEqual([s.title for s in spans],
                         ["running.rst", "running.rst > Running a Case",
                          "running.rst > Running a Case > Submitting a Case"])
        self.assertEqual(spans[2].start, 7)

    def test_https_url(self):
        self.assertEqual(https_url("git@github.com:ESMCI/cime.git"), "https://github.com/ESMCI/cime.git")
        self.assertEqual(https_url("https://x/y"), "https://x/y")


class SyncAndIngest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.cime_sha = make_repo(base / "up" / "cime", CIME_FILES)
        # A second CIME commit that E3SM does NOT pin: sync must ignore it.
        (base / "up" / "cime" / "NEW.md").write_text("# new\n")
        git(base / "up" / "cime", "add", "-A")
        git(base / "up" / "cime", "commit", "-q", "-m", "later")
        e3sm = base / "up" / "e3sm"
        make_repo(e3sm, E3SM_FILES)
        git(e3sm, "update-index", "--add", "--cacheinfo", f"160000,{self.cime_sha},cime")
        git(e3sm, "commit", "-q", "-m", "pin cime")
        self.e3sm_sha = git(e3sm, "rev-parse", "HEAD")
        self.cime_url = (base / "up" / "cime").as_uri()
        (base / "e3sm.yaml").write_text(DOMAIN.format(e3sm=e3sm.as_uri(), cime=self.cime_url))
        self.cfg = load_domain(base / "e3sm.yaml", base_dir=base)
        self.base = base

    def tearDown(self):
        self.tmp.cleanup()

    def test_sync_pins_submodule_and_cites_each_repo(self):
        res = {r.source: r for r in sync_domain(self.cfg)}
        self.assertEqual(res["E3SM"].action, "cloned")
        self.assertEqual(res["E3SM"].commit, self.e3sm_sha)
        self.assertEqual(res["CIME"].commit, self.cime_sha)  # the pin, not CIME's tip
        self.assertEqual({r.action for r in sync_domain(self.cfg)}, {"unchanged"})

        store = Store(self.base / "kb.sqlite")
        report = ingest_domain(self.cfg, store)
        self.assertEqual(report["sources"]["CIME"]["chunks"], 5)  # 3 rst sections + py header + submit()
        hits = store.search("which function implements case.submit", k=5, source="CIME")
        sub = next(h.chunk for h in hits if h.chunk.path == "CIME/case/case_submit.py"
                   and "submit" in h.chunk.title)
        self.assertEqual(sub.meta["commit"], self.cime_sha)
        self.assertEqual(sub.meta["repo"], self.cime_url)
        self.assertIn(f"/blob/{self.cime_sha}/CIME/case/case_submit.py#L", sub.url)
        self.assertIn(f"@ {self.cime_sha[:7]} (E3SM pin)", sub.cite)

        f90 = store.search("moab_map_init_rcfile", k=3, source="E3SM")[0].chunk
        self.assertEqual(f90.path, "driver-moab/main/seq_map_mod.F90")
        self.assertEqual((f90.start_line, f90.meta["commit"]), (3, self.e3sm_sha))
        self.assertIn("master@", f90.version)
        store.db.close()

    def test_local_working_copy_is_left_alone(self):
        # A full (non-shallow) clone is someone's working copy: index it, never move it.
        dest = self.cfg.source("E3SM").local_path
        subprocess.run(["git", "clone", "-q", self.cfg.source("E3SM").url, str(dest)], check=True)
        r = {r.source: r for r in sync_domain(self.cfg, only=["E3SM"])}["E3SM"]
        self.assertEqual(r.action, "skipped")
        self.assertIn("update it yourself", r.detail)

    def test_submodule_files_in_a_recursive_checkout_are_not_indexed_as_parent(self):
        sync_domain(self.cfg)
        parent = self.cfg.source("E3SM").local_path
        (parent / "cime").mkdir(exist_ok=True)
        (parent / "cime" / "README.md").write_text("# cime readme\n")
        store = Store(self.base / "kb.sqlite")
        ingest_domain(self.cfg, store, only=["E3SM"])
        paths = {r[0] for r in store.db.execute("SELECT path FROM chunks WHERE source='E3SM'")}
        self.assertFalse(any(p.startswith("cime/") for p in paths), paths)
        store.db.close()


class PinnedSparseShared(unittest.TestCase):
    """`rev` and `sparse` (formerly `kb fetch`) and one checkout shared by two domains."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.up = self.base / "up"
        self.first = make_repo(self.up, {"driver-moab/a.F90": "a\n", "components/c.F90": "c\n", "docs/x.md": "x\n"})
        (self.up / "driver-moab" / "a.F90").write_text("a2\n")
        git(self.up, "commit", "-qam", "later")
        self.later = git(self.up, "rev-parse", "HEAD")

    def src(self, name="e3sm", **kw):
        return SourceConfig(name, "git_repo", self.base / "co", url=self.up.as_uri(), **kw)

    def test_pinned_sparse_checkout(self):
        cfg = DomainConfig("moab", "", [self.src(rev=self.first, sparse=["driver-moab"])], [])
        (r,) = sync_domain(cfg)
        self.assertEqual((r.action, r.commit), ("cloned", self.first))
        co = self.base / "co"
        self.assertEqual((co / "driver-moab" / "a.F90").read_text(), "a\n")
        self.assertFalse((co / "components").exists())
        self.assertEqual(sync_domain(cfg)[0].action, "unchanged")
        cfg.sources[0].rev = self.later
        self.assertEqual(sync_domain(cfg)[0].action, "updated")
        self.assertEqual((co / "driver-moab" / "a.F90").read_text(), "a2\n")

    def test_full_clone_from_old_kb_fetch_is_moved_to_the_pin(self):
        subprocess.run(["git", "clone", "-q", self.up.as_uri(), str(self.base / "co")], check=True)
        cfg = DomainConfig("moab", "", [self.src(rev=self.first)], [])
        (r,) = sync_domain(cfg)
        self.assertEqual((r.action, r.commit), ("updated", self.first))

    def test_two_domains_share_one_checkout(self):
        e3sm = DomainConfig("e3sm", "", [self.src("E3SM", options={"ref": "master"})], {})
        moab = DomainConfig("moab", "", [self.src("e3sm", options={"ref": "master"})], [])
        synced = {}
        (a,) = sync_domain(e3sm, synced=synced)
        (b,) = sync_domain(moab, synced=synced)
        self.assertEqual((a.action, b.action, b.detail), ("cloned", "shared", "checkout of e3sm/E3SM"))
        self.assertEqual(b.commit, head_commit(self.base / "co"))


if __name__ == "__main__":
    unittest.main()
