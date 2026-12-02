import tempfile
import unittest
from pathlib import Path

from kb_assistant.config import SourceConfig
from kb_assistant.fetch import fetch_commands, fetch_source


class FetchTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def src(self, **kw):
        base = dict(name="e3sm", type="git_repo", local_path=self.root / "e3sm",
                    url="https://github.com/E3SM-Project/E3SM")
        base.update(kw)
        return SourceConfig(**base)

    def test_sparse_clone_commands(self):
        s = self.src(rev="5cfd7f6", sparse=["driver-moab", "driver-mct"])
        path = str(s.local_path)
        self.assertEqual(fetch_commands(s), [
            ["git", "clone", "--filter=blob:none", "--no-checkout", s.url, path],
            ["git", "-C", path, "sparse-checkout", "set", "driver-moab", "driver-mct"],
            ["git", "-C", path, "checkout", "--detach", "5cfd7f6"],
        ])

    def test_full_clone_commands(self):
        s = self.src(rev="abc")
        path = str(s.local_path)
        self.assertEqual(fetch_commands(s), [
            ["git", "clone", "--filter=blob:none", s.url, path],
            ["git", "-C", path, "checkout", "--detach", "abc"],
        ])

    def test_clone_without_rev_uses_default_branch(self):
        s = self.src()
        self.assertEqual(fetch_commands(s), [["git", "clone", "--filter=blob:none", s.url, str(s.local_path)]])

    def test_existing_checkout_fetches(self):
        s = self.src(rev="abc")
        (s.local_path / ".git").mkdir(parents=True)
        path = str(s.local_path)
        self.assertEqual(fetch_commands(s), [
            ["git", "-C", path, "fetch", "origin"],
            ["git", "-C", path, "checkout", "--detach", "abc"],
        ])

    def test_fetch_source_runs_commands_and_reports(self):
        ran = []
        s = self.src(rev="abc")
        status = fetch_source(s, run=lambda cmd, check: ran.append((cmd, check)))
        self.assertEqual(status, "cloned")
        self.assertEqual([c for c, _ in ran], fetch_commands(s))
        self.assertTrue(all(check for _, check in ran))

    def test_local_docs_and_urlless_skipped(self):
        ran = []
        docs = SourceConfig(name="manuscripts", type="local_docs", local_path=self.root / "m")
        self.assertEqual(fetch_source(docs, run=lambda *a, **k: ran.append(a)), "skipped: not git_repo")
        self.assertEqual(fetch_source(self.src(url=""), run=lambda *a, **k: ran.append(a)), "skipped: no url")
        self.assertEqual(ran, [])


if __name__ == "__main__":
    unittest.main()
