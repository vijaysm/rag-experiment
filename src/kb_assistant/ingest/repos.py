"""Clone or update the git repositories a domain indexes.

`kb repos sync` makes every `git_repo` source's local_path a shallow checkout:

* a plain source (E3SM on GitHub, MOAB on Bitbucket) is cloned at `ref`
  (default: the remote's default branch) with depth 1;
* a submodule source (CIME inside E3SM) sets `submodule_of: E3SM` and
  `submodule_path: cime`. It is fetched from its own `url` at exactly the commit
  the parent pins, so its citations point at the CIME repository at the commit
  E3SM actually uses, not at E3SM.

SSH submodule URLs (git@github.com:ESMCI/cime.git) are rewritten to HTTPS so
the sync works without SSH keys.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..config import DomainConfig, SourceConfig

log = logging.getLogger(__name__)


@dataclass
class SyncResult:
    source: str
    path: Path
    commit: str
    action: str  # cloned | updated | unchanged | skipped
    detail: str = ""


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    cmd = ["git", *(["-C", str(cwd)] if cwd else []), *args]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def https_url(url: str) -> str:
    """git@host:org/repo(.git) -> https://host/org/repo(.git)."""
    if url.startswith("git@") and ":" in url:
        host, path = url[4:].split(":", 1)
        return f"https://{host}/{path}"
    return url


def pinned_submodule_commit(parent: Path, sub_path: str) -> str:
    """The commit the parent repository pins for a submodule (its gitlink entry)."""
    out = _git("ls-tree", "HEAD", sub_path, cwd=parent, check=False)
    # "160000 commit <sha>\t<path>"
    parts = out.split()
    if len(parts) >= 3 and parts[1] == "commit":
        return parts[2]
    return ""


def head_commit(path: Path) -> str:
    if not (path / ".git").exists():
        return ""
    return _git("rev-parse", "HEAD", cwd=path, check=False)


def is_managed(path: Path) -> bool:
    """True for a clean, shallow checkout, which is what `kb repos sync` creates.
    A full clone or one with local changes is a person's working copy: leave it alone."""
    shallow = _git("rev-parse", "--is-shallow-repository", cwd=path, check=False) == "true"
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no", cwd=path, check=False))
    return shallow and not dirty


def _fetch_commit(path: Path, url: str, ref: str, branch: str = "") -> None:
    """Make `path` a depth-1 checkout of `ref` (a branch, tag or full commit sha).
    With `branch`, the checkout stays on that local branch instead of a detached HEAD."""
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        _git("init", "-q", cwd=path)
        _git("remote", "add", "origin", url, cwd=path)
    else:
        _git("remote", "set-url", "origin", url, cwd=path)
    _git("fetch", "-q", "--depth", "1", "origin", ref, cwd=path)
    if branch:
        _git("checkout", "-q", "--force", "-B", branch, "FETCH_HEAD", cwd=path)
    else:
        _git("checkout", "-q", "--force", "FETCH_HEAD", cwd=path)


def sync_source(src: SourceConfig, domain: DomainConfig, dry_run: bool = False) -> SyncResult:
    path = src.local_path
    before = head_commit(path)
    if not src.url:
        return SyncResult(src.name, path, before, "skipped", "no url configured")
    url = https_url(src.url)
    parent_name = src.options.get("submodule_of")
    if parent_name:
        parent = domain.source(parent_name).local_path
        if not head_commit(parent):
            return SyncResult(src.name, path, before, "skipped",
                              f"sync {parent_name} first ({parent} is not a checkout)")
        ref = pinned_submodule_commit(parent, src.options["submodule_path"])
        if not ref:
            return SyncResult(src.name, path, before, "skipped",
                              f"{parent_name} pins no submodule at {src.options['submodule_path']}")
        if ref == before:
            return SyncResult(src.name, path, before, "unchanged", f"pinned by {parent_name}")
        detail = f"pinned by {parent_name}"
    else:
        ref = str(src.options.get("ref") or "HEAD")
        detail = f"ref {ref}"
    if before and not is_managed(path):
        # Never move or clobber someone's own working copy; index it as it is.
        return SyncResult(src.name, path, before, "skipped",
                          "not a shallow checkout made by `kb repos sync`; update it yourself")
    if not before and path.exists() and any(path.iterdir()):
        return SyncResult(src.name, path, before, "skipped",
                          f"{path} exists, is not empty and is not a git checkout")
    if dry_run:
        return SyncResult(src.name, path, before, "skipped", f"dry run: would fetch {url} {ref}")
    is_sha = len(ref) == 40 and all(c in "0123456789abcdef" for c in ref.lower())
    if not before and not parent_name and not is_sha:
        # A clone keeps the branch name, which gives readable versions (master@abc1234).
        path.parent.mkdir(parents=True, exist_ok=True)
        branch_args = [] if ref == "HEAD" else ["--branch", ref]
        _git("clone", "-q", "--depth", "1", *branch_args, url, str(path))
    else:
        branch = ""
        if not parent_name and before:
            current = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=path, check=False)
            if ref == "HEAD" and current != "HEAD":
                ref = branch = current  # update the branch the clone tracks
            elif ref != "HEAD" and not is_sha:
                branch = ref
        _fetch_commit(path, url, ref, branch)
    after = head_commit(path)
    action = "cloned" if not before else ("unchanged" if after == before else "updated")
    return SyncResult(src.name, path, after, action, detail)


def sync_domain(domain: DomainConfig, only: list[str] | None = None,
                dry_run: bool = False) -> list[SyncResult]:
    """Sync every git_repo source; parents before the submodules that depend on them."""
    srcs = [s for s in domain.sources if s.type == "git_repo" and (not only or s.name in only)]
    srcs.sort(key=lambda s: bool(s.options.get("submodule_of")))
    results = []
    for s in srcs:
        try:
            r = sync_source(s, domain, dry_run=dry_run)
        except RuntimeError as e:
            r = SyncResult(s.name, s.local_path, head_commit(s.local_path), "skipped", str(e))
        log.info("%s: %s %s %s", r.source, r.action, r.commit[:12], r.detail)
        results.append(r)
    return results
