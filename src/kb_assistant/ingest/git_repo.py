"""Ingest a local clone of a git repository (docs, configs, code)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..chunking import Chunk, split_file
from ..config import SourceConfig
from . import iter_files


def repo_revision(root: Path) -> tuple[str, str]:
    """Return (commit sha, human version such as a tag or 'master@abc1234')."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    # A plain directory nested in some other checkout must not report that checkout's HEAD.
    top = git("rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() != root.resolve():
        return "", ""
    sha = git("rev-parse", "HEAD")
    if not sha:
        return "", ""
    tag = git("describe", "--tags", "--exact-match")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    return sha, tag or f"{branch}@{sha[:7]}"


def rev_mismatch(root: Path, rev: str) -> str | None:
    """Message when the checkout at root is not at the pinned rev; None when it is (or unknown)."""
    if not rev:
        return None
    sha, _ = repo_revision(root)
    if not sha or sha.startswith(rev):
        return None
    return f"{root} is at {sha[:12]}, config pins {rev[:12]} (run `kb fetch`)"


def blob_url(base_url: str, sha: str, path: str, start: int, end: int, web_url: str = "") -> str:
    if not base_url:
        return ""
    ref = sha or "HEAD"
    if web_url:
        return web_url.format(url=base_url.rstrip("/"), sha=ref, path=path, start=start, end=end)
    anchor = f"#L{start}-L{end}" if end > start else f"#L{start}"
    return f"{base_url.rstrip('/')}/blob/{ref}/{path}{anchor}"


def ingest_git_repo(src: SourceConfig, domain: str, files: list[Path] | None = None):
    """Chunks of the source's files; `files` reuses an already filtered listing of the checkout."""
    root = src.local_path
    if not root.exists():
        raise FileNotFoundError(
            f"{root} not found. Clone it first, e.g.\n"
            f"  git clone --depth 1 {src.url} {root}"
        )
    sha, version = repo_revision(root)
    if files is None:
        listing = iter_files(root, src.include, src.exclude, src.max_file_kb, src.contains)
    else:
        listing = ((p, p.relative_to(root).as_posix()) for p in files)
    for abs_path, rel in listing:
        try:
            text = abs_path.read_text(errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        if not lines:
            continue
        kind, spans = split_file(lines, rel, rel)
        for sp in spans:
            body = "\n".join(lines[sp.start - 1 : sp.end]).strip()
            if not body:
                continue
            yield Chunk(
                domain=domain,
                source=src.name,
                kind=kind,
                path=rel,
                title=sp.title,
                text=body,
                start_line=sp.start,
                end_line=sp.end,
                url=blob_url(src.url, sha, rel, sp.start, sp.end, src.web_url),
                version=version,
                acl_group=src.acl_group,
                meta=dict(sp.meta),
            )
