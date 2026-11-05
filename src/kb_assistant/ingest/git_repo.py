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

    sha = git("rev-parse", "HEAD")
    if not sha:
        return "", ""
    tag = git("describe", "--tags", "--exact-match")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    return sha, tag or f"{branch}@{sha[:7]}"


def blob_url(base_url: str, sha: str, path: str, start: int, end: int) -> str:
    """Permalink to a line range at a commit, for GitHub, GitLab or Bitbucket."""
    if not base_url:
        return ""
    base, ref = base_url.rstrip("/").removesuffix(".git"), sha or "HEAD"
    if "bitbucket.org" in base:
        anchor = f"#lines-{start}:{end}" if end > start else f"#lines-{start}"
        return f"{base}/src/{ref}/{path}{anchor}"
    if "gitlab" in base:
        anchor = f"#L{start}-{end}" if end > start else f"#L{start}"
        return f"{base}/-/blob/{ref}/{path}{anchor}"
    anchor = f"#L{start}-L{end}" if end > start else f"#L{start}"
    return f"{base}/blob/{ref}/{path}{anchor}"


def ingest_git_repo(src: SourceConfig, domain: str):
    root = src.local_path
    if not root.exists():
        raise FileNotFoundError(
            f"{root} not found. Clone it first, e.g.\n"
            f"  git clone --depth 1 {src.url} {root}"
        )
    sha, version = repo_revision(root)
    for abs_path, rel in iter_files(root, src.include, src.exclude, src.max_file_kb):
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
            # Enrich text with file breadcrumb for better embeddings without harming citation
            from ..chunking import enrich_text
            enriched = enrich_text(rel, sp.title, body)
            yield Chunk(
                domain=domain,
                source=src.name,
                kind=kind,
                path=rel,
                title=sp.title,
                text=enriched,
                start_line=sp.start,
                end_line=sp.end,
                url=blob_url(src.url, sha, rel, sp.start, sp.end),
                version=version,
                acl_group=src.acl_group,
            )
