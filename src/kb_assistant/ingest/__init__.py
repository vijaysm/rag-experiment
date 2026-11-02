"""Source connectors. Each yields Chunk objects for one configured source."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=256)
def _glob_regex(pattern: str) -> re.Pattern:
    """Translate a glob with ** (any depth, including zero dirs) into a regex."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def matches(rel_path: str, patterns: list[str]) -> bool:
    return any(_glob_regex(p).match(rel_path) for p in patterns)


def iter_files(root: Path, include: list[str], exclude: list[str], max_kb: int):
    """Yield (abs_path, rel_posix_path) under root filtered by include/exclude globs."""
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        if include and not matches(rel, include):
            continue
        if exclude and matches(rel, exclude):
            continue
        if p.stat().st_size > max_kb * 1024:
            continue
        yield p, rel
