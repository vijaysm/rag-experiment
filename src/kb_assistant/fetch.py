"""Clone or update git sources to their pinned revision (`kb fetch`)."""

from __future__ import annotations

import subprocess

from .config import SourceConfig


def fetch_commands(src: SourceConfig) -> list[list[str]]:
    """The git commands that bring src.local_path to src.rev."""
    path = str(src.local_path)
    git = ["git", "-C", path]
    cmds: list[list[str]] = []
    if (src.local_path / ".git").exists():
        cmds.append([*git, "fetch", "origin"])
        if src.sparse:
            cmds.append([*git, "sparse-checkout", "set", *src.sparse])
    elif src.sparse:
        cmds.append(["git", "clone", "--filter=blob:none", "--no-checkout", src.url, path])
        cmds.append([*git, "sparse-checkout", "set", *src.sparse])
        if not src.rev:
            cmds.append([*git, "checkout"])
    else:
        cmds.append(["git", "clone", "--filter=blob:none", src.url, path])
    if src.rev:
        cmds.append([*git, "checkout", "--detach", src.rev])
    return cmds


def fetch_source(src: SourceConfig, run=subprocess.run) -> str:
    if src.type != "git_repo":
        return "skipped: not git_repo"
    if not src.url:
        return "skipped: no url"
    existed = (src.local_path / ".git").exists()
    src.local_path.parent.mkdir(parents=True, exist_ok=True)
    for cmd in fetch_commands(src):
        run(cmd, check=True)
    return "updated" if existed else "cloned"
