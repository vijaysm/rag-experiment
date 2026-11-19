"""Domain configuration: which sources feed one knowledge domain."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class SourceConfig:
    name: str
    type: str  # git_repo | local_docs | publications | confluence
    local_path: Path
    url: str = ""
    acl_group: str = "public"
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    max_file_kb: int = 400
    options: dict = field(default_factory=dict)  # connector-specific, e.g. publication queries


@dataclass
class DomainConfig:
    name: str
    description: str
    sources: list[SourceConfig]
    structured: dict

    def source(self, name: str) -> SourceConfig:
        for s in self.sources:
            if s.name == name:
                return s
        raise KeyError(f"no source named {name!r} in domain {self.name!r}")


_SOURCE_KEYS = {"name", "type", "local_path", "url", "acl_group", "include", "exclude", "max_file_kb"}


def load_domain(path: str | Path, base_dir: str | Path | None = None) -> DomainConfig:
    """Load a domain YAML. Relative local paths resolve against base_dir (default: cwd)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    base = Path(base_dir) if base_dir else Path.cwd()
    sources = []
    for s in raw.get("sources", []):
        local = Path(s["local_path"])
        if not local.is_absolute():
            local = base / local
        sources.append(
            SourceConfig(
                name=s["name"],
                type=s["type"],
                local_path=local,
                url=s.get("url", ""),
                acl_group=s.get("acl_group", "public"),
                include=s.get("include", []),
                exclude=s.get("exclude", []),
                max_file_kb=s.get("max_file_kb", 400),
                options={k: v for k, v in s.items() if k not in _SOURCE_KEYS},
            )
        )
    return DomainConfig(
        name=raw["name"],
        description=raw.get("description", "").strip(),
        sources=sources,
        structured=raw.get("structured", {}),
    )
