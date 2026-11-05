"""Domain configuration: which sources feed one knowledge domain."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class SourceConfig:
    name: str
    type: str  # git_repo | local_docs | publications | docs_site | confluence | confluence_crawl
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
    if not raw or "name" not in raw:
        raise ValueError(f"{path}: missing required field 'name'")
    base = Path(base_dir) if base_dir else Path.cwd()
    valid_types = {"git_repo", "local_docs", "publications", "docs_site", "confluence", "confluence_crawl"}
    sources = []
    for s in raw.get("sources", []):
        if "name" not in s or "type" not in s or "local_path" not in s:
            raise ValueError(f"{path}: source missing name/type/local_path: {s}")
        if s["type"] not in valid_types:
            raise ValueError(f"{path}: unknown source type {s['type']!r} (valid: {sorted(valid_types)})")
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
                max_file_kb=int(s.get("max_file_kb", 400)),
                options={k: v for k, v in s.items() if k not in _SOURCE_KEYS},
            )
        )
    if not sources:
        raise ValueError(f"{path}: no sources defined")
    return DomainConfig(
        name=raw["name"],
        description=raw.get("description", "").strip(),
        sources=sources,
        structured=raw.get("structured", {}),
    )


def load_all_domains(domain_dir: str | Path = "config/domains", base_dir: str | Path | None = None) -> list[DomainConfig]:
    """Load every *.yaml/*.yml in domain_dir."""
    d = Path(domain_dir)
    if not d.exists():
        return []
    files = sorted(d.glob("*.yaml")) + sorted(d.glob("*.yml"))
    return [load_domain(f, base_dir=base_dir) for f in files]
