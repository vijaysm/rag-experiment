"""Exact facts extracted from source trees, and the registry of extractors that produce them."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .apidocs import ApiDocIndex
from .config import SourceConfig
from .ingest import iter_files
from .ingest.git_repo import blob_url, repo_revision

log = logging.getLogger(__name__)


@dataclass
class Fact:
    kind: str  # imoab_function | imoab_call | tool | driver_pair | api_doc
    key: str
    path: str
    line: int
    data: dict
    url: str = ""
    doc_url: str = ""
    extra_keys: list[str] = field(default_factory=list)
    source: str = ""

    def summary(self) -> str:
        """Text used for the searchable fact chunk."""
        d = self.data
        if self.kind == "imoab_function":
            params = "; ".join(
                f"{p['name']} [{p['direction']}] {p['type']}: {p['text']}".strip() for p in d.get("params", [])
            )
            return (
                f"iMOAB function {self.key}: {d.get('brief', '')}\n"
                f"Signature: {d.get('signature', '')}\n"
                f"Operations: {d.get('operations') or 'unspecified'}\n"
                f"Parameters: {params}"
            )
        if self.kind == "imoab_call":
            where = f" in {d['routine']}" if d.get("routine") else ""
            return f"{self.key} is called at {self.source}:{self.path}:{self.line}{where}: {d.get('text', '')}"
        if self.kind == "tool":
            opts = ", ".join(o["flag"] for o in d.get("options", []))
            return (
                f"Tool {self.key} ({d.get('suite', '')}): {d.get('description') or d.get('doc_title', '')}\n"
                f"Sources: {', '.join(d.get('sources', []))}\n"
                f"Options: {opts or ('none parsed' if not d.get('options_parsed') else 'none')}"
            )
        if self.kind == "driver_pair":
            return (
                f"Coupler driver file {self.key} ({d.get('status', '')}): "
                f"driver-moab {d.get('moab_path')}, driver-mct {d.get('mct_path')}\n"
                f"Routines only in MOAB driver: {', '.join(d.get('routines_only_moab', []))}\n"
                f"Routines only in MCT driver: {', '.join(d.get('routines_only_mct', []))}\n"
                f"Routines in both: {', '.join(d.get('routines_common', []))}"
            )
        if self.kind == "api_doc":
            return f"API documentation for {self.key} ({d.get('section', '')} {d.get('scope', '')}): {self.doc_url}"
        return f"{self.kind} {self.key}"


@dataclass
class ExtractContext:
    domain: str
    sources: dict[str, SourceConfig]
    revisions: dict[str, str]  # source -> commit sha ("" when not a checkout)
    apidocs: ApiDocIndex
    files: dict[str, list[Path]]  # source -> files that passed the source's filters
    failures: list[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def from_sources(cls, domain: str, sources: list[SourceConfig], apidocs: ApiDocIndex) -> "ExtractContext":
        """Context over the sources whose checkout exists."""
        present = [s for s in sources if s.type == "git_repo" and s.local_path.exists()]
        return cls(
            domain=domain,
            sources={s.name: s for s in present},
            revisions={s.name: repo_revision(s.local_path)[0] for s in present},
            apidocs=apidocs,
            files={
                s.name: [p for p, _ in iter_files(s.local_path, s.include, s.exclude, s.max_file_kb, s.contains)]
                for s in present
            },
        )

    def root(self, source: str) -> Path:
        return self.sources[source].local_path

    def rel(self, source: str, path: Path) -> str:
        return path.relative_to(self.root(source)).as_posix()

    def url(self, source: str, relpath: str, start: int, end: int) -> str:
        src = self.sources[source]
        return blob_url(src.url, self.revisions.get(source, ""), relpath, start, end, src.web_url)

    def fail(self, path: str, message: str) -> None:
        """Record a per-file failure; the extractor carries on with its other files."""
        log.warning("extract: %s: %s", path, message)
        self.failures.append((path, message))


EXTRACTORS: dict[str, Callable[[ExtractContext, dict], list[Fact]]] = {}


def extractor(name: str):
    def register(fn):
        EXTRACTORS[name] = fn
        return fn

    return register


def run_extractors(ctx: ExtractContext, specs: list[dict]) -> tuple[list[Fact], dict]:
    """Run each {extractor, ...options} spec; one failing spec never stops the others."""
    from . import extract  # noqa: F401  (registers the built-in extractors)

    facts: list[Fact] = []
    report: dict = {}
    for spec in specs:
        name = str(spec.get("extractor", ""))
        entry = report.setdefault(name, {"facts": 0, "failures": []})
        fn = EXTRACTORS.get(name)
        if fn is None:
            entry["failures"].append(("", f"unknown extractor {name!r}"))
            continue
        ctx.failures = []
        try:
            found = fn(ctx, spec)
        except Exception as exc:  # one broken extractor must not sink the ingest
            log.warning("extractor %s failed: %s", name, exc)
            entry["failures"].append(("", f"{type(exc).__name__}: {exc}"))
            found = []
        entry["failures"].extend(ctx.failures)
        entry["facts"] += len(found)
        facts.extend(found)
    return facts, report
