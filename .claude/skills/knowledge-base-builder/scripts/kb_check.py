#!/usr/bin/env python3
"""Check a source-grounded Markdown knowledge base against the code it describes.

    python kb_check.py KB_DIR [--json report.json] [--strict]

KB_DIR holds kb.yaml and the pages (*.md, any depth; INDEX.md and files starting with
"_" are skipped). For every page it checks:

  frontmatter  required fields, id == file stem, status/kind/level values, tags drawn
               from the vocabulary in kb.yaml, `related` ids that exist
  snippets     every fenced code block is preceded by `<!-- src: REPO:PATH#La-Lb -->`
               and its lines appear, in order, among those lines of PATH at the pinned
               rev (elision lines `...`, `// ...`, `! ...`, `# ...`, `C ...` skip text);
               or by `<!-- illustrative -->`, which is allowed but counted
  permalinks   links to a configured repo URL at the pinned rev name a file that exists,
               and their line ranges fit inside it
  links        relative links to other pages resolve
  symbols      backticked names matching kb.yaml `symbols` patterns occur in the repo

Errors fail the check (exit 1); warnings do not, unless --strict. Needs git and PyYAML.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("kb_check needs PyYAML (pip install pyyaml)")

REQUIRED = ("id", "title", "summary", "kind", "level", "tags", "sources", "status")
KINDS = {"overview", "concept", "algorithm", "walkthrough", "api", "howto", "data-format",
         "comparison", "pitfalls", "glossary", "methodology"}
LEVELS = {"intro", "intermediate", "advanced"}
STATUSES = {"draft", "checked", "reviewed"}
# Diagrams, math and sample output need no source marker; code must have one.
UNMARKED_OK = {"mermaid", "math", "text", "output"}
SRC_MARK = re.compile(r"<!--\s*src:\s*([\w.-]+):([^#\s]+)#L(\d+)(?:-L(\d+))?\s*-->")
ILLUS_MARK = re.compile(r"<!--\s*illustrative\b.*?-->")
FENCE = re.compile(r"^(\s*)(```+|~~~+)(.*)$")
ELISION = re.compile(r"^\s*(\.\.\.|//\s*\.\.\.|!\s*\.\.\.|#\s*\.\.\.|C\s+\.\.\.|/\*\s*\.\.\.\s*\*/)\s*$")
MD_LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
CODE_SPAN = re.compile(r"`([^`\n]+)`")


def split_frontmatter(text: str) -> tuple[dict | None, str, int]:
    """(frontmatter, body, line number where the body starts)."""
    if not text.startswith("---\n"):
        return None, text, 1
    end = text.find("\n---", 4)
    if end < 0:
        return None, text, 1
    fm = yaml.safe_load(text[4:end]) or {}
    body_start = text.count("\n", 0, end + 4) + 2
    return fm, text[end + 4:].lstrip("\n"), body_start


class Repos:
    def __init__(self, cfg: dict, root: Path):
        self.cfg = cfg
        self.root = root

    def path(self, name: str) -> Path:
        p = Path(self.cfg[name]["path"]).expanduser()
        return p if p.is_absolute() else (self.root / p).resolve()

    @lru_cache(maxsize=None)
    def lines(self, name: str, rel: str) -> list[str] | None:
        r = self.cfg[name]
        out = subprocess.run(["git", "-C", str(self.path(name)), "show", f"{r['rev']}:{rel}"],
                             capture_output=True, text=True, errors="replace")
        return out.stdout.splitlines() if out.returncode == 0 else None

    @lru_cache(maxsize=None)
    def has_symbol(self, name: str, sym: str) -> bool:
        r = self.cfg[name]
        out = subprocess.run(["git", "-C", str(self.path(name)), "grep", "-q", "-F", "-w", sym, r["rev"]],
                             capture_output=True)
        return out.returncode == 0

    def permalink(self, url: str) -> tuple[str, str, int | None, int | None] | None:
        """(repo, path, start, end) for a URL into a configured repo at its pinned rev."""
        for name, r in self.cfg.items():
            base = r.get("url", "").rstrip("/")
            if not base or not url.startswith(base + "/"):
                continue
            m = re.match(r"(?:blob|tree|src)/([^/]+)/([^#?]+)(?:#L?(\d+)(?:[-:]L?(\d+))?)?",
                         url[len(base) + 1:].replace("#lines-", "#L"))
            if not m:
                return (name, "", None, None)
            rev, path, a, b = m.groups()
            if not r["rev"].startswith(rev) and not rev.startswith(r["rev"][:7]):
                return (name, f"!rev {rev}", None, None)
            return (name, path, int(a) if a else None, int(b) if b else (int(a) if a else None))
        return None


def norm(s: str) -> str:
    return s.rstrip()


def snippet_matches(block: list[str], src: list[str]) -> bool:
    """Block lines appear in order in src (after trimming trailing space and common
    indentation of the block); elision lines skip any number of source lines."""
    body = [b for b in block]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    if not body:
        return False
    src_n = [norm(s) for s in src]
    pos, gap_ok = 0, False
    for line in body:
        if ELISION.match(line):
            gap_ok = True
            continue
        if not line.strip():
            continue
        want = line.strip()
        found = None
        rng = range(pos, len(src_n)) if (gap_ok or pos == 0) else range(pos, min(pos + 1, len(src_n)))
        for i in rng:
            if src_n[i].strip() == want:
                found = i
                break
        if found is None and not gap_ok and pos > 0:
            # allow blank source lines between consecutive block lines
            j = pos
            while j < len(src_n) and not src_n[j].strip():
                j += 1
            if j < len(src_n) and src_n[j].strip() == want:
                found = j
        if found is None:
            return False
        pos, gap_ok = found + 1, False
    return True


def check_page(path: Path, kb: Path, cfg: dict, repos: Repos, ids: set[str]) -> dict:
    rep = {"page": str(path.relative_to(kb)), "errors": [], "warnings": [],
           "snippets": 0, "illustrative": 0, "permalinks": 0}
    err, warn = rep["errors"].append, rep["warnings"].append
    text = path.read_text()
    fm, body, body_line = split_frontmatter(text)
    if fm is None:
        err("no YAML frontmatter")
        return rep
    for k in REQUIRED:
        if k not in fm or fm[k] in (None, "", []):
            err(f"frontmatter: missing {k}")
    if fm.get("id") and fm["id"] != path.stem:
        err(f"frontmatter: id {fm['id']!r} != file name {path.stem!r}")
    if fm.get("kind") and fm["kind"] not in KINDS:
        err(f"frontmatter: kind {fm['kind']!r} not in {sorted(KINDS)}")
    if fm.get("level") and fm["level"] not in LEVELS:
        err(f"frontmatter: level {fm['level']!r} not in {sorted(LEVELS)}")
    if fm.get("status") and fm["status"] not in STATUSES:
        err(f"frontmatter: status {fm['status']!r} not in {sorted(STATUSES)}")
    if fm.get("status") == "reviewed":
        # "reviewed" is a person's sign-off: say who and when.
        for k in ("reviewed_by", "reviewed_on"):
            if not fm.get(k):
                err(f"frontmatter: status reviewed needs {k}")
    vocab = cfg.get("vocabulary", {})
    tags = fm.get("tags") or {}
    if not isinstance(tags, dict):
        err("frontmatter: tags must map facet -> list of values")
        tags = {}
    for facet, vals in tags.items():
        if facet not in vocab:
            err(f"tags: unknown facet {facet!r} (kb.yaml vocabulary: {sorted(vocab)})")
            continue
        for v in vals if isinstance(vals, list) else [vals]:
            if v not in vocab[facet]:
                err(f"tags: {facet}={v!r} not in vocabulary")
    for facet in cfg.get("required_facets", []):
        if not tags.get(facet):
            err(f"tags: required facet {facet!r} missing")
    for rid in fm.get("related") or []:
        if rid not in ids:
            err(f"related: no page {rid!r}")
    for s in fm.get("sources") or []:
        m = re.match(r"([\w.-]+):([^#\s]+)", str(s))
        if m and m.group(1) in repos.cfg:
            if repos.lines(m.group(1), m.group(2)) is None:
                err(f"sources: {s} not in {m.group(1)}@{repos.cfg[m.group(1)]['rev'][:10]}")
        elif m and not str(s).startswith(("http", "doi:")):
            warn(f"sources: {s} names no configured repo")

    lines = body.splitlines()
    i, prev_marker = 0, None
    while i < len(lines):
        ln = lines[i]
        mk = SRC_MARK.search(ln)
        if mk:
            prev_marker = ("src", mk.groups(), i)
        elif ILLUS_MARK.search(ln):
            prev_marker = ("illus", None, i)
        f = FENCE.match(ln)
        if f:
            fence = f.group(2)
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith(fence[:3]):
                j += 1
            block = lines[i + 1 : j]
            where = f"line {body_line + i}"
            lang = f.group(3).strip()
            if prev_marker and prev_marker[2] >= i - 2:
                if prev_marker[0] == "illus":
                    rep["illustrative"] += 1
                else:
                    repo, rel, a, b = prev_marker[1]
                    a, b = int(a), int(b or a)
                    rep["snippets"] += 1
                    if repo not in repos.cfg:
                        err(f"{where}: src repo {repo!r} not in kb.yaml")
                    else:
                        src = repos.lines(repo, rel)
                        if src is None:
                            err(f"{where}: {repo}:{rel} not at rev {repos.cfg[repo]['rev'][:10]}")
                        elif b > len(src) or a < 1 or a > b:
                            err(f"{where}: {rel}#L{a}-L{b} outside 1..{len(src)}")
                        elif not snippet_matches(block, src[a - 1 : b]):
                            err(f"{where}: snippet is not verbatim from {repo}:{rel}#L{a}-L{b}")
            elif (lang.split() or [""])[0] not in UNMARKED_OK:
                err(f"{where}: code block without <!-- src: ... --> or <!-- illustrative -->"
                    f" (only {sorted(UNMARKED_OK)} blocks may go unmarked)")
            prev_marker = None
            i = j + 1
            continue
        i += 1

    for _, target in MD_LINK.findall(body):
        if target.startswith(("http://", "https://")):
            pl = repos.permalink(target)
            if pl is None:
                continue
            repo, rel, a, b = pl
            rep["permalinks"] += 1
            if rel.startswith("!rev"):
                err(f"permalink {target}: rev {rel[5:]} is not the pinned {repos.cfg[repo]['rev'][:10]}")
            elif not rel:
                warn(f"permalink {target}: not a blob/tree link")
            else:
                src = repos.lines(repo, rel)
                if src is None:
                    err(f"permalink {target}: {rel} not in {repo} at pinned rev")
                elif a and (b > len(src) or a > b):
                    err(f"permalink {target}: lines {a}-{b} outside 1..{len(src)}")
        elif not target.startswith(("#", "mailto:", "doi:")):
            t = (path.parent / target.split("#")[0]).resolve()
            if target.split("#")[0] and not t.exists():
                err(f"link {target}: no such file")
    pats = [re.compile(p) for p in cfg.get("symbols", {}).get("patterns", [])]
    srepos = cfg.get("symbols", {}).get("repos") or list(repos.cfg)
    seen = set()
    for span in CODE_SPAN.findall(body):
        name = span.split("(")[0].strip()
        if name in seen or not any(p.fullmatch(name) for p in pats):
            continue
        seen.add(name)
        if not any(repos.has_symbol(r, name) for r in srepos):
            err(f"symbol `{name}` not found in {', '.join(srepos)}")
    if rep["illustrative"] and not rep["snippets"]:
        warn("only illustrative code; consider quoting the source")
    return rep


def pages(kb: Path) -> list[Path]:
    return sorted(p for p in kb.rglob("*.md")
                  if p.name != "INDEX.md" and not p.name.startswith("_") and ".git" not in p.parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kb", type=Path)
    ap.add_argument("--json", type=Path, help="write the full report here")
    ap.add_argument("--strict", action="store_true", help="warnings fail too")
    ap.add_argument("--show-cited", metavar="PAGE", help="print the lines behind every permalink of "
                    "this page (id or file name) for review, then exit")
    args = ap.parse_args(argv)
    kb = args.kb.resolve()
    cfg = yaml.safe_load((kb / "kb.yaml").read_text()) or {}
    repos = Repos(cfg.get("repos", {}), kb)
    for name in repos.cfg:
        if not (repos.path(name) / ".git").exists() and not repos.path(name).joinpath("HEAD").exists():
            print(f"warning: repo {name} not checked out at {repos.path(name)}", file=sys.stderr)
    ps = pages(kb)
    if args.show_cited:
        page = next((p for p in ps if p.stem == Path(args.show_cited).stem), None)
        if page is None:
            sys.exit(f"no page {args.show_cited}")
        for text, target in MD_LINK.findall(page.read_text()):
            pl = repos.permalink(target) if target.startswith("http") else None
            if not pl or not pl[1] or pl[1].startswith("!"):
                continue
            repo, rel, a, b = pl
            src = repos.lines(repo, rel) or []
            print(f"== [{text}] {repo}:{rel}#L{a}-L{b}")
            if a:
                rng = range(a, min(b, len(src)) + 1)
                show = list(rng) if len(rng) <= 12 else list(rng)[:6] + [None] + list(rng)[-5:]
                for n in show:
                    print("   ..." if n is None else f"{n:6d}  {src[n - 1]}")
        return 0
    ids = {p.stem for p in ps}
    dup = {p.stem for p in ps if sum(q.stem == p.stem for q in ps) > 1}
    reports = [check_page(p, kb, cfg, repos, ids) for p in ps]
    nerr = sum(len(r["errors"]) for r in reports) + len(dup)
    nwarn = sum(len(r["warnings"]) for r in reports)
    for r in reports:
        for e in r["errors"]:
            print(f"ERROR {r['page']}: {e}")
        for w in r["warnings"]:
            print(f"warn  {r['page']}: {w}")
    for d in sorted(dup):
        print(f"ERROR duplicate page id {d}")
    print(f"{len(ps)} pages: {nerr} errors, {nwarn} warnings; "
          f"{sum(r['snippets'] for r in reports)} verified snippets, "
          f"{sum(r['illustrative'] for r in reports)} illustrative, "
          f"{sum(r['permalinks'] for r in reports)} permalinks")
    if args.json:
        args.json.write_text(json.dumps(reports, indent=1))
    return 1 if nerr or (args.strict and nwarn) else 0


if __name__ == "__main__":
    sys.exit(main())
