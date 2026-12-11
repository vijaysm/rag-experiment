"""Public E3SM Confluence pages -> passages for teacher-written RAFT data (round 3).

Only spaces that anonymous visitors can read may feed training: on 2026-12-11 that was DOC
(E3SM Documentation) and ET (E3SM Tutorials); ED, IPD and EIDMG need a login and stay
retrieval-only. Fetch without credentials, so a page that is not public cannot be fetched:

    env -u CONFLUENCE_EMAIL -u CONFLUENCE_API_TOKEN -u CONFLUENCE_PAT python - <<'EOF'
    from pathlib import Path
    from kb_assistant.config import SourceConfig
    from kb_assistant.ingest.confluence import fetch_confluence
    fetch_confluence(SourceConfig(name="e3sm-confluence-public", type="confluence",
        local_path=Path("$R3/confluence-public"), url="https://e3sm.atlassian.net/wiki",
        options={"spaces": ["DOC", "ET"]}))
    EOF

then

    python finetune/confluence_passages.py --pages $R3/confluence-public \\
        --out $R3/sft/confluence_passages.json --manifest data/teacher/confluence_manifest.jsonl

Each page is cut at headings into pieces of at most --max-chars (the size the serving prompt
shows whole); a piece is `C<page id>-<n>`. Pages, not pieces, are split into train and eval,
so held-out questions come from pages never seen in training. Every passage carries topic
tags from a fixed vocabulary (TAGS), used to pick pages for the teacher and to balance the
mixture. The manifest keeps ids, citations, tags and text hashes but not the text, like
data/teacher/passages_manifest.jsonl; `--from-manifest` rebuilds the same passages later.

The teacher (a strong model reading the passages) then writes JSONL items
{"id": "C932380820-2", "question", "answer", "evidence": "<verbatim>"} and
build_teacher_set.py assemble turns them into RAFT examples.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_assistant.ingest.confluence import read_page  # noqa: E402

PUBLIC_SPACES = ("DOC", "ET")
LICENSE = "e3sm-confluence-public"

# Pages with no lasting technical content: planning, agendas, drafts, environment package
# lists (long tables of version numbers), and pages marked internal by their own title.
SKIP_TITLE = re.compile(
    r"meeting notes|agenda|brainstorm|planning|\bdraft\b|do not edit|dry run|notes from tutorial|"
    r"packages in|walk-through|practicum|^old\b|deprecated", re.IGNORECASE)

# Fixed topic vocabulary: tag -> patterns (title or text, case-insensitive).
TAGS: dict[str, tuple[str, ...]] = {
    "remapping": (r"\bremap", r"regrid", r"\bmapping file", r"\bmap file", r"ncremap", r"tempestremap",
                  r"mbtempest", r"\besmf_regrid", r"bilin", r"conservative", r"\bweights?\b"),
    "moab": (r"\bmoab\b", r"\bimoab\b", r"mbtempest", r"driver-moab"),
    "coupler": (r"\bcoupler\b", r"\bcpl\b", r"driver-mct", r"driver-moab", r"\bmct\b", r"seq_map",
                r"\bcoupling\b"),
    "grids": (r"\bgrid", r"\bmesh\b", r"\bne\d+", r"\bpg2\b", r"\brrm\b", r"cubed.sphere", r"\bscrip\b",
              r"exodus", r"topograph"),
    "running": (r"create_newcase", r"case\.submit", r"xmlchange", r"\bcompset", r"pe layout",
                r"\bmachine", r"\bbatch\b", r"run e3sm", r"running e3sm"),
    "testing": (r"\btest", r"create_test", r"baseline", r"\bbfb\b"),
    "output": (r"\bhistory\b", r"\boutput\b", r"\bnetcdf\b", r"climo", r"ncclimo", r"\besgf\b", r"\bcmip"),
    "unified-env": (r"e3sm.unified", r"\bconda\b"),
    "process": (r"code review", r"pull request", r"\bbranch", r"\bversion name", r"feature freeze",
                r"integrator"),
    "model-version": (r"\bv[1-3](\.\d)?\b", r"e3sm v\d", r"description", r"new features"),
}
_TAG_RE = {t: re.compile("|".join(ps), re.IGNORECASE) for t, ps in TAGS.items()}


def tags_for(title: str, text: str) -> list[str]:
    hay = f"{title}\n{text}"
    return [t for t, rx in _TAG_RE.items() if rx.search(hay)]


def split_pieces(lines: list[str], max_chars: int = 2400) -> list[str]:
    """Cut a page at headings, then pack sections into pieces of at most max_chars; a
    section longer than that is cut at blank lines (and a paragraph longer still, at lines)."""
    sections, cur = [], []
    for ln in lines:
        if re.match(r"#{1,4} ", ln) and cur:
            sections.append(cur)
            cur = []
        cur.append(ln)
    if cur:
        sections.append(cur)

    def blocks(sec: list[str]) -> list[str]:
        text = "\n".join(sec).strip()
        if len(text) <= max_chars:
            return [text] if text else []
        out, buf = [], ""
        for para in re.split(r"\n\s*\n", text):
            parts = [para] if len(para) <= max_chars else _cut_lines(para, max_chars)
            for p in parts:
                if buf and len(buf) + 2 + len(p) > max_chars:
                    out.append(buf)
                    buf = p
                else:
                    buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            out.append(buf)
        return out

    pieces, buf = [], ""
    for sec in sections:
        for b in blocks(sec):
            if buf and len(buf) + 2 + len(b) > max_chars:
                pieces.append(buf)
                buf = b
            else:
                buf = f"{buf}\n\n{b}" if buf else b
    if buf:
        pieces.append(buf)
    return [p.strip() for p in pieces if p.strip()]


def _cut_lines(text: str, max_chars: int) -> list[str]:
    out, buf = [], ""
    for ln in text.splitlines():
        while len(ln) > max_chars:
            out.append(ln[:max_chars])
            ln = ln[max_chars:]
        if buf and len(buf) + 1 + len(ln) > max_chars:
            out.append(buf)
            buf = ln
        else:
            buf = f"{buf}\n{ln}" if buf else ln
    if buf:
        out.append(buf)
    return out


def is_eval(page_id: str, eval_pct: int) -> bool:
    return int(hashlib.sha1(page_id.encode()).hexdigest(), 16) % 100 < eval_pct


def build(pages_dir: Path, max_chars: int = 2400, min_chars: int = 300, eval_pct: int = 15,
          spaces: tuple[str, ...] = PUBLIC_SPACES) -> tuple[list[dict], dict]:
    passages, skipped = [], collections.Counter()
    for path in sorted(pages_dir.glob("*/*.md")):
        meta, lines, _ = read_page(path)
        if meta.get("space_key") not in spaces:
            skipped["space"] += 1
            continue
        title = meta.get("title", "")
        if SKIP_TITLE.search(title):
            skipped["title"] += 1
            continue
        body = "\n".join(lines).strip()
        if len(body) < min_chars:
            skipped["short"] += 1
            continue
        pid = str(meta["id"])
        split = "eval" if is_eval(pid, eval_pct) else "train"
        pieces = split_pieces(lines, max_chars)
        for n, piece in enumerate(pieces, 1):
            if len(piece) < min_chars // 2:
                skipped["short_piece"] += 1
                continue
            tag = "" if len(pieces) == 1 else f", piece {n}/{len(pieces)}"
            passages.append({
                "id": f"C{pid}-{n}", "group": f"confluence:{pid}", "kind": "confluence",
                "cite": f"{title} (E3SM Confluence {meta['space_key']}, v{meta.get('version')}{tag})",
                "url": meta.get("url", ""), "license": LICENSE, "split": split,
                "tags": tags_for(title, piece), "page_title": title, "space": meta["space_key"],
                "version": meta.get("version"), "last_modified": meta.get("last_modified", ""),
                "text": piece,
            })
    return passages, dict(skipped)


def manifest_rows(passages: list[dict]) -> list[dict]:
    keep = ("id", "group", "kind", "cite", "url", "license", "split", "tags", "page_title", "space",
            "version", "last_modified")
    return [{**{k: p[k] for k in keep}, "text_sha256": hashlib.sha256(p["text"].encode()).hexdigest()}
            for p in passages]


def from_manifest(pages_dir: Path, manifest: Path, max_chars: int = 2400) -> list[dict]:
    """Rebuild exactly the listed passages from a later fetch; raises on any changed text
    (the page was edited since: re-run the teacher on it, or fetch the recorded version)."""
    rows = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
    built = {p["id"]: p for p in build(pages_dir, max_chars, min_chars=0, eval_pct=0,
                                       spaces=tuple({r["space"] for r in rows}))[0]}
    out, changed = [], []
    for r in rows:
        p = built.get(r["id"])
        if p is None or hashlib.sha256(p["text"].encode()).hexdigest() != r["text_sha256"]:
            changed.append(r["id"])
            continue
        out.append({**{k: v for k, v in r.items() if k != "text_sha256"}, "text": p["text"]})
    if changed:
        raise SystemExit(f"{len(changed)} passages missing or edited since the manifest: {changed[:8]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pages", required=True, type=Path, help="folder written by fetch_confluence")
    ap.add_argument("--out", required=True, type=Path, help="passages JSON for build_teacher_set assemble")
    ap.add_argument("--manifest", type=Path, help="write (or with --from-manifest, read) this manifest")
    ap.add_argument("--from-manifest", action="store_true")
    ap.add_argument("--max-chars", type=int, default=2400)
    ap.add_argument("--eval-pct", type=int, default=15)
    args = ap.parse_args(argv)

    if args.from_manifest:
        passages = from_manifest(args.pages, args.manifest, args.max_chars)
        skipped = {}
    else:
        passages, skipped = build(args.pages, args.max_chars, eval_pct=args.eval_pct)
        if args.manifest:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text("".join(json.dumps(r) + "\n" for r in manifest_rows(passages)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({p["id"]: p for p in passages}, indent=0))
    pages = {p["group"] for p in passages}
    tags = collections.Counter(t for p in passages for t in p["tags"])
    print(f"{len(passages)} passages from {len(pages)} pages -> {args.out}; skipped {skipped}")
    print("split:", dict(collections.Counter(p["split"] for p in passages)))
    print("tags:", dict(tags.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
