"""SQLite knowledge store: chunks with FTS5 (BM25), optional vectors, and exact facts.

SQLite keeps the first version to a single file you can copy to any node. The
interface is small enough to swap for Postgres + pgvector later.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, domain TEXT, source TEXT, kind TEXT, path TEXT, title TEXT,
    text TEXT, start_line INT, end_line INT, url TEXT, version TEXT, acl_group TEXT,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS chunks_src ON chunks(domain, source);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title, path, text, chunk_id UNINDEXED, tokenize = 'unicode61'
);
CREATE TABLE IF NOT EXISTS vectors (chunk_id TEXT PRIMARY KEY, vec BLOB);
CREATE TABLE IF NOT EXISTS facts (
    domain TEXT, kind TEXT, key TEXT, key_lower TEXT, path TEXT, line INT, url TEXT,
    version TEXT, data TEXT, extra_keys TEXT,
    PRIMARY KEY (domain, kind, key, path, line)
);
CREATE INDEX IF NOT EXISTS facts_key ON facts(kind, key_lower);
CREATE TABLE IF NOT EXISTS sources (
    domain TEXT, source TEXT, version TEXT, n_chunks INT, ingested_at TEXT,
    PRIMARY KEY (domain, source)
);
"""

_STOP = set(
    "a an and are as at be by can do does for from how i in is it my of on or "
    "the to use what when where which who why with you your".split()
)

_CODE_INTENT = re.compile(
    r"\b(function|subroutine|routine|method|class|module|implement\w*|defined?|"
    r"source code|code|call(?:s|ed)?|signature|variable)\b", re.IGNORECASE)

# BM25 column weights: title, path, text.
_BM25 = "bm25(chunks_fts, 5.0, 2.0, 1.0)"


# Prose kinds get their own BM25 lane so code does not crowd them out.
PROSE_KINDS = ["doc", "paper", "wiki"]


def _same_passage(c: Chunk) -> str:
    """One passage indexed under two domains (e.g. a MOAB wiki page in both the
    e3sm and moab bundles) is one search result."""
    # The title separates pieces of one paper page, which share url, path and lines.
    return f"{c.url}|{c.path}|{c.start_line}|{c.end_line}|{c.title}" if c.url else c.id


@dataclass
class Hit:
    chunk: Chunk
    score: float


def fts_query(q: str) -> str:
    """Turn free text into an FTS5 OR-query. Identifiers such as
    ne30pg2_r05_IcoswISC30E3r5 also contribute an exact phrase so they rank first."""
    terms, phrases = [], []
    for raw in re.findall(r"[A-Za-z0-9][A-Za-z0-9_%.\-]*", q):
        parts = [p.lower() for p in re.findall(r"[A-Za-z0-9]+", raw)]
        if len(parts) > 1:
            phrases.append('"' + " ".join(parts) + '"')
        for p in parts:
            if p not in _STOP and len(p) > 1 and p not in terms:
                terms.append(p)
    # Prefix-match longer terms so "fincl" also finds "finclX" / "fincl2".
    items = phrases + [f'"{t}"*' if len(t) >= 4 else f'"{t}"' for t in terms]
    return " OR ".join(items)


def identifiers(q: str) -> list[str]:
    """Tokens that look like exact E3SM names: compsets, grids, machines, namelist vars."""
    out = []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_%.\-]*[A-Za-z0-9]", q):
        if ("_" in tok or "-" in tok or any(ch.isdigit() for ch in tok)
                or (tok.isupper() and len(tok) >= 4)):
            out.append(tok)
    return out


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.executescript(SCHEMA)

    # ---- writing -------------------------------------------------------
    def clear_source(self, domain: str, source: str) -> None:
        ids = [r[0] for r in self.db.execute(
            "SELECT id FROM chunks WHERE domain=? AND source=?", (domain, source))]
        self.db.executemany("DELETE FROM chunks_fts WHERE chunk_id=?", [(i,) for i in ids])
        self.db.executemany("DELETE FROM vectors WHERE chunk_id=?", [(i,) for i in ids])
        self.db.execute("DELETE FROM chunks WHERE domain=? AND source=?", (domain, source))

    def add_chunks(self, chunks: list[Chunk]) -> int:
        rows, fts = [], []
        seen = set()
        for c in chunks:
            if c.id in seen:
                continue
            seen.add(c.id)
            rows.append((c.id, c.domain, c.source, c.kind, c.path, c.title, c.text,
                         c.start_line, c.end_line, c.url, c.version, c.acl_group,
                         json.dumps(c.meta)))
            fts.append((c.title, c.path, c.text, c.id))
        self.db.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        self.db.executemany("INSERT INTO chunks_fts(title, path, text, chunk_id) VALUES (?,?,?,?)", fts)
        return len(rows)

    def record_source(self, domain: str, source: str, version: str, n: int) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,datetime('now'))",
            (domain, source, version, n))

    def clear_facts(self, domain: str) -> None:
        self.db.execute("DELETE FROM facts WHERE domain=?", (domain,))

    def add_facts(self, domain: str, facts, version: str) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(domain, f.kind, f.key, f.key.lower(), f.path, f.line, f.url, version,
              json.dumps(f.data), json.dumps(f.extra_keys)) for f in facts])

    def add_vectors(self, ids: list[str], vecs: np.ndarray) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO vectors VALUES (?,?)",
            [(i, v.astype(np.float32).tobytes()) for i, v in zip(ids, vecs)])

    def chunks_without_vectors(self, domain: str | None = None) -> list[tuple[str, str]]:
        sql = ("SELECT c.id, c.title || '\n' || c.text FROM chunks c "
               "LEFT JOIN vectors v ON v.chunk_id = c.id WHERE v.chunk_id IS NULL")
        args: tuple = ()
        if domain:
            sql += " AND c.domain=?"
            args = (domain,)
        return list(self.db.execute(sql, args))

    def commit(self) -> None:
        self.db.commit()

    # ---- reading -------------------------------------------------------
    def _row_to_chunk(self, r) -> Chunk:
        return Chunk(domain=r[1], source=r[2], kind=r[3], path=r[4], title=r[5], text=r[6],
                     start_line=r[7], end_line=r[8], url=r[9], version=r[10],
                     acl_group=r[11], meta=json.loads(r[12] or "{}"))

    @staticmethod
    def _filters(domain, source, kind, acl_groups, alias="c"):
        where, args = [], []
        for col, val in (("domain", domain), ("source", source), ("kind", kind)):
            if val:
                where.append(f"{alias}.{col}=?")
                args.append(val)
        if acl_groups is not None:
            # ACL filter is applied before ranking, never after.
            where.append(f"{alias}.acl_group IN ({','.join('?' * len(acl_groups))})")
            args.extend(acl_groups)
        return where, args

    def component_prefixes(self) -> dict[str, str]:
        """Map component names (eam, elm, mpas-ocean, ...) to their path prefix."""
        if not hasattr(self, "_components"):
            rows = self.db.execute(
                "SELECT DISTINCT substr(path, 1, instr(substr(path, 12), '/') + 11) FROM chunks "
                "WHERE path LIKE 'components/%/%'").fetchall()
            self._components = {r[0][11:-1].lower(): r[0] for r in rows if r[0]}
        return self._components

    def search_bm25(self, query, k=20, domain=None, source=None, kind=None, acl_groups=None,
                    kinds=None, path_prefix=None):
        q = fts_query(query)
        if not q:
            return []
        where, args = self._filters(domain, source, kind, acl_groups)
        if kinds:
            where.append(f"c.kind IN ({','.join('?' * len(kinds))})")
            args.extend(kinds)
        if path_prefix:
            where.append("c.path LIKE ?")
            args.append(path_prefix + "%")
        sql = (f"SELECT c.*, {_BM25} AS s FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.chunk_id "
               f"WHERE chunks_fts MATCH ? {''.join(' AND ' + w for w in where)} ORDER BY s LIMIT ?")
        rows = self.db.execute(sql, [q, *args, k]).fetchall()
        return [Hit(self._row_to_chunk(r), -r[-1]) for r in rows]

    def search_vector(self, qvec: np.ndarray, k=20, domain=None, source=None, kind=None, acl_groups=None):
        where, args = self._filters(domain, source, kind, acl_groups)
        sql = ("SELECT c.*, v.vec FROM vectors v JOIN chunks c ON c.id = v.chunk_id"
               + (" WHERE " + " AND ".join(where) if where else ""))
        rows = self.db.execute(sql, args).fetchall()
        if not rows:
            return []
        mat = np.vstack([np.frombuffer(r[-1], dtype=np.float32) for r in rows])
        scores = mat @ qvec.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [Hit(self._row_to_chunk(rows[i][:-1]), float(scores[i])) for i in top]

    def search_facts(self, query, domain=None, acl_groups=None) -> list[Hit]:
        """Fact chunks whose key exactly matches an identifier in the query."""
        hits = []
        cands = identifiers(query)
        # "mbtempest --order" style tool options: pair each word with each --flag.
        flags = re.findall(r"(?<![\w-])--?([A-Za-z][\w-]*)", query)
        words = re.findall(r"[A-Za-z][\w.]*", query)
        cands += [f"{w} --{f}" for f in flags for w in words]
        for tok in cands:
            rows = self.db.execute(
                "SELECT path, line, kind FROM facts WHERE key_lower=?"
                + (" AND domain=?" if domain else ""),
                (tok.lower(), domain) if domain else (tok.lower(),)).fetchall()
            for path, line, kind in rows:
                where, args = self._filters(domain, None, "fact", acl_groups)
                where += ["c.path=?", "c.start_line=?"]
                for r in self.db.execute("SELECT c.* FROM chunks c WHERE " + " AND ".join(where),
                                         [*args, path, line]):
                    hits.append(Hit(self._row_to_chunk(r), 1.0))
        return hits

    def search(self, query, k=8, embedder=None, rrf_k=60, **filters) -> list[Hit]:
        """Hybrid search fused by reciprocal rank over several lanes:
        exact identifier facts, BM25 over prose (docs/papers), BM25 over everything,
        and dense vectors when an embedder is configured."""
        n = max(40, k)
        lists = [self.search_bm25(query, k=n, **filters)]
        if not filters.get("kind"):
            lists.append(self.search_bm25(query, k=n, kinds=PROSE_KINDS, **filters))
            if _CODE_INTENT.search(query):
                # "which function implements ...", "where is X defined": give code its own
                # lane, as prose gets one, so source files are not drowned out by docs.
                lists.append(self.search_bm25(query, k=n, kinds=["code"], **filters))
            facts = self.search_facts(query, filters.get("domain"), filters.get("acl_groups"))
            if facts:
                lists.append(facts)
            # A named component ("in EAM", "for MPAS-Ocean") gets its own lane.
            words = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]+", query)}
            for comp, prefix in self.component_prefixes().items():
                if comp in words:
                    lists.append(self.search_bm25(query, k=n, path_prefix=prefix,
                                                      kinds=PROSE_KINDS, **filters))
        if embedder is not None:
            qv = embedder.embed([query])[0]
            lists.append(self.search_vector(qv, k=max(40, k), **filters))
        fused: dict[str, tuple[float, Chunk]] = {}
        for hits in lists:
            for rank, h in enumerate(hits):
                key = _same_passage(h.chunk)
                s, c = fused.get(key, (0.0, h.chunk))
                fused[key] = (s + 1.0 / (rrf_k + rank + 1), c)
        ranked = sorted(fused.values(), key=lambda t: -t[0])[:k]
        return [Hit(c, s) for s, c in ranked]

    def lookup(self, kind: str, key: str, domain: str | None = None, limit: int = 10) -> list[dict]:
        """Exact (case-insensitive) match on key, then prefix/substring fallback."""
        base = "SELECT kind, key, path, line, url, version, data, domain FROM facts WHERE kind=?"
        args: list = [kind]
        if domain:
            base += " AND domain=?"
            args.append(domain)
        rows = self.db.execute(base + " AND key_lower=?", [*args, key.lower()]).fetchall()
        if not rows:  # alternate keys: compset long name, option short/long name
            rows = self.db.execute(base + " AND lower(extra_keys) LIKE ?",
                                   [*args, f'%"{key.lower()}"%']).fetchall()
        if not rows:
            rows = self.db.execute(base + " AND key_lower LIKE ? ORDER BY length(key) LIMIT ?",
                                   [*args, f"%{key.lower()}%", limit]).fetchall()
        return [{"kind": r[0], "key": r[1], "path": r[2], "line": r[3], "url": r[4],
                 "version": r[5], "data": json.loads(r[6]), "domain": r[7],
                 "cite": f"{r[7]}: {r[2]} L{r[3]}" + (f" @ {r[5]}" if r[5] else "")} for r in rows]

    def stats(self) -> dict:
        return {
            "chunks": self.db.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "vectors": self.db.execute("SELECT count(*) FROM vectors").fetchone()[0],
            "facts": dict(self.db.execute("SELECT kind, count(*) FROM facts GROUP BY kind").fetchall()),
            "sources": [dict(zip(("domain", "source", "version", "chunks", "ingested_at"), r))
                        for r in self.db.execute("SELECT * FROM sources")],
        }
