"""SQLite knowledge store: chunks with FTS5 (BM25), optional vectors, and exact facts.

SQLite keeps the first version to a single file you can copy to any node. The
interface is small enough to swap for Postgres + pgvector later.
"""

from __future__ import annotations

import json
import re
import sqlite3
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
    domain TEXT, kind TEXT, source TEXT, key TEXT, key_lower TEXT, path TEXT, line INT,
    url TEXT, doc_url TEXT, version TEXT, data TEXT, extra_keys TEXT,
    PRIMARY KEY (domain, kind, source, key, path, line)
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

# BM25 column weights: title, path, text.
_BM25 = "bm25(chunks_fts, 5.0, 2.0, 1.0)"

# Fact kinds that also get a searchable text chunk (titled "<kind> <key>").
FACT_CHUNK_KINDS = ("imoab_function", "tool", "driver_pair")

_CAMEL = re.compile(r"[A-Z][a-z0-9]+[A-Z]\w*")
_MB_TOOL = re.compile(r"mb[a-z]+")
_FACT_COLS = "kind, key, path, line, url, doc_url, source, data"


def fts_query(q: str) -> str:
    """Turn free text into an FTS5 OR-query. Identifiers such as
    iMOAB_GetMeshInfo also contribute an exact phrase so they rank first."""
    terms, phrases = [], []
    for raw in re.findall(r"[A-Za-z0-9][A-Za-z0-9_%.\-]*", q):
        parts = [p.lower() for p in re.findall(r"[A-Za-z0-9]+", raw)]
        if len(parts) > 1:
            phrases.append('"' + " ".join(parts) + '"')
        for p in parts:
            if p not in _STOP and len(p) > 1 and p not in terms:
                terms.append(p)
    # Prefix-match longer terms so "imoab_get" also finds "iMOAB_GetMeshInfo".
    items = phrases + [f'"{t}"*' if len(t) >= 4 else f'"{t}"' for t in terms]
    return " OR ".join(items)


def identifiers(q: str) -> list[str]:
    """Tokens that look like exact names: iMOAB functions, classes, tools, routines."""
    out = []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_%.\-]*[A-Za-z0-9]", q):
        if ("_" in tok or "-" in tok or any(ch.isdigit() for ch in tok)
                or (tok.isupper() and len(tok) >= 4)
                or _CAMEL.fullmatch(tok) or _MB_TOOL.fullmatch(tok)):
            out.append(tok)
    return out


def _alias_pattern(key: str) -> str:
    """LIKE pattern (ESCAPE '!') matching key as one whole entry of a JSON list of lowercase strings."""
    needle = json.dumps(key.lower())
    for ch in "!%_":
        needle = needle.replace(ch, "!" + ch)
    return f"%{needle}%"


def _fact(row) -> dict:
    d = dict(zip(("kind", "key", "path", "line", "url", "doc_url", "source", "data"), row))
    d["doc_url"] = d["doc_url"] or None
    d["data"] = json.loads(d["data"])
    return d


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(facts)")]
        if cols and "doc_url" not in cols:
            self.db.close()
            raise RuntimeError("index schema is out of date; re-run kb ingest with a fresh --db")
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

    def forget_source(self, domain: str, source: str) -> None:
        self.db.execute("DELETE FROM sources WHERE domain=? AND source=?", (domain, source))

    def clear_facts(self, domain: str) -> None:
        self.db.execute("DELETE FROM facts WHERE domain=?", (domain,))

    def add_facts(self, domain: str, facts, versions: dict[str, str]) -> None:
        """versions maps a fact's source to the version string recorded with it."""
        self.db.executemany(
            "INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(domain, f.kind, f.source, f.key, f.key.lower(), f.path, f.line, f.url, f.doc_url,
              versions.get(f.source, ""), json.dumps(f.data), json.dumps([k.lower() for k in f.extra_keys]))
             for f in facts])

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
    @staticmethod
    def _hit(r, score: float) -> dict:
        return {"id": r[0], "source": r[2], "kind": r[3], "path": r[4], "title": r[5], "text": r[6],
                "start_line": r[7], "end_line": r[8], "url": r[9],
                "doc_url": json.loads(r[12] or "{}").get("doc_url") or None,
                "version": r[10], "score": score}

    @staticmethod
    def _filters(domain, source, kind, acl_groups, alias="c"):
        where, args = [f"{alias}.domain=?"], [domain]
        if source:
            # a source's extracted facts are indexed under "<source>:facts"
            where.append(f"{alias}.source IN (?, ?)")
            args += [source, f"{source}:facts"]
        if kind:
            where.append(f"{alias}.kind=?")
            args.append(kind)
        if acl_groups is not None:
            # ACL filter is applied before ranking, never after.
            where.append(f"{alias}.acl_group IN ({','.join('?' * len(acl_groups))})")
            args.extend(acl_groups)
        return where, args

    def search_bm25(self, domain, query, k=20, source=None, kind=None, acl_groups=None, kinds=None):
        q = fts_query(query)
        if not q:
            return []
        where, args = self._filters(domain, source, kind, acl_groups)
        if kinds:
            where.append(f"c.kind IN ({','.join('?' * len(kinds))})")
            args.extend(kinds)
        sql = (f"SELECT c.*, {_BM25} AS s FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.chunk_id "
               f"WHERE chunks_fts MATCH ? AND {' AND '.join(where)} ORDER BY s LIMIT ?")
        return [self._hit(r, -r[-1]) for r in self.db.execute(sql, [q, *args, k])]

    def search_vector(self, domain, qvec: np.ndarray, k=20, source=None, kind=None, acl_groups=None):
        where, args = self._filters(domain, source, kind, acl_groups)
        rows = self.db.execute(
            "SELECT c.*, v.vec FROM vectors v JOIN chunks c ON c.id = v.chunk_id WHERE " + " AND ".join(where),
            args).fetchall()
        if not rows:
            return []
        mat = np.vstack([np.frombuffer(r[-1], dtype=np.float32) for r in rows])
        scores = mat @ qvec.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [self._hit(rows[i], float(scores[i])) for i in top]

    def search_facts(self, domain, query, source=None, acl_groups=None) -> list[dict]:
        """Fact chunks whose key (or alias) exactly matches an identifier in the query."""
        hits, seen = [], set()
        where, args = self._filters(domain, source, "fact", acl_groups)
        sql = ("SELECT c.* FROM facts f JOIN chunks c ON c.domain = f.domain AND c.source = f.source || ':facts' "
               "AND c.path = f.path AND c.start_line = f.line AND c.title = f.kind || ' ' || f.key "
               "WHERE (f.key_lower = ? OR f.extra_keys LIKE ? ESCAPE '!') AND " + " AND ".join(where)
               + " ORDER BY f.kind, f.source, f.key")
        for tok in identifiers(query):
            for r in self.db.execute(sql, [tok.lower(), _alias_pattern(tok), *args]):
                if r[0] not in seen:
                    seen.add(r[0])
                    hits.append(self._hit(r, 1.0))
        return hits

    def search(self, domain: str, query: str, k: int = 8, embedder=None, rrf_k: int = 60,
               source: str | None = None, kind: str | None = None,
               acl_groups: list[str] | None = None) -> list[dict]:
        """Hybrid search fused by reciprocal rank over several lanes:
        exact identifier facts, BM25 over prose (docs/papers), BM25 over everything,
        and dense vectors when an embedder is configured."""
        n = max(40, k)
        filters = {"source": source, "kind": kind, "acl_groups": acl_groups}
        lists = [self.search_bm25(domain, query, k=n, **filters)]
        if not kind:
            lists.append(self.search_bm25(domain, query, k=n, kinds=["doc", "paper"], **filters))
            lists.append(self.search_facts(domain, query, source, acl_groups))
        if embedder is not None:
            qv = embedder.embed([query])[0]
            lists.append(self.search_vector(domain, qv, k=n, **filters))
        fused: dict[str, tuple[float, dict]] = {}
        for hits in lists:
            for rank, h in enumerate(hits):
                s, _ = fused.get(h["id"], (0.0, h))
                fused[h["id"]] = (s + 1.0 / (rrf_k + rank + 1), h)
        ranked = sorted(fused.values(), key=lambda t: -t[0])[:k]
        return [{**h, "score": s} for s, h in ranked]

    def _fact_where(self, domain, kind, key, source):
        where = "domain=? AND kind=? AND (key_lower=? OR extra_keys LIKE ? ESCAPE '!')"
        args = [domain, kind, key.lower(), _alias_pattern(key)]
        if source:
            where += " AND source=?"
            args.append(source)
        return where, args

    def lookup(self, domain: str, kind: str, key: str, limit: int = 50, source: str | None = None) -> list[dict]:
        """Every fact whose key or alias equals key, case-insensitively."""
        where, args = self._fact_where(domain, kind, key, source)
        rows = self.db.execute(
            f"SELECT {_FACT_COLS} FROM facts WHERE {where} ORDER BY source, path, line LIMIT ?", [*args, limit])
        return [_fact(r) for r in rows]

    def count_facts(self, domain: str, kind: str, key: str) -> dict[str, int]:
        """Number of matching facts per source."""
        where, args = self._fact_where(domain, kind, key, None)
        return dict(self.db.execute(
            f"SELECT source, count(*) FROM facts WHERE {where} GROUP BY source ORDER BY source", args).fetchall())

    def list_facts(self, domain: str, kind: str, source: str | None = None) -> list[dict]:
        sql, args = f"SELECT {_FACT_COLS} FROM facts WHERE domain=? AND kind=?", [domain, kind]
        if source:
            sql += " AND source=?"
            args.append(source)
        return [_fact(r) for r in self.db.execute(sql + " ORDER BY key_lower, source, path, line", args)]

    def stats(self) -> dict:
        return {
            "chunks": self.db.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "vectors": self.db.execute("SELECT count(*) FROM vectors").fetchone()[0],
            "facts": dict(self.db.execute("SELECT kind, count(*) FROM facts GROUP BY kind").fetchall()),
            "sources": [dict(zip(("domain", "source", "version", "chunks", "ingested_at"), r))
                        for r in self.db.execute("SELECT * FROM sources")],
        }
