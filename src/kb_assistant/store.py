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

_FTS_TABLE_SQL_CANDIDATES = [
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, path, text, chunk_id UNINDEXED, tokenize = 'porter unicode61 \"remove_diacritics 2\"')",
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, path, text, chunk_id UNINDEXED, tokenize = 'porter unicode61')",
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, path, text, chunk_id UNINDEXED, tokenize = 'unicode61')",
]

BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, domain TEXT, source TEXT, kind TEXT, path TEXT, title TEXT,
    text TEXT, start_line INT, end_line INT, url TEXT, version TEXT, acl_group TEXT,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS chunks_src ON chunks(domain, source);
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

SCHEMA = BASE_SCHEMA + _FTS_TABLE_SQL_CANDIDATES[1] + ";"  # default for reference; actual creation tries candidates

_STOP = set(
    "a an and are as at be by can do does for from how i in is it my of on or "
    "the to use what when where which who why with you your".split()
)

_CODE_INTENT = re.compile(
    r"\b(function|subroutine|routine|method|class|module|implement\w*|defined?|"
    r"source code|code|call(?:s|ed)?|signature|variable)\b", re.IGNORECASE)

# BM25 column weights: title, path, text — path boosted for config/XML precision.
_BM25 = "bm25(chunks_fts, 5.0, 3.0, 1.0)"

# Lightweight synonym expansion for E3SM/MOAB jargon.
_SYNONYMS: dict[str, list[str]] = {
    "pm-cpu": ["perlmutter cpu", "pm cpu", "nersc perlmutter"],
    "pm-gpu": ["perlmutter gpu"],
    "chrysalis": ["anl chrysalis", "argonne chrysalis"],
    "frontier": ["olcf frontier"],
    "polaris": ["alcf polaris"],
    "eam": ["atmosphere", "elm atmosphere model"],
    "elm": ["land model", "clm"],
    "mpas-ocean": ["mpas-o", "ocean model"],
    "compset": ["component set"],
    "namelist": ["nml", "namelist_definition"],
}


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


def expand_synonyms(q: str) -> list[str]:
    """Return extra query variants from synonym map (lowercased)."""
    ql = q.lower()
    extras: list[str] = []
    for key, syns in _SYNONYMS.items():
        if key in ql or any(s in ql for s in syns):
            # add the canonical form and its synonyms as additional OR terms
            extras.append(key)
            extras.extend(syns)
    # dedupe preserve order
    seen: set[str] = set()
    out: list[str] = []
    for e in extras:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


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
    # Synonyms as additional OR terms (never as AND)
    syn_extra = []
    for syn in expand_synonyms(q):
        for tok in re.findall(r"[A-Za-z0-9]+", syn.lower()):
            if tok not in _STOP and len(tok) > 1 and tok not in terms and f'"{tok}"' not in items and f'"{tok}"*' not in items:
                syn_extra.append(f'"{tok}"*' if len(tok) >= 4 else f'"{tok}"')
    if syn_extra:
        items += syn_extra
    if not items:
        return ""
    # Optional precision mode: if KB_FTS_AND=1, use AND for >=4 terms
    import os
    if os.environ.get("KB_FTS_AND") == "1" and len(items) >= 4 and not phrases:
        return " AND ".join(items)
    if os.environ.get("KB_FTS_AND") == "1" and len(items) >= 5 and phrases:
        return "(" + " AND ".join(items[len(phrases):]) + ") OR " + " OR ".join(phrases)
    return " OR ".join(items)


def identifiers(q: str) -> list[str]:
    """Tokens that look like exact E3SM names: compsets, grids, machines, namelist vars."""
    out = []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_%.\-]*[A-Za-z0-9]", q):
        if ("_" in tok or "-" in tok or any(ch.isdigit() for ch in tok)
                or (tok.isupper() and len(tok) >= 4)):
            out.append(tok)
    return out


def _fts_escape(q: str) -> str:
    """Basic sanitization: FTS5 special chars already handled by quoted terms,
    but guard against unbalanced quotes."""
    return q.replace("'", "''")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        # Performance pragmas for bulk ingest/search
        try:
            self.db.execute("PRAGMA journal_mode=WAL;")
            self.db.execute("PRAGMA synchronous=NORMAL;")
        except Exception:
            pass
        self.db.executescript(BASE_SCHEMA)
        # Create FTS5 table with best available tokenizer (porter -> unicode61 fallback)
        existing = self.db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_fts'").fetchone()
        if not existing:
            for cand in _FTS_TABLE_SQL_CANDIDATES:
                try:
                    self.db.execute(cand)
                    break
                except sqlite3.OperationalError:
                    continue
            else:
                raise RuntimeError("FTS5 not available in this SQLite build")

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
        if not rows:
            return 0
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
            try:
                rows = self.db.execute(
                    "SELECT DISTINCT path FROM chunks WHERE path LIKE 'components/%/%'").fetchall()
                comps: dict[str, str] = {}
                for (p,) in rows:
                    parts = p.split("/")
                    if len(parts) >= 2:
                        comp = parts[1].lower()
                        prefix = f"components/{parts[1]}/"
                        if comp not in comps:
                            comps[comp] = prefix
                self._components = comps
            except Exception:
                self._components = {}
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
        try:
            rows = self.db.execute(sql, [q, *args, k]).fetchall()
        except sqlite3.OperationalError:
            # FTS5 syntax error - fallback to simple OR without prefix wildcards
            fallback_q = " OR ".join(re.findall(r'"[^"]+"', q))
            if not fallback_q:
                return []
            rows = self.db.execute(sql, [fallback_q, *args, k]).fetchall()
        return [Hit(self._row_to_chunk(r), -r[-1]) for r in rows]

    def search_vector(self, qvec: np.ndarray, k=20, domain=None, source=None, kind=None, acl_groups=None):
        where, args = self._filters(domain, source, kind, acl_groups)
        sql = ("SELECT c.*, v.vec FROM vectors v JOIN chunks c ON c.id = v.chunk_id"
               + (" WHERE " + " AND ".join(where) if where else ""))
        rows = self.db.execute(sql, args).fetchall()
        if not rows:
            return []
        try:
            dim = len(np.frombuffer(rows[0][-1], dtype=np.float32))
            if qvec.shape[0] != dim:
                return []
            mat = np.vstack([np.frombuffer(r[-1], dtype=np.float32) for r in rows])
            scores = mat @ qvec.astype(np.float32)
            # Efficient top-k without full sort for large N
            if len(scores) > k * 4:
                part = np.argpartition(-scores, k)[:k]
                top = part[np.argsort(-scores[part])]
            else:
                top = np.argsort(-scores)[:k]
            return [Hit(self._row_to_chunk(rows[i][:-1]), float(scores[i])) for i in top]
        except Exception:
            return []

    def search_facts(self, query, domain=None, acl_groups=None) -> list[Hit]:
        """Fact chunks whose key exactly matches an identifier in the query."""
        hits = []
        cands = identifiers(query)
        # "mbtempest --order" style tool options: pair each word with each --flag.
        flags = re.findall(r"(?<![\w-])--?([A-Za-z][\w-]*)", query)
        words = re.findall(r"[A-Za-z][\w.]*", query)
        cands += [f"{w} --{f}" for f in flags for w in words]
        # Dedup candidates preserve order
        seen_cands: set[str] = set()
        uniq_cands: list[str] = []
        for tok in cands:
            if tok.lower() not in seen_cands:
                seen_cands.add(tok.lower())
                uniq_cands.append(tok)
        for tok in uniq_cands:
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

    def rerank(self, query: str, hits: list[Hit], k: int = 8) -> list[Hit]:
        """Optional cross-encoder reranking if model available; else pass-through sorted by score.
        Set KB_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 to enable.
        """
        if not hits:
            return hits
        import os
        model_name = os.environ.get("KB_RERANK_MODEL")
        if not model_name:
            return sorted(hits, key=lambda h: -h.score)[:k]
        try:
            from sentence_transformers import CrossEncoder
            ce = CrossEncoder(model_name)
            pairs = [(query, h.chunk.title + "\n" + h.chunk.text[:1500]) for h in hits]
            scores = ce.predict(pairs)
            ranked = sorted(zip(scores, hits), key=lambda t: -t[0])
            return [Hit(h.chunk, float(s)) for s, h in ranked[:k]]
        except Exception:
            return sorted(hits, key=lambda h: -h.score)[:k]

    def search(self, query, k=8, embedder=None, rrf_k=60, rerank: bool | None = None, **filters) -> list[Hit]:
        """Hybrid search fused by reciprocal rank over several lanes:
        exact identifier facts, BM25 over prose (docs/papers), BM25 over everything,
        and dense vectors when an embedder is configured. Optionally rerank top candidates."""
        import os
        n = max(50, k * 5)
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
            try:
                qv = embedder.embed([query])[0]
                lists.append(self.search_vector(qv, k=max(50, k * 5), **filters))
            except Exception:
                pass
        fused: dict[str, tuple[float, Chunk]] = {}
        for hits in lists:
            for rank, h in enumerate(hits):
                key = _same_passage(h.chunk)
                s, c = fused.get(key, (0.0, h.chunk))
                fused[key] = (s + 1.0 / (rrf_k + rank + 1), c)
        ranked = sorted(fused.values(), key=lambda t: -t[0])
        hits = [Hit(c, s) for s, c in ranked]
        do_rerank = rerank if rerank is not None else bool(os.environ.get("KB_RERANK_MODEL"))
        if do_rerank and hits:
            top_n = min(len(hits), max(20, k * 3))
            hits = self.rerank(query, hits[:top_n], k=k)
        return hits[:k]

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
