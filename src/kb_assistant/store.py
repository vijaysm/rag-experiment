"""SQLite knowledge store: chunks with FTS5 (BM25), optional vectors, and exact facts.

SQLite keeps the first version to a single file you can copy to any node. The
interface is small enough to swap for Postgres + pgvector later.
"""

from __future__ import annotations

import hashlib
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
    meta TEXT, text_hash TEXT
);
CREATE INDEX IF NOT EXISTS chunks_src ON chunks(domain, source);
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

SCHEMA = BASE_SCHEMA + _FTS_TABLE_SQL_CANDIDATES[1] + ";"  # default for reference; actual creation tries candidates

# Schema version, kept in PRAGMA user_version. Indexes made before versioning read as 0.
#   1: facts carry source and doc_url (_migrate_facts)
#   2: chunks.text_hash, so incremental ingest can tell a changed chunk from an unchanged one
SCHEMA_VERSION = 2

_CHUNK_COLS = ("id, domain, source, kind, path, title, text, start_line, end_line, url, version, "
               "acl_group, meta, text_hash")


def content_hash(title: str, text: str) -> str:
    """Identity of what a chunk says (the text that is indexed and embedded)."""
    return hashlib.sha1(f"{title}\n{text}".encode()).hexdigest()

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


# Fact kinds of the extractors (facts.py) that also get a searchable text chunk
# (titled "<kind> <key>"); CIME facts (ingest/cime_xml.py) all get one.
FACT_CHUNK_KINDS = ("imoab_function", "tool", "driver_pair")

_CAMEL = re.compile(r"[A-Z][a-z0-9]+[A-Z]\w*")
_MB_TOOL = re.compile(r"mb[a-z]+")
_FACT_COLS = "kind, key, path, line, url, doc_url, source, data, version, domain"
_FACT_INSERT = ("INSERT OR REPLACE INTO facts (domain, kind, source, key, key_lower, path, line, url, doc_url, "
                "version, data, extra_keys) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)")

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


MAX_PER_DOC = 2  # default cap of chunks from one document in a result list; KB_MAX_PER_DOC overrides


def _doc_key(c: Chunk) -> str:
    """The document a chunk belongs to: one file of one source (a page, a source file, a PDF)."""
    return f"{c.source.removesuffix(':facts')}|{c.path}" if c.path else c.id


def cap_per_document(hits: list[Hit], cap: int) -> list[Hit]:
    """Keep the order but let at most `cap` chunks of one document into the leading results;
    the rest move behind every other document's chunks rather than being dropped, so a
    short result list is still filled. Facts and paper pages are not capped: a fact is its own
    record, and each PDF page is a separately cited passage (capping a paper at two pages
    lost papers_seed answers on its third and fourth pages). cap <= 0 turns this off."""
    if cap <= 0:
        return hits
    seen: dict[str, int] = {}
    head, tail = [], []
    for h in hits:
        if h.chunk.kind in ("fact", "paper"):
            head.append(h)
            continue
        key = _doc_key(h.chunk)
        seen[key] = seen.get(key, 0) + 1
        (head if seen[key] <= cap else tail).append(h)
    return head + tail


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
    """Tokens that look like exact names: E3SM compsets, grids, machines and namelist
    variables; iMOAB functions, classes, MOAB tools and routines."""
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
    d = dict(zip(("kind", "key", "path", "line", "url", "doc_url", "source", "data", "version", "domain"), row))
    d["doc_url"] = d["doc_url"] or None
    d["data"] = json.loads(d["data"])
    d["cite"] = f"{d['domain']}: {d['path']} L{d['line']}" + (f" @ {d['version']}" if d["version"] else "")
    return d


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
        self._upgrade()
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

    def _upgrade(self) -> None:
        """Bring the index to SCHEMA_VERSION, one numbered step at a time."""
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"{self.path} has schema version {version}; this code reads up to "
                               f"{SCHEMA_VERSION}. Update kb-assistant.")
        if version < 1:
            self._migrate_facts()
        self.db.executescript(BASE_SCHEMA)
        if version < 2:
            cols = [r[1] for r in self.db.execute("PRAGMA table_info(chunks)")]
            if "text_hash" not in cols:
                # Left NULL: _replace_chunks compares the stored text when the hash is missing.
                self.db.execute("ALTER TABLE chunks ADD COLUMN text_hash TEXT")
        if version != SCHEMA_VERSION:
            self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.db.commit()

    def schema_version(self) -> int:
        return self.db.execute("PRAGMA user_version").fetchone()[0]

    def _migrate_facts(self) -> None:
        """Indexes built before facts carried a source and a doc link keep their facts;
        they get the new columns empty and are rewritten in full on the next ingest."""
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(facts)")]
        if not cols or "doc_url" in cols:
            return
        self.db.execute("ALTER TABLE facts RENAME TO facts_old")
        self.db.execute("DROP INDEX IF EXISTS facts_key")
        self.db.executescript(BASE_SCHEMA)
        self.db.execute(
            "INSERT OR REPLACE INTO facts (domain, kind, source, key, key_lower, path, line, url, doc_url, "
            "version, data, extra_keys) SELECT domain, kind, '', key, key_lower, path, line, url, '', version, "
            "data, lower(extra_keys) FROM facts_old")
        self.db.execute("DROP TABLE facts_old")
        self.db.commit()

    # ---- writing -------------------------------------------------------
    def delete_fts(self, ids) -> None:
        """Drop the full-text rows of these chunk ids in one pass. chunk_id is an UNINDEXED
        FTS5 column, so a per-id DELETE scans the whole table each time: clearing MOAB's
        8,933 chunks from a 94,000-chunk index took over 15 minutes that way, 3 s this way."""
        ids = list(ids)
        if not ids:
            return
        self.db.execute("CREATE TEMP TABLE IF NOT EXISTS _fts_del (id TEXT PRIMARY KEY)")
        self.db.execute("DELETE FROM _fts_del")
        self.db.executemany("INSERT OR IGNORE INTO _fts_del VALUES (?)", [(i,) for i in ids])
        self.db.execute("DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM _fts_del)")
        self.db.execute("DELETE FROM _fts_del")

    def clear_source(self, domain: str, source: str) -> None:
        self._vcache = None
        ids = [r[0] for r in self.db.execute(
            "SELECT id FROM chunks WHERE domain=? AND source=?", (domain, source))]
        self.delete_fts(ids)
        self.db.executemany("DELETE FROM vectors WHERE chunk_id=?", [(i,) for i in ids])
        self.db.execute("DELETE FROM chunks WHERE domain=? AND source=?", (domain, source))

    def add_chunks(self, chunks: list[Chunk]) -> int:
        self._vcache = None
        rows, fts = [], []
        seen = set()
        for c in chunks:
            if c.id in seen:
                continue
            seen.add(c.id)
            rows.append((c.id, c.domain, c.source, c.kind, c.path, c.title, c.text,
                         c.start_line, c.end_line, c.url, c.version, c.acl_group,
                         json.dumps(c.meta), content_hash(c.title, c.text)))
            fts.append((c.title, c.path, c.text, c.id))
        if not rows:
            return 0
        self.db.executemany(f"INSERT OR REPLACE INTO chunks ({_CHUNK_COLS}) VALUES ({','.join('?' * 14)})", rows)
        self.db.executemany("INSERT INTO chunks_fts(title, path, text, chunk_id) VALUES (?,?,?,?)", fts)
        return len(rows)

    def record_source(self, domain: str, source: str, version: str, n: int) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,datetime('now'))",
            (domain, source, version, n))

    def forget_source(self, domain: str, source: str) -> None:
        self.db.execute("DELETE FROM sources WHERE domain=? AND source=?", (domain, source))

    def indexed_sources(self, domain: str) -> set[str]:
        """Sources that have chunks or a record in the index for this domain."""
        return {r[0] for r in self.db.execute(
            "SELECT DISTINCT source FROM chunks WHERE domain=? UNION SELECT source FROM sources WHERE domain=?",
            (domain, domain))}

    def clear_facts(self, domain: str, keep_kinds: tuple[str, ...] = ()) -> None:
        marks = ",".join("?" * len(keep_kinds))
        self.db.execute(f"DELETE FROM facts WHERE domain=?{f' AND kind NOT IN ({marks})' if keep_kinds else ''}",
                        (domain, *keep_kinds))

    def add_facts(self, domain: str, facts, version: str | dict[str, str]) -> None:
        """version: one string for every fact, or a map from a fact's source to its version."""
        def ver(f):
            return version.get(f.source, "") if isinstance(version, dict) else version

        self.db.executemany(_FACT_INSERT, [
            (domain, f.kind, f.source, f.key, f.key.lower(), f.path, f.line, f.url, f.doc_url, ver(f),
             json.dumps(f.data), json.dumps([k.lower() for k in f.extra_keys])) for f in facts])

    def add_vectors(self, ids: list[str], vecs: np.ndarray) -> None:
        self._vcache = None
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
        for col, val in (("domain", domain), ("kind", kind)):
            if val:
                where.append(f"{alias}.{col}=?")
                args.append(val)
        if source:
            # a source's extracted facts are indexed under "<source>:facts"
            where.append(f"{alias}.source IN (?, ?)")
            args += [source, f"{source}:facts"]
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

    def _vector_matrix(self):
        """All vectors with their filter columns, read once and kept in memory: re-reading
        ~80k vectors from SQLite per query took 20-90 s on Lustre. Reset by add_vectors."""
        if getattr(self, "_vcache", None) is None:
            rows = self.db.execute(
                "SELECT c.id, c.domain, c.source, c.kind, c.acl_group, v.vec "
                "FROM vectors v JOIN chunks c ON c.id = v.chunk_id").fetchall()
            if not rows:
                self._vcache = {"n": 0}
            else:
                dim = len(rows[0][5]) // 4
                rows = [r for r in rows if len(r[5]) == dim * 4]
                cols = {name: np.array([r[i] for r in rows], dtype=object)
                        for i, name in enumerate(("id", "domain", "source", "kind", "acl_group"))}
                cols["mat"] = np.frombuffer(b"".join(r[5] for r in rows), dtype=np.float32).reshape(-1, dim)
                cols["n"] = len(rows)
                self._vcache = cols
        return self._vcache

    def search_vector(self, qvec: np.ndarray, k=20, domain=None, source=None, kind=None, acl_groups=None):
        vc = self._vector_matrix()
        if not vc["n"] or qvec.shape[0] != vc["mat"].shape[1]:
            return []
        # Same filters as _filters, applied before ranking (ACL never after).
        mask = np.ones(vc["n"], dtype=bool)
        if domain:
            mask &= vc["domain"] == domain
        if kind:
            mask &= vc["kind"] == kind
        if source:
            mask &= np.isin(vc["source"], [source, f"{source}:facts"])
        if acl_groups is not None:
            mask &= np.isin(vc["acl_group"], list(acl_groups))
        idx = np.flatnonzero(mask)
        if not len(idx):
            return []
        # Score everything, then select: copying the filtered rows (vc["mat"][idx], ~330 MB)
        # costs far more than the product itself.
        scores = (vc["mat"] @ qvec.astype(np.float32))[idx]
        if len(scores) > k * 4:
            part = np.argpartition(-scores, k)[:k]
            top = part[np.argsort(-scores[part])]
        else:
            top = np.argsort(-scores)[:k]
        ids = [vc["id"][idx[i]] for i in top]
        rows = {r[0]: r for r in self.db.execute(
            f"SELECT * FROM chunks WHERE id IN ({','.join('?' * len(ids))})", ids)}
        return [Hit(self._row_to_chunk(rows[cid]), float(scores[i])) for cid, i in zip(ids, top) if cid in rows]

    def search_facts(self, query, domain=None, acl_groups=None, source=None) -> list[Hit]:
        """Fact chunks whose key (or alias) exactly matches an identifier in the query."""
        hits, seen = [], set()
        where, args = self._filters(domain, source, "fact", acl_groups)
        # Facts from indexes built before facts carried a source have source ''.
        sql = ("SELECT c.* FROM facts f JOIN chunks c ON c.domain = f.domain "
               "AND (c.source = f.source || ':facts' OR f.source = '') "
               "AND c.path = f.path AND c.start_line = f.line AND c.title = f.kind || ' ' || f.key "
               "WHERE (f.key_lower = ? OR f.extra_keys LIKE ? ESCAPE '!')"
               + "".join(" AND " + w for w in where) + " ORDER BY f.kind, f.source, f.key")
        for tok in identifiers(query):
            for r in self.db.execute(sql, [tok.lower(), _alias_pattern(tok), *args]):
                if r[0] not in seen:
                    seen.add(r[0])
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

    def search(self, query, k=8, embedder=None, rrf_k=60, rerank: bool | None = None,
               max_per_doc: int | None = None, **filters) -> list[Hit]:
        """Hybrid search fused by reciprocal rank over several lanes:
        exact identifier facts, BM25 over prose (docs/papers), BM25 over everything,
        and dense vectors when an embedder is configured. Optionally rerank top candidates.
        At most `max_per_doc` chunks of one document lead the results (default MAX_PER_DOC,
        or KB_MAX_PER_DOC; 0 turns the cap off), so one long page cannot fill the top k."""
        import os
        if max_per_doc is None:
            max_per_doc = int(os.environ.get("KB_MAX_PER_DOC", MAX_PER_DOC))
        n = max(50, k * 5)
        lists = [self.search_bm25(query, k=n, **filters)]
        if not filters.get("kind"):
            lists.append(self.search_bm25(query, k=n, kinds=PROSE_KINDS, **filters))
            if _CODE_INTENT.search(query):
                # "which function implements ...", "where is X defined": give code its own
                # lane, as prose gets one, so source files are not drowned out by docs.
                lists.append(self.search_bm25(query, k=n, kinds=["code"], **filters))
            facts = self.search_facts(query, filters.get("domain"), filters.get("acl_groups"),
                                      filters.get("source"))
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
        hits = cap_per_document([Hit(c, s) for s, c in ranked], max_per_doc)
        do_rerank = rerank if rerank is not None else bool(os.environ.get("KB_RERANK_MODEL"))
        if do_rerank and hits:
            top_n = min(len(hits), max(20, k * 3))
            hits = cap_per_document(self.rerank(query, hits[:top_n], k=top_n), max_per_doc)
        return hits[:k]

    @staticmethod
    def _fact_where(kind, key, domain, source):
        where = "kind=? AND (key_lower=? OR extra_keys LIKE ? ESCAPE '!')"
        args = [kind, key.lower(), _alias_pattern(key)]
        for col, val in (("domain", domain), ("source", source)):
            if val:
                where += f" AND {col}=?"
                args.append(val)
        return where, args

    def lookup(self, kind: str, key: str, domain: str | None = None, limit: int = 50,
               source: str | None = None, fuzzy: bool = False) -> list[dict]:
        """Facts whose key or alias equals key, case-insensitively; with fuzzy, keys
        containing it when nothing matches exactly."""
        where, args = self._fact_where(kind, key, domain, source)
        rows = self.db.execute(f"SELECT {_FACT_COLS} FROM facts WHERE {where} "
                               "ORDER BY source, path, line LIMIT ?", [*args, limit]).fetchall()
        if not rows and fuzzy:
            sql, args = f"SELECT {_FACT_COLS} FROM facts WHERE kind=? AND key_lower LIKE ?", [kind, f"%{key.lower()}%"]
            for col, val in (("domain", domain), ("source", source)):
                if val:
                    sql += f" AND {col}=?"
                    args.append(val)
            rows = self.db.execute(sql + " ORDER BY length(key) LIMIT ?", [*args, limit]).fetchall()
        return [_fact(r) for r in rows]

    def count_facts(self, kind: str, key: str, domain: str | None = None) -> dict[str, int]:
        """Number of facts matching key exactly, per source."""
        where, args = self._fact_where(kind, key, domain, None)
        return dict(self.db.execute(
            f"SELECT source, count(*) FROM facts WHERE {where} GROUP BY source ORDER BY source", args).fetchall())

    def list_facts(self, kind: str, domain: str | None = None, source: str | None = None) -> list[dict]:
        sql, args = f"SELECT {_FACT_COLS} FROM facts WHERE kind=?", [kind]
        for col, val in (("domain", domain), ("source", source)):
            if val:
                sql += f" AND {col}=?"
                args.append(val)
        return [_fact(r) for r in self.db.execute(sql + " ORDER BY key_lower, source, path, line", args)]

    def stats(self) -> dict:
        return {
            "chunks": self.db.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "vectors": self.db.execute("SELECT count(*) FROM vectors").fetchone()[0],
            "facts": dict(self.db.execute("SELECT kind, count(*) FROM facts GROUP BY kind").fetchall()),
            "sources": [dict(zip(("domain", "source", "version", "chunks", "ingested_at"), r))
                        for r in self.db.execute("SELECT * FROM sources")],
        }
