from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

logger = logging.getLogger(__name__)

CONTENT_SIMILARITY_THRESHOLD = float(os.getenv("CONTENT_SIMILARITY_THRESHOLD", "0.88"))
SIMILARITY_LOOKBACK_LIMIT = int(os.getenv("NEWS_SIMILARITY_LOOKBACK", "200"))

SQLITE_UNIFIED_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS news_issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_title TEXT NOT NULL,
    representative_summary TEXT,
    category_id INTEGER REFERENCES categories(id) ON DELETE SET NULL,
    keywords TEXT,
    issue_hash TEXT UNIQUE,
    published_at TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS news_perspectives (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_id INTEGER NOT NULL REFERENCES news_issues(id) ON DELETE CASCADE,
    source_id INTEGER REFERENCES sources(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    author_name TEXT,
    url TEXT UNIQUE NOT NULL,
    summary_facts TEXT,
    author_opinion TEXT,
    stance_type TEXT DEFAULT 'neutral',
    raw_content TEXT,
    content_hash TEXT,
    thumbnail_url TEXT,
    processing_status TEXT DEFAULT 'completed',
    model_version TEXT,
    metadata TEXT,
    published_at TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_news_issues_published_at
    ON news_issues(published_at DESC);
CREATE INDEX IF NOT EXISTS idx_news_issues_category_id
    ON news_issues(category_id);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_issue_id
    ON news_perspectives(issue_id);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_source_id
    ON news_perspectives(source_id);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_content_hash
    ON news_perspectives(content_hash);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_published_at
    ON news_perspectives(published_at DESC);
"""

POSTGRES_UNIFIED_SCHEMA = """
CREATE TABLE IF NOT EXISTS categories (
    id SERIAL PRIMARY KEY,
    name TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id SERIAL PRIMARY KEY,
    name TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS news_issues (
    id SERIAL PRIMARY KEY,
    issue_title TEXT NOT NULL,
    representative_summary TEXT,
    category_id INTEGER REFERENCES categories(id) ON DELETE SET NULL,
    keywords TEXT,
    issue_hash TEXT UNIQUE,
    published_at TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS news_perspectives (
    id SERIAL PRIMARY KEY,
    issue_id INTEGER NOT NULL REFERENCES news_issues(id) ON DELETE CASCADE,
    source_id INTEGER REFERENCES sources(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    author_name TEXT,
    url TEXT UNIQUE NOT NULL,
    summary_facts TEXT,
    author_opinion TEXT,
    stance_type TEXT DEFAULT 'neutral',
    raw_content TEXT,
    content_hash TEXT,
    thumbnail_url TEXT,
    processing_status TEXT DEFAULT 'completed',
    model_version TEXT,
    metadata TEXT,
    published_at TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_news_issues_published_at
    ON news_issues(published_at DESC);
CREATE INDEX IF NOT EXISTS idx_news_issues_category_id
    ON news_issues(category_id);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_issue_id
    ON news_perspectives(issue_id);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_source_id
    ON news_perspectives(source_id);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_content_hash
    ON news_perspectives(content_hash);
CREATE INDEX IF NOT EXISTS idx_news_perspectives_published_at
    ON news_perspectives(published_at DESC);
"""


# ---------------------------------------------------------------------------
# 문자열 / 해시 / JSON / 유사도 유틸리티
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()


def _compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_content_hash(*parts: Optional[str]) -> str:
    combined = " ".join(part.strip() for part in parts if part and part.strip())
    return _compute_sha256(_normalize_text(combined))


def generate_issue_hash(*parts: Optional[str]) -> str:
    combined = " ".join(part.strip() for part in parts if part and part.strip())
    return _compute_sha256(_normalize_text(combined))


def _serialize_keywords(keywords: Any) -> str:
    if isinstance(keywords, list):
        items = [str(k).strip() for k in keywords if k is not None and str(k).strip()]
    elif isinstance(keywords, str):
        s = keywords.strip()
        if not s:
            items = []
        else:
            try:
                parsed = json.loads(s)
                items = (
                    [str(k).strip() for k in parsed if str(k).strip()]
                    if isinstance(parsed, list)
                    else [x.strip() for x in s.split(",") if x.strip()]
                )
            except Exception:
                items = [x.strip() for x in s.split(",") if x.strip()]
    else:
        items = []
    return json.dumps(items, ensure_ascii=False)


def _serialize_metadata(metadata: Any) -> str:
    if isinstance(metadata, dict):
        return json.dumps(metadata, ensure_ascii=False)
    if isinstance(metadata, str) and metadata.strip():
        try:
            parsed = json.loads(metadata)
            if isinstance(parsed, dict):
                return json.dumps(parsed, ensure_ascii=False)
        except Exception:
            pass
    return "{}"


def _parse_metadata(metadata: Any) -> dict[str, Any]:
    if isinstance(metadata, dict):
        return metadata
    if isinstance(metadata, str) and metadata.strip():
        try:
            parsed = json.loads(metadata)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _ngram_counter(text: str, n: int = 2) -> dict[str, int]:
    norm = _normalize_text(text)
    counts: dict[str, int] = {}
    for tok in norm.split(" "):
        if tok:
            counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0) + 1
    compact = re.sub(r"\s+", "", norm)
    for i in range(max(0, len(compact) - n + 1)):
        gram = f"g:{compact[i:i+n]}"
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def _dict_cosine_similarity(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _vec_cosine_similarity(v1: Any, v2: Any) -> float:
    if not isinstance(v1, list) or not isinstance(v2, list) or not v1 or len(v1) != len(v2):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(v1, v2))
    n1 = math.sqrt(sum(float(x) * float(x) for x in v1))
    n2 = math.sqrt(sum(float(y) * float(y) for y in v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return dot / (n1 * n2)


def compute_text_similarity(text_a: Optional[str], text_b: Optional[str]) -> float:
    if not text_a or not text_b:
        return 0.0
    return float(_dict_cosine_similarity(_ngram_counter(text_a), _ngram_counter(text_b)))


def compute_vector_similarity(vec_a: Any, vec_b: Any) -> float:
    return float(_vec_cosine_similarity(vec_a, vec_b))


# ---------------------------------------------------------------------------
# 커서 / 행 추출 헬퍼
# ---------------------------------------------------------------------------

def _safe_fetchone(cur: Any) -> Optional[Any]:
    if cur is None:
        return None
    fetchone_fn = getattr(cur, "fetchone", None)
    if not callable(fetchone_fn):
        return None
    return fetchone_fn()


def _extract_col(row: Any, key: str, index: int = 0) -> Any:
    if row is None:
        return None
    if isinstance(row, dict):
        return row.get(key)
    try:
        return row[key]
    except (KeyError, TypeError):
        try:
            return row[index]
        except (IndexError, TypeError):
            return None


def _extract_id(row: Any) -> Optional[int]:
    val = _extract_col(row, "id", 0)
    if val is None:
        return None
    return int(val)


# ---------------------------------------------------------------------------
# UnifiedDatabase
# ---------------------------------------------------------------------------

class UnifiedDatabase:
    """sqlite_store와 동일한 스키마·동작을 제공하는 통합 DB 매니저 (SQLite / PostgreSQL)."""

    def __init__(
        self,
        db_url: Optional[str] = None,
        sqlite_path: Optional[str] = None,
    ) -> None:
        self.db_url = (db_url or os.getenv("DATABASE_URL") or "").strip()
        mode_env = (
            os.getenv("NEWS_STORAGE_MODE")
            or os.getenv("STORAGE_MODE")
            or ""
        ).strip().lower()

        if mode_env == "sqlite" or not self.db_url:
            self.backend = "sqlite"
            default_sqlite = sqlite_path or os.getenv("SQLITE_DB_PATH") or "news_store.db"
            self.sqlite_path = str(Path(default_sqlite))
        else:
            self.backend = "postgres"
            self.sqlite_path = ""

    def _connect_sqlite(self) -> sqlite3.Connection:
        Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _connect_postgres(self) -> Any:
        try:
            import psycopg
            from psycopg.rows import dict_row
            return psycopg.connect(self.db_url, row_factory=dict_row)
        except ImportError:
            import psycopg2
            import psycopg2.extras
            conn = psycopg2.connect(self.db_url)
            conn.cursor_factory = psycopg2.extras.RealDictCursor
            return conn

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.backend == "postgres" else query

    def _exec_fetchone(self, cur: Any, query: str, params: tuple[Any, ...] = ()) -> Optional[Any]:
        cur.execute(self._sql(query), params)
        return _safe_fetchone(cur)

    def init_db(self) -> None:
        if self.backend == "sqlite":
            conn = self._connect_sqlite()
            try:
                conn.executescript(SQLITE_UNIFIED_SCHEMA)
                conn.commit()
            finally:
                conn.close()
        else:
            conn = self._connect_postgres()
            try:
                with conn.cursor() as cur:
                    for stmt in [s.strip() for s in POSTGRES_UNIFIED_SCHEMA.split(";") if s.strip()]:
                        cur.execute(stmt)
                conn.commit()
            finally:
                conn.close()

    def _get_or_create_category(self, cur: Any, name: Optional[str]) -> Optional[int]:
        clean = (name or "").strip()
        if not clean:
            return None
        row = self._exec_fetchone(cur, "SELECT id FROM categories WHERE name = ?", (clean,))
        existing_id = _extract_id(row)
        if existing_id is not None:
            return existing_id

        if self.backend == "sqlite":
            cur.execute("INSERT OR IGNORE INTO categories (name) VALUES (?)", (clean,))
        else:
            cur.execute("INSERT INTO categories (name) VALUES (%s) ON CONFLICT (name) DO NOTHING", (clean,))

        row = self._exec_fetchone(cur, "SELECT id FROM categories WHERE name = ?", (clean,))
        return _extract_id(row)

    def _get_or_create_source(self, cur: Any, name: Optional[str]) -> Optional[int]:
        clean = (name or "").strip()
        if not clean:
            return None
        row = self._exec_fetchone(cur, "SELECT id FROM sources WHERE name = ?", (clean,))
        existing_id = _extract_id(row)
        if existing_id is not None:
            return existing_id

        if self.backend == "sqlite":
            cur.execute("INSERT OR IGNORE INTO sources (name) VALUES (?)", (clean,))
        else:
            cur.execute("INSERT INTO sources (name) VALUES (%s) ON CONFLICT (name) DO NOTHING", (clean,))

        row = self._exec_fetchone(cur, "SELECT id FROM sources WHERE name = ?", (clean,))
        return _extract_id(row)

    def _find_matching_content_group(
        self,
        cur: Any,
        content_hash: str,
        compare_text: str,
        new_embedding: Any = None,
    ) -> Optional[int]:
        if content_hash:
            row = self._exec_fetchone(
                cur,
                "SELECT issue_id FROM news_perspectives "
                "WHERE content_hash = ? AND issue_id IS NOT NULL ORDER BY id DESC LIMIT 1",
                (content_hash,),
            )
            matched = _extract_col(row, "issue_id", 0)
            if matched is not None:
                return int(matched)

        target_ngrams = _ngram_counter(compare_text)
        if not target_ngrams and not isinstance(new_embedding, list):
            return None

        cur.execute(
            self._sql(
                """
                SELECT p.issue_id, p.title, p.summary_facts, p.raw_content, p.metadata,
                       i.issue_title, i.representative_summary
                FROM news_perspectives p
                LEFT JOIN news_issues i ON p.issue_id = i.id
                WHERE p.issue_id IS NOT NULL
                ORDER BY p.id DESC
                LIMIT ?
                """
            ),
            (SIMILARITY_LOOKBACK_LIMIT,),
        )
        recent_rows = cur.fetchall() or []

        best_score = 0.0
        best_issue_id: Optional[int] = None

        for r in recent_rows:
            issue_id = _extract_col(r, "issue_id", 0)
            if issue_id is None:
                continue
            cand_text = " ".join(
                filter(
                    None,
                    [
                        _extract_col(r, "issue_title", 5),
                        _extract_col(r, "representative_summary", 6),
                        _extract_col(r, "title", 1),
                        _extract_col(r, "summary_facts", 2),
                        _extract_col(r, "raw_content", 3),
                    ],
                )
            )
            score = _dict_cosine_similarity(target_ngrams, _ngram_counter(cand_text))

            meta = _parse_metadata(_extract_col(r, "metadata", 4))
            cand_emb = meta.get("embedding")
            if isinstance(new_embedding, list) and isinstance(cand_emb, list):
                score = max(score, _vec_cosine_similarity(new_embedding, cand_emb))

            if score >= CONTENT_SIMILARITY_THRESHOLD and score > best_score:
                best_score = score
                best_issue_id = int(issue_id)

        return best_issue_id

    def _update_issue_metadata(
        self,
        cur: Any,
        issue_id: int,
        now: str,
        category_id: Optional[int],
        summary: str,
        keywords_json: str,
    ) -> None:
        cur.execute(
            self._sql(
                """
                UPDATE news_issues
                SET updated_at = ?,
                    category_id = COALESCE(?, category_id),
                    representative_summary = COALESCE(NULLIF(?, ''), representative_summary),
                    keywords = COALESCE(NULLIF(?, '[]'), keywords)
                WHERE id = ?
                """
            ),
            (now, category_id, summary, keywords_json, issue_id),
        )

    def _insert_or_resolve_issue(
        self,
        cur: Any,
        issue_hash: str,
        issue_title: str,
        summary: str,
        category_id: Optional[int],
        keywords_json: str,
        published_at: str,
        now: str,
    ) -> int:
        if self.backend == "sqlite":
            cur.execute(
                """
                INSERT INTO news_issues (
                    issue_title, representative_summary, category_id, keywords,
                    issue_hash, published_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (issue_title, summary, category_id, keywords_json, issue_hash, published_at, now, now),
            )
            if cur.lastrowid is None:
                raise RuntimeError("SQLite news_issues lastrowid가 None입니다.")
            return int(cur.lastrowid)

        row = self._exec_fetchone(
            cur,
            """
            INSERT INTO news_issues (
                issue_title, representative_summary, category_id, keywords,
                issue_hash, published_at, created_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (issue_hash) DO UPDATE
            SET updated_at = EXCLUDED.updated_at
            RETURNING id
            """,
            (issue_title, summary, category_id, keywords_json, issue_hash, published_at, now, now),
        )
        issue_id = _extract_id(row)
        if issue_id is None:
            fallback = self._exec_fetchone(
                cur,
                "SELECT id FROM news_issues WHERE issue_hash = %s",
                (issue_hash,),
            )
            issue_id = _extract_id(fallback)
        if issue_id is None:
            raise RuntimeError(f"news_issues ID를 조회할 수 없습니다 (issue_hash={issue_hash})")
        return issue_id

    def _insert_perspective(
        self,
        cur: Any,
        issue_id: int,
        source_id: Optional[int],
        title: str,
        author_name: Optional[str],
        url: str,
        summary: str,
        author_opinion: Optional[str],
        stance_type: str,
        raw_content: Any,
        content_hash: str,
        thumbnail_url: Optional[str],
        processing_status: str,
        model_version: Optional[str],
        metadata_json: str,
        published_at: str,
        now: str,
    ) -> int:
        params = (
            issue_id,
            source_id,
            title,
            author_name,
            url,
            summary,
            author_opinion,
            stance_type,
            raw_content,
            content_hash,
            thumbnail_url,
            processing_status,
            model_version,
            metadata_json,
            published_at,
            now,
        )
        if self.backend == "sqlite":
            cur.execute(
                """
                INSERT INTO news_perspectives (
                    issue_id, source_id, title, author_name, url,
                    summary_facts, author_opinion, stance_type, raw_content,
                    content_hash, thumbnail_url, processing_status, model_version,
                    metadata, published_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
            if cur.lastrowid is None:
                raise RuntimeError("SQLite news_perspectives lastrowid가 None입니다.")
            return int(cur.lastrowid)

        row = self._exec_fetchone(
            cur,
            """
            INSERT INTO news_perspectives (
                issue_id, source_id, title, author_name, url,
                summary_facts, author_opinion, stance_type, raw_content,
                content_hash, thumbnail_url, processing_status, model_version,
                metadata, published_at, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            params,
        )
        perspective_id = _extract_id(row)
        if perspective_id is None:
            fallback = self._exec_fetchone(
                cur,
                "SELECT id FROM news_perspectives WHERE url = %s",
                (url,),
            )
            perspective_id = _extract_id(fallback)
        if perspective_id is None:
            raise RuntimeError(f"news_perspectives ID를 조회할 수 없습니다 (url={url})")
        return perspective_id

    def save_news_article(self, article: dict[str, Any]) -> dict[str, Any]:
        self.init_db()
        now = _now_iso()

        title = (article.get("title") or "").strip() or "제목 없음"
        url = (article.get("url") or "").strip() or f"local://article/{_compute_sha256(title + now)}"

        issue_title = (article.get("issue_title") or title).strip()
        summary = (
            article.get("summary_facts")
            or article.get("representative_summary")
            or article.get("summary")
            or ""
        ).strip()
        author_name = (article.get("author_name") or "").strip() or None
        author_opinion = (article.get("author_opinion") or "").strip() or None
        stance_type = (article.get("stance_type") or "neutral").strip() or "neutral"
        raw_content = (
            article.get("raw_content")
            if article.get("raw_content") is not None
            else article.get("content")
        )
        thumbnail_url = (article.get("thumbnail_url") or "").strip() or None
        processing_status = (article.get("processing_status") or "completed").strip() or "completed"
        model_version = (article.get("model_version") or "").strip() or None
        published_at = article.get("published_at") or now

        meta = _parse_metadata(article.get("metadata"))
        keywords_json = _serialize_keywords(article.get("keywords") or meta.get("keywords"))
        metadata_json = _serialize_metadata(meta)

        compare_text = " ".join(filter(None, [issue_title, title, summary, raw_content or ""]))
        content_hash = article.get("content_hash") or generate_content_hash(compare_text)
        issue_hash = article.get("issue_hash") or generate_issue_hash(issue_title or summary or url)

        conn = self._connect_sqlite() if self.backend == "sqlite" else self._connect_postgres()
        try:
            cur = conn.cursor()
            category_id = self._get_or_create_category(cur, article.get("category") or meta.get("category"))
            source_id = self._get_or_create_source(cur, article.get("source") or meta.get("source"))

            existing_p = self._exec_fetchone(
                cur,
                "SELECT id, issue_id FROM news_perspectives WHERE url = ?",
                (url,),
            )
            existing_pid = _extract_id(existing_p)
            existing_issue_id = _extract_col(existing_p, "issue_id", 1)

            if existing_pid is not None and existing_issue_id is not None:
                issue_id = int(existing_issue_id)
                self._update_issue_metadata(cur, issue_id, now, category_id, summary, keywords_json)
                cur.execute(
                    self._sql(
                        """
                        UPDATE news_perspectives
                        SET issue_id = ?,
                            source_id = COALESCE(?, source_id),
                            title = ?,
                            author_name = COALESCE(?, author_name),
                            summary_facts = COALESCE(NULLIF(?, ''), summary_facts),
                            author_opinion = COALESCE(?, author_opinion),
                            stance_type = COALESCE(?, stance_type),
                            raw_content = COALESCE(?, raw_content),
                            content_hash = ?,
                            thumbnail_url = COALESCE(?, thumbnail_url),
                            processing_status = ?,
                            model_version = COALESCE(?, model_version),
                            metadata = ?,
                            published_at = COALESCE(?, published_at)
                        WHERE id = ?
                        """
                    ),
                    (
                        issue_id,
                        source_id,
                        title,
                        author_name,
                        summary,
                        author_opinion,
                        stance_type,
                        raw_content,
                        content_hash,
                        thumbnail_url,
                        processing_status,
                        model_version,
                        metadata_json,
                        published_at,
                        existing_pid,
                    ),
                )
                conn.commit()
                return {"issue_id": issue_id, "perspective_id": existing_pid, "merged": True}

            issue_row = self._exec_fetchone(
                cur,
                "SELECT id FROM news_issues WHERE issue_hash = ?",
                (issue_hash,),
            )
            matched_issue_id = _extract_id(issue_row)

            if matched_issue_id is None:
                matched_issue_id = self._find_matching_content_group(
                    cur=cur,
                    content_hash=content_hash,
                    compare_text=compare_text,
                    new_embedding=meta.get("embedding"),
                )

            merged = matched_issue_id is not None

            if matched_issue_id is not None:
                issue_id = matched_issue_id
                self._update_issue_metadata(cur, issue_id, now, category_id, summary, keywords_json)
            else:
                issue_id = self._insert_or_resolve_issue(
                    cur=cur,
                    issue_hash=issue_hash,
                    issue_title=issue_title,
                    summary=summary,
                    category_id=category_id,
                    keywords_json=keywords_json,
                    published_at=published_at,
                    now=now,
                )

            perspective_id = self._insert_perspective(
                cur=cur,
                issue_id=issue_id,
                source_id=source_id,
                title=title,
                author_name=author_name,
                url=url,
                summary=summary,
                author_opinion=author_opinion,
                stance_type=stance_type,
                raw_content=raw_content,
                content_hash=content_hash,
                thumbnail_url=thumbnail_url,
                processing_status=processing_status,
                model_version=model_version,
                metadata_json=metadata_json,
                published_at=published_at,
                now=now,
            )

            conn.commit()
            return {"issue_id": issue_id, "perspective_id": perspective_id, "merged": merged}
        except Exception:
            rollback_fn = getattr(conn, "rollback", None)
            if callable(rollback_fn):
                try:
                    rollback_fn()
                except Exception:
                    pass
            raise
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 모듈 레벨 팩토리 & Neon 초기화 유틸리티
# ---------------------------------------------------------------------------

_DEFAULT_DB_INSTANCE: Optional[UnifiedDatabase] = None


def get_unified_db(
    db_url: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> UnifiedDatabase:
    global _DEFAULT_DB_INSTANCE
    if db_url is not None or sqlite_path is not None:
        return UnifiedDatabase(db_url=db_url, sqlite_path=sqlite_path)
    if _DEFAULT_DB_INSTANCE is None:
        _DEFAULT_DB_INSTANCE = UnifiedDatabase()
    return _DEFAULT_DB_INSTANCE


def get_db_connection(
    db_url: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Any:
    db = get_unified_db(db_url=db_url, sqlite_path=sqlite_path)
    if db.backend == "sqlite":
        return db._connect_sqlite()
    return db._connect_postgres()


def init_db(
    db_url: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> None:
    get_unified_db(db_url=db_url, sqlite_path=sqlite_path).init_db()


def save_news_article(article: dict[str, Any]) -> dict[str, Any]:
    return get_unified_db().save_news_article(article)


def _normalize_neon_db_url(db_url: str) -> str:
    cleaned = db_url.strip()
    if not cleaned:
        return cleaned
    parsed = urlparse(cleaned)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    if "sslmode" not in qs:
        qs["sslmode"] = ["require"]
        new_query = urlencode(qs, doseq=True)
        cleaned = urlunparse(parsed._replace(query=new_query))
    return cleaned


def reset_neon_tables(db_url: str) -> None:
    target_url = _normalize_neon_db_url(db_url)
    if not target_url:
        raise ValueError("DATABASE_URL이 비어 있습니다.")

    drop_sql = """
        DO $$
        DECLARE
            r RECORD;
        BEGIN
            FOR r IN (
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
            ) LOOP
                EXECUTE format('DROP TABLE IF EXISTS public.%I CASCADE', r.tablename);
            END LOOP;
        END $$;
    """

    try:
        import psycopg
        with psycopg.connect(target_url, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(drop_sql)
    except ImportError:
        import psycopg2
        conn = psycopg2.connect(target_url)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute(drop_sql)
        finally:
            conn.close()


def rebuild_neon_with_unified_db(
    db_url: Optional[str] = None,
    reset_existing: bool = True,
) -> dict[str, Any]:
    resolved_url = _normalize_neon_db_url(db_url or os.getenv("DATABASE_URL") or "")
    if not resolved_url:
        raise RuntimeError("DATABASE_URL 환경변수 또는 인자가 필요합니다.")

    if reset_existing:
        reset_neon_tables(resolved_url)

    db = UnifiedDatabase(db_url=resolved_url)
    db.backend = "postgres"
    db.db_url = resolved_url
    db.init_db()

    conn = db._connect_postgres()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                ORDER BY tablename
                """
            )
            rows = cur.fetchall() or []
            tables = [
                str(val)
                for r in rows
                if (val := _extract_col(r, "tablename", 0)) is not None
            ]
    finally:
        conn.close()

    return {
        "backend": db.backend,
        "tables": tables,
    }

def delete_news_records(
        self,
        *,
        issue_ids: Optional[list[int]] = None,
        perspective_ids: Optional[list[int]] = None,
        urls: Optional[list[str]] = None,
        keyword: Optional[str] = None,
        category: Optional[str] = None,
        source: Optional[str] = None,
        delete_all: bool = False,
    ) -> dict[str, int]:
        """조건 또는 대상 목록에 따라 news_perspectives / news_issues 레코드를 삭제합니다."""
        self.init_db()
        p_ids = [int(x) for x in (perspective_ids or []) if x is not None and str(x).strip().isdigit()]
        i_ids = [int(x) for x in (issue_ids or []) if x is not None and str(x).strip().isdigit()]
        clean_urls = [str(u).strip() for u in (urls or []) if u and str(u).strip()]
        kw = (keyword or "").strip()
        cat = (category or "").strip()
        src = (source or "").strip()

        deleted_perspectives = 0
        deleted_issues = 0

        conn = self._connect_sqlite() if self.backend == "sqlite" else self._connect_postgres()
        try:
            cur = conn.cursor()

            if delete_all:
                cur.execute(self._sql("DELETE FROM news_perspectives"))
                deleted_perspectives += int(cur.rowcount or 0)
                cur.execute(self._sql("DELETE FROM news_issues"))
                deleted_issues += int(cur.rowcount or 0)
                conn.commit()
                return {
                    "deleted_issues": deleted_issues,
                    "deleted_perspectives": deleted_perspectives,
                }

            for pid in p_ids:
                cur.execute(self._sql("DELETE FROM news_perspectives WHERE id = ?"), (pid,))
                deleted_perspectives += int(cur.rowcount or 0)

            for u in clean_urls:
                cur.execute(self._sql("DELETE FROM news_perspectives WHERE url = ?"), (u,))
                deleted_perspectives += int(cur.rowcount or 0)

            for iid in i_ids:
                cur.execute(self._sql("DELETE FROM news_issues WHERE id = ?"), (iid,))
                deleted_issues += int(cur.rowcount or 0)

            if kw:
                pattern = f"%{kw}%"
                cur.execute(
                    self._sql(
                        """
                        DELETE FROM news_perspectives
                        WHERE title LIKE ?
                           OR summary_facts LIKE ?
                           OR author_opinion LIKE ?
                           OR raw_content LIKE ?
                           OR url LIKE ?
                        """
                    ),
                    (pattern, pattern, pattern, pattern, pattern),
                )
                deleted_perspectives += int(cur.rowcount or 0)

                cur.execute(
                    self._sql(
                        """
                        DELETE FROM news_issues
                        WHERE issue_title LIKE ?
                           OR representative_summary LIKE ?
                           OR keywords LIKE ?
                        """
                    ),
                    (pattern, pattern, pattern),
                )
                deleted_issues += int(cur.rowcount or 0)

            if cat:
                cur.execute(
                    self._sql(
                        """
                        DELETE FROM news_issues
                        WHERE category_id IN (
                            SELECT id FROM categories WHERE name = ? OR name LIKE ?
                        )
                        """
                    ),
                    (cat, f"%{cat}%"),
                )
                deleted_issues += int(cur.rowcount or 0)

            if src:
                cur.execute(
                    self._sql(
                        """
                        DELETE FROM news_perspectives
                        WHERE source_id IN (
                            SELECT id FROM sources WHERE name = ? OR name LIKE ?
                        )
                        """
                    ),
                    (src, f"%{src}%"),
                )
                deleted_perspectives += int(cur.rowcount or 0)

            # 관점이 하나도 남지 않은 고아 이슈 정리
            cur.execute(
                self._sql(
                    """
                    DELETE FROM news_issues
                    WHERE id NOT IN (
                        SELECT DISTINCT issue_id FROM news_perspectives WHERE issue_id IS NOT NULL
                    )
                    """
                )
            )
            deleted_issues += int(cur.rowcount or 0)

            conn.commit()
            return {
                "deleted_issues": deleted_issues,
                "deleted_perspectives": deleted_perspectives,
            }
        except Exception:
            rollback_fn = getattr(conn, "rollback", None)
            if callable(rollback_fn):
                try:
                    rollback_fn()
                except Exception:
                    pass
            raise
        finally:
            conn.close()


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    neon_url = os.getenv("DATABASE_URL", "").strip()
    if not neon_url:
        print("[오류] DATABASE_URL이 설정되지 않았습니다. 환경변수 또는 .env를 확인하세요.")
    else:
        res = rebuild_neon_with_unified_db(neon_url, reset_existing=True)
        print("[완료] Neon 초기화 및 통일 스키마 생성 성공:", res)