import json
from typing import Any, Dict, List, Optional

from database import get_db_connection
from NEWS.core.storage_state import resolve_target_backend
from NEWS.crawler.sqlite_store import DEFAULT_SQLITE_PATH, get_sqlite_conn


def _normalize_keywords(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(k).strip() for k in raw if str(k).strip()]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(k).strip() for k in parsed if str(k).strip()]
        except Exception:
            pass
        return [raw.strip()]
    return []


def _normalize_metadata(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _format_dt(val: Any) -> Optional[str]:
    if val is None:
        return None
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return str(val)


def _load_issues_from_postgres(
    limit: Optional[int] = None,
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    include_raw_content: bool = True,
) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        where_clauses: List[str] = []
        params: List[Any] = []

        clean_cat = (category or "").strip()
        if clean_cat and clean_cat != "전체":
            where_clauses.append("c.name = %s")
            params.append(clean_cat)

        clean_kw = (keyword or "").strip()
        if clean_kw:
            kw_pat = f"%{clean_kw}%"
            where_clauses.append(
                "(i.issue_title LIKE %s OR COALESCE(i.representative_summary, '') LIKE %s "
                "OR COALESCE(i.keywords::text, '') LIKE %s "
                "OR EXISTS ("
                "  SELECT 1 FROM news_perspectives p2 "
                "  WHERE p2.issue_id = i.id "
                "    AND (p2.title LIKE %s OR COALESCE(p2.summary_facts, '') LIKE %s OR COALESCE(p2.author_opinion, '') LIKE %s)"
                "))"
            )
            params.extend([kw_pat, kw_pat, kw_pat, kw_pat, kw_pat, kw_pat])

        clean_src = (source or "").strip()
        if clean_src and clean_src != "전체":
            where_clauses.append(
                "EXISTS ("
                "  SELECT 1 FROM news_perspectives p3 "
                "  LEFT JOIN sources s3 ON s3.id = p3.source_id "
                "  WHERE p3.issue_id = i.id AND (s3.name = %s OR s3.name LIKE %s)"
                ")"
            )
            params.extend([clean_src, f"{clean_src}/%"])

        if days is not None and int(days) > 0:
            where_clauses.append(
                "COALESCE(i.published_at, i.created_at) >= NOW() - (%s || ' days')::interval"
            )
            params.append(int(days))

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        limit_sql = ""
        if limit is not None and int(limit) > 0:
            limit_sql = " LIMIT %s"
            params.append(int(limit))

        cur.execute(
            f"""
            SELECT i.id, i.issue_title, i.representative_summary, i.keywords, i.published_at,
                   c.name AS category_name
            FROM news_issues i
            LEFT JOIN categories c ON c.id = i.category_id
            {where_sql}
            ORDER BY i.id DESC{limit_sql};
            """,
            params,
        )
        issue_rows = cur.fetchall()
        issues: List[Dict[str, Any]] = []

        raw_col = "p.raw_content" if include_raw_content else "NULL AS raw_content"
        for row in issue_rows:
            issue_id = row[0]
            cur.execute(
                f"""
                SELECT p.id, p.title, p.author_name, p.url, p.summary_facts,
                       p.author_opinion, p.stance_type, p.metadata, p.published_at,
                       s.name AS source_name, p.processing_status, {raw_col}
                FROM news_perspectives p
                LEFT JOIN sources s ON s.id = p.source_id
                WHERE p.issue_id = %s
                ORDER BY p.id ASC;
                """,
                (issue_id,),
            )
            perspectives = [
                {
                    "id": p[0],
                    "title": p[1],
                    "author_name": p[2],
                    "url": p[3],
                    "summary_facts": p[4],
                    "author_opinion": p[5],
                    "stance_type": p[6],
                    "metadata": _normalize_metadata(p[7]),
                    "published_at": _format_dt(p[8]),
                    "source_name": p[9],
                    "processing_status": p[10],
                    "raw_content": p[11] if include_raw_content else None,
                }
                for p in cur.fetchall()
            ]
            issues.append({
                "issue_id": issue_id,
                "title": row[1],
                "category": row[5],
                "summary": row[2],
                "keywords": _normalize_keywords(row[3]),
                "published_at": _format_dt(row[4]),
                "perspectives": perspectives,
            })

        return issues
    finally:
        cur.close()
        conn.close()


def _load_issues_from_sqlite(
    limit: Optional[int] = None,
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    include_raw_content: bool = True,
    db_path: str = DEFAULT_SQLITE_PATH,
) -> List[Dict[str, Any]]:
    conn = get_sqlite_conn(db_path=db_path, read_only=True)
    cur = conn.cursor()
    try:
        where_clauses: List[str] = []
        params: List[Any] = []

        clean_cat = (category or "").strip()
        if clean_cat and clean_cat != "전체":
            where_clauses.append("c.name = ?")
            params.append(clean_cat)

        clean_kw = (keyword or "").strip()
        if clean_kw:
            kw_pat = f"%{clean_kw}%"
            where_clauses.append(
                "(i.issue_title LIKE ? OR COALESCE(i.representative_summary, '') LIKE ? "
                "OR COALESCE(i.keywords, '') LIKE ? "
                "OR EXISTS ("
                "  SELECT 1 FROM news_perspectives p2 "
                "  WHERE p2.issue_id = i.id "
                "    AND (p2.title LIKE ? OR COALESCE(p2.summary_facts, '') LIKE ? OR COALESCE(p2.author_opinion, '') LIKE ?)"
                "))"
            )
            params.extend([kw_pat, kw_pat, kw_pat, kw_pat, kw_pat, kw_pat])

        clean_src = (source or "").strip()
        if clean_src and clean_src != "전체":
            where_clauses.append(
                "EXISTS ("
                "  SELECT 1 FROM news_perspectives p3 "
                "  LEFT JOIN sources s3 ON s3.id = p3.source_id "
                "  WHERE p3.issue_id = i.id AND (s3.name = ? OR s3.name LIKE ?)"
                ")"
            )
            params.extend([clean_src, f"{clean_src}/%"])

        if days is not None and int(days) > 0:
            where_clauses.append(
                "COALESCE(i.published_at, i.created_at) >= datetime('now', ?)"
            )
            params.append(f"-{int(days)} days")

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        limit_sql = ""
        if limit is not None and int(limit) > 0:
            limit_sql = " LIMIT ?"
            params.append(int(limit))

        cur.execute(
            f"""
            SELECT i.id, i.issue_title, i.representative_summary, i.keywords, i.published_at,
                   c.name AS category_name
            FROM news_issues i
            LEFT JOIN categories c ON c.id = i.category_id
            {where_sql}
            ORDER BY i.id DESC{limit_sql};
            """,
            params,
        )
        issues: List[Dict[str, Any]] = []
        raw_col = "p.raw_content" if include_raw_content else "NULL AS raw_content"
        for row in cur.fetchall():
            issue_id = row["id"]
            cur.execute(
                f"""
                SELECT p.id, p.title, p.author_name, p.url, p.summary_facts,
                       p.author_opinion, p.stance_type, p.metadata, p.published_at,
                       s.name AS source_name, p.processing_status, {raw_col}
                FROM news_perspectives p
                LEFT JOIN sources s ON s.id = p.source_id
                WHERE p.issue_id = ?
                ORDER BY p.id ASC;
                """,
                (issue_id,),
            )
            perspectives = [
                {
                    "id": p["id"],
                    "title": p["title"],
                    "author_name": p["author_name"],
                    "url": p["url"],
                    "summary_facts": p["summary_facts"],
                    "author_opinion": p["author_opinion"],
                    "stance_type": p["stance_type"],
                    "metadata": _normalize_metadata(p["metadata"]),
                    "published_at": _format_dt(p["published_at"]),
                    "source_name": p["source_name"],
                    "processing_status": p["processing_status"],
                    "raw_content": p["raw_content"] if include_raw_content else None,
                }
                for p in cur.fetchall()
            ]
            issues.append({
                "issue_id": issue_id,
                "title": row["issue_title"],
                "category": row["category_name"],
                "summary": row["representative_summary"],
                "keywords": _normalize_keywords(row["keywords"]),
                "published_at": _format_dt(row["published_at"]),
                "perspectives": perspectives,
            })
        return issues
    finally:
        cur.close()
        conn.close()


def load_issues_with_perspectives(
    limit: Optional[int] = None,
    db_path: str = DEFAULT_SQLITE_PATH,
    storage_backend: Optional[str] = None,
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    include_raw_content: bool = True,
) -> List[Dict[str, Any]]:
    """이슈별 요약·키워드와 기자별 관점·원문·출처·URL을 조회합니다."""
    mode = resolve_target_backend(storage_backend)
    if mode == "sqlite":
        return _load_issues_from_sqlite(
            limit=limit,
            category=category,
            keyword=keyword,
            source=source,
            days=days,
            include_raw_content=include_raw_content,
            db_path=db_path,
        )
    return _load_issues_from_postgres(
        limit=limit,
        category=category,
        keyword=keyword,
        source=source,
        days=days,
        include_raw_content=include_raw_content,
    )