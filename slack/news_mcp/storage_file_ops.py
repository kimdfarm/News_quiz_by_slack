from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from database import UnifiedDatabase
from NEWS.crawler.sqlite_store import DEFAULT_SQLITE_PATH, init_sqlite_db

logger = logging.getLogger(__name__)


def _parse_json_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if v is not None and str(v).strip()]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if v is not None and str(v).strip()]
        except Exception:
            pass
        return [x.strip() for x in s.split(",") if x.strip()]
    return [str(value).strip()] if str(value).strip() else []


def _parse_json_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def extract_perspectives_from_sqlite(db_path: str) -> list[dict[str, Any]]:
    """SQLite DB에서 이슈 및 기자 관점 레코드를 추출합니다."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"SQLite 파일을 찾을 수 없습니다: {db_path}")

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        required = {"news_issues", "news_perspectives"}
        if not required.issubset(tables):
            raise ValueError(
                f"필수 테이블({sorted(required)})이 누락되었습니다. 현재 테이블: {sorted(tables)}"
            )

        has_categories = "categories" in tables
        has_sources = "sources" in tables

        sql = f"""
            SELECT
                p.id AS perspective_id,
                p.issue_id,
                p.source_id,
                p.title,
                p.author_name,
                p.url,
                p.summary_facts,
                p.author_opinion,
                p.stance_type,
                p.raw_content,
                p.content_hash,
                p.thumbnail_url,
                p.processing_status,
                p.model_version,
                p.metadata,
                p.published_at,
                p.created_at,
                i.issue_title,
                i.representative_summary,
                i.category_id,
                i.keywords AS issue_keywords,
                i.issue_hash,
                {"c.name AS category_name" if has_categories else "NULL AS category_name"},
                {"s.name AS source_name" if has_sources else "NULL AS source_name"}
            FROM news_perspectives p
            JOIN news_issues i ON p.issue_id = i.id
            {"LEFT JOIN categories c ON i.category_id = c.id" if has_categories else ""}
            {"LEFT JOIN sources s ON p.source_id = s.id" if has_sources else ""}
            ORDER BY p.id ASC
        """
        rows = [dict(r) for r in cur.execute(sql).fetchall()]

        records: list[dict[str, Any]] = []
        for row in rows:
            meta = _parse_json_dict(row.get("metadata"))
            keywords = _parse_json_list(row.get("issue_keywords")) or _parse_json_list(meta.get("keywords"))
            summary = (
                row.get("summary_facts")
                or row.get("representative_summary")
                or meta.get("summary")
                or ""
            )
            records.append({
                "perspective_id": row.get("perspective_id"),
                "issue_id": row.get("issue_id"),
                "issue_title": row.get("issue_title") or row.get("title") or "",
                "representative_summary": row.get("representative_summary") or summary,
                "issue_hash": row.get("issue_hash") or "",
                "category": row.get("category_name") or meta.get("category") or "종합",
                "source": row.get("source_name") or meta.get("source") or "기타언론",
                "keywords": keywords,
                "title": row.get("title") or "",
                "author_name": row.get("author_name") or "",
                "url": row.get("url") or "",
                "summary": summary,
                "summary_facts": row.get("summary_facts") or summary,
                "author_opinion": row.get("author_opinion") or "",
                "stance_type": row.get("stance_type") or "neutral",
                "content": row.get("raw_content") or "",
                "raw_content": row.get("raw_content") or "",
                "content_hash": row.get("content_hash") or "",
                "thumbnail_url": row.get("thumbnail_url") or "",
                "processing_status": row.get("processing_status") or "completed",
                "model_version": row.get("model_version") or "",
                "metadata": meta,
                "published_at": row.get("published_at") or "",
                "created_at": row.get("created_at") or "",
            })
        return records
    except Exception as exc:
        logger.exception("SQLite 레코드 추출 실패 (%s): %s", db_path, exc)
        raise
    finally:
        if conn is not None:
            conn.close()


def _get_local_sqlite_db(sqlite_path: Optional[str] = None) -> UnifiedDatabase:
    """로컬 SQLite 전용 UnifiedDatabase 인스턴스를 반환하고 스키마를 초기화합니다."""
    target_path = init_sqlite_db(sqlite_path or DEFAULT_SQLITE_PATH)
    db = UnifiedDatabase(db_url=target_path, sqlite_path=target_path)
    db.backend = "sqlite"
    db.sqlite_path = target_path
    db.db_path = target_path
    db.db_url = target_path
    db.init_db()
    return db


def _fetch_existing_sqlite_urls(db: UnifiedDatabase) -> set[str]:
    """대상 로컬 SQLite에 이미 저장된 기사 URL 집합을 한 번에 조회합니다."""
    existing: set[str] = set()
    conn = None
    try:
        conn = db._connect_sqlite()
        cur = conn.cursor()
        cur.execute(
            "SELECT url FROM news_perspectives WHERE url IS NOT NULL AND TRIM(url) != ''"
        )
        for row in cur.fetchall() or []:
            val = row["url"] if isinstance(row, dict) else row[0]
            if val and str(val).strip():
                existing.add(str(val).strip())
    except Exception as exc:
        logger.warning("기존 SQLite URL 조회 실패: %s", exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return existing


def import_sqlite_into_local_sqlite(
    source_sqlite_path: str,
    target_sqlite_path: Optional[str] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> dict[str, int]:
    """업로드된 SQLite 파일의 레코드를 URL 중복 확인 후 로컬 SQLite에 적재합니다."""
    db = _get_local_sqlite_db(target_sqlite_path)

    if callable(on_status):
        on_status("📂 SQLite 파일에서 뉴스 데이터를 추출하는 중이에요...")
    records = extract_perspectives_from_sqlite(source_sqlite_path)
    total = len(records)

    existing_urls = _fetch_existing_sqlite_urls(db)
    seen_in_batch: set[str] = set()

    if callable(on_status):
        on_status(f"💾 로컬 SQLite(`{db.sqlite_path}`)에 총 {total}건 적재를 시작합니다...")

    saved = 0
    skipped_dup = 0
    for idx, rec in enumerate(records, start=1):
        url = str(rec.get("url") or "").strip()
        if url and (url in existing_urls or url in seen_in_batch):
            skipped_dup += 1
            continue

        db.save_news_article(rec)
        saved += 1
        if url:
            seen_in_batch.add(url)

        if callable(on_status) and (idx == 1 or idx % 50 == 0 or idx == total):
            on_status(
                f"📥 진행 중: {idx}/{total}건 (신규 저장 {saved}건, 중복 스킵 {skipped_dup}건)"
            )

    return {
        "extracted": total,
        "saved": saved,
        "merged": 0,
        "skipped_duplicate_url": skipped_dup,
    }


def _is_json_file(filename: str, mimetype: str = "") -> bool:
    name_l = (filename or "").lower()
    mime_l = (mimetype or "").lower()
    return name_l.endswith(".json") or "json" in mime_l


def _download_slack_file(file_info: dict[str, Any], bot_token: str) -> str:
    url = (
        file_info.get("url_private_download")
        or file_info.get("url_private")
        or ""
    ).strip()
    if not url:
        raise ValueError("Slack 파일 다운로드 URL이 없습니다.")

    filename = file_info.get("name") or "slack_upload"
    suffix = Path(filename).suffix or ".bin"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = tmp.name
    tmp.close()

    headers = {}
    if bot_token:
        headers["Authorization"] = f"Bearer {bot_token}"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        Path(tmp_path).write_bytes(resp.read())
    return tmp_path


def process_slack_files(
    files: list[dict[str, Any]],
    target_db: Any = None,
    bot_token: Optional[str] = None,
    quiz_importer: Optional[Callable[[str], Any]] = None,
    say: Any = None,
    sqlite_path: Optional[str] = None,
) -> list[str]:
    """Slack 첨부파일(.sqlite / .json)을 내려받아 로컬 SQLite 또는 퀴즈 로더로 반영합니다."""
    if not files:
        return []

    if say is None and callable(target_db):
        say = target_db

    def _emit_status(msg: str) -> None:
        if callable(say):
            try:
                say(text=msg)
            except Exception:
                pass

    token = (bot_token or os.getenv("SLACK_BOT_TOKEN") or "").strip()
    results: list[str] = []

    for f in files:
        fname = f.get("name") or "unknown"
        mimetype = f.get("mimetype") or ""
        local_path: Optional[str] = None
        try:
            local_path = _download_slack_file(f, token)
            if _is_json_file(fname, mimetype):
                if quiz_importer is not None:
                    quiz_importer(local_path)
                    results.append(f"JSON 퀴즈 반영 완료: {fname}")
                else:
                    results.append(f"JSON 파일 수신됨(importer 미설정): {fname}")
            else:
                summary = import_sqlite_into_local_sqlite(
                    source_sqlite_path=local_path,
                    target_sqlite_path=sqlite_path,
                    on_status=_emit_status,
                )
                results.append(
                    f"✅ 로컬 SQLite 반영 완료({fname}): 추출 {summary['extracted']}건 / "
                    f"신규 저장 {summary['saved']}건 / 중복 스킵 {summary['skipped_duplicate_url']}건"
                )
        except Exception as exc:
            logger.exception("Slack 파일 처리 실패 (%s): %s", fname, exc)
            results.append(f"❌ 파일 처리 실패({fname}): {exc}")
        finally:
            if local_path and os.path.exists(local_path):
                try:
                    os.remove(local_path)
                except OSError:
                    pass

    if callable(say) and results:
        say(text="\n".join(results))

    return results


def handle_delete_news_action(
    payload: Optional[dict[str, Any]] = None,
    delete_fn: Optional[Callable[..., Any]] = None,
    *,
    user_text: str = "",
    chosen: Optional[dict[str, Any]] = None,
    say: Any = None,
    mcp_tools: Any = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """로컬 SQLite 통일 스키마(news_issues / news_perspectives) 기준으로 레코드를 삭제합니다."""
    raw_payload: dict[str, Any] = dict(payload or {})
    if isinstance(chosen, dict):
        nested_args = chosen.get("arguments") or chosen.get("args") or chosen
        if isinstance(nested_args, dict):
            for key in ("issue_ids", "perspective_ids", "urls", "keywords"):
                if not raw_payload.get(key) and nested_args.get(key):
                    raw_payload[key] = nested_args[key]
            if not raw_payload.get("keywords") and user_text.strip():
                raw_payload["keywords"] = [user_text.strip()]

    issue_ids = raw_payload.get("issue_ids") or []
    perspective_ids = raw_payload.get("perspective_ids") or []
    urls = raw_payload.get("urls") or []
    keywords = raw_payload.get("keywords") or []

    if delete_fn is not None:
        res = delete_fn(
            issue_ids=issue_ids,
            perspective_ids=perspective_ids,
            urls=urls,
            keywords=keywords,
        )
        msg = f"삭제 처리 완료: {res}"
        if callable(say):
            say(text=msg)
        return msg

    db = _get_local_sqlite_db(sqlite_path)
    conn = db._connect_sqlite()
    deleted_perspectives = 0
    deleted_issues = 0
    try:
        cur = conn.cursor()

        for pid in perspective_ids:
            cur.execute("DELETE FROM news_perspectives WHERE id = ?", (int(pid),))
            if cur.rowcount and cur.rowcount > 0:
                deleted_perspectives += int(cur.rowcount)

        for u in urls:
            cur.execute("DELETE FROM news_perspectives WHERE url = ?", (str(u).strip(),))
            if cur.rowcount and cur.rowcount > 0:
                deleted_perspectives += int(cur.rowcount)

        for iid in issue_ids:
            cur.execute("DELETE FROM news_issues WHERE id = ?", (int(iid),))
            if cur.rowcount and cur.rowcount > 0:
                deleted_issues += int(cur.rowcount)

        for kw in keywords:
            k = str(kw).strip()
            if not k:
                continue
            pattern = f"%{k}%"
            cur.execute(
                """
                DELETE FROM news_issues
                WHERE issue_title LIKE ?
                   OR representative_summary LIKE ?
                   OR keywords LIKE ?
                """,
                (pattern, pattern, pattern),
            )
            if cur.rowcount and cur.rowcount > 0:
                deleted_issues += int(cur.rowcount)

        conn.commit()
        msg = (
            f"삭제 완료 — 삭제된 이슈: {deleted_issues}건, "
            f"직접 삭제된 관점: {deleted_perspectives}건 (이슈 삭제 시 하위 관점 자동 정리)"
        )
        if callable(say):
            say(text=msg)
        return msg
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.exception("뉴스 삭제 액션 실패: %s", exc)
        err_msg = f"삭제 중 오류 발생: {exc}"
        if callable(say):
            say(text=err_msg)
        return err_msg
    finally:
        conn.close()


if __name__ == "__main__":
    initialized = init_sqlite_db()
    print(f"[완료] 로컬 SQLite 초기화 완료: {initialized}")