import contextlib
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
for _p in (
    _ROOT_DIR,
    _THIS_DIR,
    os.path.join(_ROOT_DIR, "crawler"),
    os.path.join(_ROOT_DIR, "crawler", "news"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from mcp.server.mcpserver import MCPServer

from crawler.news.plan_sources_from_request import plan_sources_from_request
from crawler.rss_base_crawler import crawl_multiple_rss_sources
from database import get_db_connection
from sqlite_store import checkpoint_sqlite, get_sqlite_conn, init_sqlite_db
from storage_backend import (
    DEFAULT_SQLITE_PATH,
    delete_news_by_filter,
    fetch_recent_news,
    get_active_storage_backend,
    normalize_storage_backend,
    set_active_storage_backend,
    sync_postgres_to_sqlite as _sync_pg_to_sq,
    sync_sqlite_to_postgres as _sync_sq_to_pg,
)

mcp = MCPServer("news-quiz-mcp")

from QUIZ.quiz_engine import (
    QUIZ_TYPES,
    QuizProjectDBMS,
    format_quiz_for_slack,
    generate_and_save_quiz_with_graph,
)
from project_quiz_mcp import (
    delete_project_quizzes,
    extract_project_quiz_values,
    query_project_quizzes,
)

_QUIZ_DBMS = QuizProjectDBMS(base_dir=os.path.join(_ROOT_DIR, "PROJECT"))


def _server_fetch_articles(keyword: Optional[str], limit: int) -> List[Dict[str, Any]]:
    path = _resolve_sqlite_target()
    res = fetch_recent_news(
        category=keyword or "전체",
        limit=max(limit, 4),
        days=7,
        storage_backend=get_active_storage_backend(),
        sqlite_path=path,
    )
    return list((res or {}).get("articles") or [])[:limit]


def _server_llm_call(prompt: str, max_tokens: int = 1500) -> Optional[str]:
    # news_mcp_server 단독 호출 시에도 동작하도록 slack_llm_bot의 LLM 헬퍼를 지연 로드
    try:
        from slack.slack_llm_bot import _invoke_llm_with_fallback
        from langchain_core.messages import HumanMessage

        out = _invoke_llm_with_fallback(
            messages=[HumanMessage(content=prompt)],
            temperature=0.3,
            max_tokens=max_tokens,
            prefer_local=False,
        )
        return out
    except Exception:
        return None


@mcp.tool()
def create_quiz_with_template(
    keyword: Optional[str] = None,
    question_type: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
    llm_rule: Optional[str] = None,
    limit: int = 4,
) -> str:
    """LLM이 결정한 유형/키워드/규칙으로 RAG 기반 퀴즈를 생성하고 PROJECT/<주제>.json에 저장합니다."""
    q_type = question_type if question_type in QUIZ_TYPES else None
    user_req = llm_rule or f"주제={keyword or '랜덤'}, 유형={q_type or '자동선택'} 퀴즈 생성"
    bundle = generate_and_save_quiz_with_graph(
        user_text=user_req,
        fetch_articles_fn=_server_fetch_articles,
        llm_call_fn=_server_llm_call,
        dbms=_QUIZ_DBMS,
        keyword=keyword,
        question_type=q_type,
        custom_rubric=custom_rubric,
        llm_rule=llm_rule,
        limit=limit,
    )
    return json.dumps(
        {
            "status": "ok",
            "saved_path": bundle["saved_path"],
            "ls_project": bundle["ls_project"],
            "quiz_record": bundle["quiz_record"],
            "formatted_text": format_quiz_for_slack(bundle),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def manage_quiz_project_db(
    action: str = "list",
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    export_path: Optional[str] = None,
    import_path: Optional[str] = None,
    template_style: str = "csat_2col",
) -> str:
    """PROJECT/<주제>.json DBMS의 조회/추출/불러오기/삭제를 수행합니다."""
    act = (action or "list").strip().lower()
    if act == "list":
        return json.dumps({"status": "ok", "topics": _QUIZ_DBMS.list_topics()}, ensure_ascii=False)
    if act == "get":
        items = _QUIZ_DBMS.select_quizzes(topic=topic, quiz_id=quiz_id)
        return json.dumps({"status": "ok", "count": len(items), "items": items}, ensure_ascii=False)
    if act == "export":
        out_file = export_path or os.path.join(_ROOT_DIR, "PROJECT", "_export_workbook.json")
        saved = _QUIZ_DBMS.export_bundle(
            export_path=out_file,
            topics=[topic] if topic else None,
            template_style=template_style,
        )
        return json.dumps({"status": "ok", "export_path": saved}, ensure_ascii=False)
    if act == "import" and import_path:
        cnt = _QUIZ_DBMS.import_bundle(import_path)
        return json.dumps({"status": "ok", "imported_count": cnt}, ensure_ascii=False)
    if act == "delete" and quiz_id:
        ok = _QUIZ_DBMS.delete_quiz(quiz_id)
        return json.dumps({"status": "ok" if ok else "not_found", "deleted": ok}, ensure_ascii=False)
    return json.dumps({"status": "error", "message": f"지원하지 않는 action: {action}"}, ensure_ascii=False)


def _resolve_sqlite_target(sqlite_path: Optional[str] = None) -> str:
    raw = (sqlite_path or os.getenv("NEWS_SQLITE_PATH") or DEFAULT_SQLITE_PATH).strip()
    if not os.path.isabs(raw) and not os.path.exists(raw):
        candidate = os.path.join(_ROOT_DIR, "SQLITE", os.path.basename(raw))
        if os.path.exists(candidate):
            raw = candidate
    return os.path.abspath(raw)


@mcp.tool()
def set_storage_backend(storage_backend: str) -> str:
    """저장소 백엔드(postgres 또는 sqlite)를 변경합니다."""
    updated = set_active_storage_backend(storage_backend)
    return json.dumps(
        {
            "status": "ok",
            "STORAGE_BACKEND": updated,
            "sqlite_path": _resolve_sqlite_target() if updated == "sqlite" else None,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def run_rss_sources(
    sources_config: List[Dict[str, Any]],
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """추론된 sources_config와 limit, storage_mode로 crawl_multiple_rss_sources를 실행합니다."""
    path = _resolve_sqlite_target(sqlite_path)
    total = crawl_multiple_rss_sources(
        sources_config=sources_config,
        limit=limit,
        storage_mode=storage_mode,
        sqlite_path=path,
    )
    return json.dumps({"processed_total": total}, ensure_ascii=False)


@mcp.tool()
def run_rss_by_request(
    request_text: str,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """자연어 요청을 해석해 요청 맞춤형 sources_config와 limit를 구성하고 crawl_multiple_rss_sources를 실행합니다."""
    try:
        sq_path = _resolve_sqlite_target(sqlite_path)

        with contextlib.redirect_stdout(sys.stderr):
            planned = plan_sources_from_request(
                request_text=request_text,
                storage_mode=storage_mode,
                sqlite_path=sq_path,
            )
            configs = planned.get("configs") or []
            effective_mode = planned.get("storage_mode") or storage_mode

            total_processed = crawl_multiple_rss_sources(
                sources_config=configs,
                limit=planned.get("default_limit"),
                storage_mode=effective_mode,
                sqlite_path=sq_path,
            )

        payload = {
            "request_text": request_text,
            "storage_mode": effective_mode,
            "planned_sources": [
                {
                    "source_name": c["source_name"],
                    "category": c["category"],
                    "limit": c.get("limit"),
                    "rss_urls": c["rss_urls"],
                }
                for c in configs
            ],
            "total_processed": total_processed,
        }
        return json.dumps(payload, ensure_ascii=False)
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        raise RuntimeError(f"run_rss_by_request 실패 ({type(e).__name__}): {e}") from e


@mcp.tool()
def export_sqlite_file(sqlite_path: Optional[str] = None) -> str:
    """SQLite DB 파일(news_store.sqlite)의 경로와 파일 정보를 확인해 다운로드용 메타데이터를 반환합니다."""
    abs_path = _resolve_sqlite_target(sqlite_path)
    if not os.path.isfile(abs_path):
        return json.dumps(
            {
                "status": "error",
                "message": f"SQLite 파일을 찾을 수 없습니다: {abs_path}",
                "file_path": abs_path,
            },
            ensure_ascii=False,
        )

    checkpoint_sqlite(abs_path)
    stat = os.stat(abs_path)
    return json.dumps(
        {
            "status": "ok",
            "file_path": abs_path,
            "filename": os.path.basename(abs_path),
            "size_bytes": stat.st_size,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def get_storage_status(sqlite_path: Optional[str] = None) -> str:
    """현재 활성 저장소 모드와 SQLite / Postgres 연결 및 파일 상태를 반환합니다."""
    active_mode = get_active_storage_backend()
    target_sqlite = _resolve_sqlite_target(sqlite_path)

    sqlite_info: Dict[str, Any] = {
        "path": target_sqlite,
        "exists": os.path.isfile(target_sqlite),
        "size_bytes": 0,
        "updated_at": None,
    }
    if sqlite_info["exists"]:
        st = os.stat(target_sqlite)
        sqlite_info["size_bytes"] = st.st_size
        sqlite_info["updated_at"] = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

    db_url = (os.getenv("DATABASE_URL") or "").strip()
    postgres_info: Dict[str, Any] = {
        "configured": bool(db_url),
        "connected": False,
        "error": None,
    }
    if db_url:
        try:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("SELECT 1;")
            cur.fetchone()
            cur.close()
            conn.close()
            postgres_info["connected"] = True
        except Exception as e:
            postgres_info["error"] = str(e)

    return json.dumps(
        {
            "status": "ok",
            "active_backend": active_mode,
            "sqlite": sqlite_info,
            "postgres": postgres_info,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def get_storage_stats(
    target_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """현재 또는 지정된 저장소(sqlite / postgres)의 기사 통계(총 건수, 언론사별/분야별 건수, 최근 수집 시각)를 반환합니다."""
    active_mode = get_active_storage_backend()
    if target_backend and str(target_backend).strip():
        chosen_mode = normalize_storage_backend(target_backend)
    else:
        chosen_mode = active_mode

    if chosen_mode == "sqlite":
        db_file = _resolve_sqlite_target(sqlite_path)
        if not os.path.isfile(db_file):
            return json.dumps(
                {
                    "status": "unavailable",
                    "backend": "sqlite",
                    "active_backend": active_mode,
                    "message": "SQLite 저장소가 아직 준비되지 않았어요.",
                },
                ensure_ascii=False,
            )

        conn = get_sqlite_conn(db_path=db_file, read_only=True)
        cur = conn.cursor()
        try:
            cur.execute("SELECT COUNT(*) FROM news_perspectives;")
            total_count = int(cur.fetchone()[0] or 0)

            cur.execute(
                """
                SELECT COALESCE(s.name, '미상') AS src, COUNT(*) AS cnt
                FROM news_perspectives p
                LEFT JOIN sources s ON p.source_id = s.id
                GROUP BY src
                ORDER BY cnt DESC
                LIMIT 5;
                """
            )
            by_source = [{"name": r[0], "count": int(r[1])} for r in cur.fetchall()]

            cur.execute(
                """
                SELECT COALESCE(c.name, '미분류') AS cat, COUNT(*) AS cnt
                FROM news_perspectives p
                LEFT JOIN news_issues i ON p.issue_id = i.id
                LEFT JOIN categories c ON i.category_id = c.id
                GROUP BY cat
                ORDER BY cnt DESC
                LIMIT 5;
                """
            )
            by_category = [{"name": r[0], "count": int(r[1])} for r in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    MIN(COALESCE(published_at, created_at)),
                    MAX(COALESCE(published_at, created_at))
                FROM news_perspectives;
                """
            )
            oldest_at, latest_at = cur.fetchone()
        finally:
            cur.close()
            conn.close()

        return json.dumps(
            {
                "status": "ok",
                "backend": "sqlite",
                "active_backend": active_mode,
                "total_count": total_count,
                "by_source": by_source,
                "by_category": by_category,
                "latest_published_at": str(latest_at) if latest_at else None,
                "oldest_published_at": str(oldest_at) if oldest_at else None,
            },
            ensure_ascii=False,
        )

    db_url = (os.getenv("DATABASE_URL") or "").strip()
    if not db_url:
        return json.dumps(
            {
                "status": "unavailable",
                "backend": "postgres",
                "active_backend": active_mode,
                "message": "Neon DB(PostgreSQL) 연결 정보가 설정되지 않았어요.",
            },
            ensure_ascii=False,
        )

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        try:
            cur.execute("SELECT COUNT(*) FROM news_perspectives;")
            total_count = int(cur.fetchone()[0] or 0)

            cur.execute(
                """
                SELECT COALESCE(s.name, '미상') AS src, COUNT(*) AS cnt
                FROM news_perspectives p
                LEFT JOIN sources s ON p.source_id = s.id
                GROUP BY src
                ORDER BY cnt DESC
                LIMIT 5;
                """
            )
            by_source = [{"name": r[0], "count": int(r[1])} for r in cur.fetchall()]

            cur.execute(
                """
                SELECT COALESCE(c.name, '미분류') AS cat, COUNT(*) AS cnt
                FROM news_perspectives p
                LEFT JOIN news_issues i ON p.issue_id = i.id
                LEFT JOIN categories c ON i.category_id = c.id
                GROUP BY cat
                ORDER BY cnt DESC
                LIMIT 5;
                """
            )
            by_category = [{"name": r[0], "count": int(r[1])} for r in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    MIN(COALESCE(published_at::text, created_at::text)),
                    MAX(COALESCE(published_at::text, created_at::text))
                FROM news_perspectives;
                """
            )
            oldest_at, latest_at = cur.fetchone()
        finally:
            cur.close()
            conn.close()

        return json.dumps(
            {
                "status": "ok",
                "backend": "postgres",
                "active_backend": active_mode,
                "total_count": total_count,
                "by_source": by_source,
                "by_category": by_category,
                "oldest_published_at": str(oldest_at) if oldest_at else None,
                "latest_published_at": str(latest_at) if latest_at else None,
            },
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {
                "status": "error",
                "backend": "postgres",
                "active_backend": active_mode,
                "message": f"Neon DB 조회 실패: {e}",
            },
            ensure_ascii=False,
        )


@mcp.tool()
def sync_sqlite_to_postgres(
    limit: Optional[int] = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """로컬 SQLite(news_store.sqlite)의 기사를 Neon DB(PostgreSQL)로 동기화합니다."""
    result = _sync_sq_to_pg(limit=limit, sqlite_path=_resolve_sqlite_target(sqlite_path))
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def sync_postgres_to_sqlite(
    limit: Optional[int] = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """Neon DB(PostgreSQL)의 기사를 로컬 SQLite(news_store.sqlite)로 동기화합니다."""
    result = _sync_pg_to_sq(limit=limit, sqlite_path=_resolve_sqlite_target(sqlite_path))
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def delete_news_records(
    source: Optional[str] = None,
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    order: str = "newest",
    delete_all: bool = False,
    target_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """언론사, 분야, 키워드, 기간(days), 건수(limit, newest/oldest) 또는 전체 조건으로 저장된 뉴스를 삭제합니다."""
    result = delete_news_by_filter(
        source=source,
        category=category,
        keyword=keyword,
        days=days,
        limit=limit,
        order=order,
        delete_all=delete_all,
        target_backend=target_backend,
        sqlite_path=_resolve_sqlite_target(sqlite_path),
    )
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def get_recent_news_for_quiz(
    category: str = "경제",
    limit: int = 3,
    keyword: Optional[str] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> str:
    """최근 뉴스 데이터를 조회합니다."""
    path = _resolve_sqlite_target(sqlite_path)
    effective_cat = keyword.strip() if (keyword and keyword.strip()) else category
    result = fetch_recent_news(
        category=effective_cat,
        limit=limit,
        days=7,
        storage_backend=storage_backend,
        sqlite_path=path,
    )
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def list_project_quiz_jsons(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: int = 20,
) -> str:
    """PROJECT/ 폴더의 퀴즈 JSON 파일 및 records 항목을 조회합니다."""
    res = query_project_quizzes(
        topic=topic,
        quiz_id=quiz_id,
        keyword_in_text=keyword,
        limit=limit,
    )
    return json.dumps({"status": "ok", **res}, ensure_ascii=False)


@mcp.tool()
def delete_project_quiz_items(
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
    delete_file: bool = False,
    dry_run: bool = False,
    delete_all: bool = False,
) -> str:
    """PROJECT/ 폴더에서 quiz_id, topic 또는 delete_all 기준으로 퀴즈 항목(또는 파일)을 삭제합니다."""
    res = delete_project_quizzes(
        quiz_id=quiz_id,
        topic=topic,
        delete_entire_topic_file=delete_file,
        dry_run=dry_run,
        delete_all=delete_all,
    )
    return json.dumps({"status": "ok", **res}, ensure_ascii=False)

@mcp.tool()
def extract_project_quiz_fields(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    fields: Optional[List[str]] = None,
    save_to_file: bool = True,
    output_path: Optional[str] = None,
    limit: int = 100,
) -> str:
    """PROJECT/ 퀴즈 JSON에서 조건에 맞는 전체 JSON 레코드를 추출하고 .json 파일로 저장합니다."""
    res = extract_project_quiz_values(
        fields=fields,
        topic=topic,
        quiz_id=quiz_id,
        limit=limit,
        save_to_file=save_to_file,
        output_path=output_path,
    )
    return json.dumps({"status": "ok", **res}, ensure_ascii=False)

if __name__ == "__main__":
    current_backend = get_active_storage_backend()
    if current_backend == "postgres" and os.getenv("DATABASE_URL"):
        from database import init_db

        init_db()
    elif current_backend == "sqlite":
        init_sqlite_db(_resolve_sqlite_target())

    mcp.run(transport="stdio")