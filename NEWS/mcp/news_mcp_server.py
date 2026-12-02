import os
import sqlite3
from typing import Any, Dict, Optional

from database import get_db_connection
from NEWS.core.storage_backend import (
    _resolve_sqlite_path,
    delete_news_by_filter,
    fetch_recent_news,
    import_sqlite_file_data,
    sync_postgres_to_sqlite,
    sync_sqlite_to_postgres,
    validate_sqlite_file_schema,
)
from NEWS.core.storage_state import (
    get_active_storage_backend,
    set_active_storage_backend,
)
from NEWS.crawler.plan_sources_from_request import (
    execute_rss_request,
    plan_sources_from_request,
)
from NEWS.crawler.rss_sources import load_press_rss_map
from NEWS.crawler.schedule import (
    ensure_schedule_plan,
    get_core_rss_schedule_status,
    plan_rss_schedule as _core_plan_rss_schedule,
    start_core_rss_schedule,
    stop_core_rss_schedule,
)
from NEWS.crawler.server_reader import load_issues_with_perspectives
from NEWS.router.tool_rag_router import retrieve_top_tools

try:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass

mcp = _MCPServerClass("core-news-mcp")


def _collect_sqlite_stats(db_file: str) -> Dict[str, Any]:
    if not os.path.isfile(db_file):
        return {
            "exists": False,
            "path": db_file,
            "perspective_count": 0,
            "issue_count": 0,
            "by_source": [],
            "by_category": [],
        }

    conn = sqlite3.connect(f"file:{os.path.abspath(db_file)}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM news_perspectives;")
        perspective_count = int(cur.fetchone()[0] or 0)

        cur.execute("SELECT COUNT(*) FROM news_issues;")
        issue_count = int(cur.fetchone()[0] or 0)

        cur.execute(
            """
            SELECT COALESCE(s.name, '미상') AS source_name, COUNT(*) AS cnt
            FROM news_perspectives p
            LEFT JOIN sources s ON s.id = p.source_id
            GROUP BY COALESCE(s.name, '미상')
            ORDER BY cnt DESC;
            """
        )
        by_source = [
            {"source": r["source_name"], "count": int(r["cnt"] or 0)}
            for r in cur.fetchall()
        ]

        cur.execute(
            """
            SELECT COALESCE(c.name, '미분류') AS category_name, COUNT(*) AS cnt
            FROM news_perspectives p
            LEFT JOIN news_issues i ON i.id = p.issue_id
            LEFT JOIN categories c ON c.id = i.category_id
            GROUP BY COALESCE(c.name, '미분류')
            ORDER BY cnt DESC;
            """
        )
        by_category = [
            {"category": r["category_name"], "count": int(r["cnt"] or 0)}
            for r in cur.fetchall()
        ]

        return {
            "exists": True,
            "path": db_file,
            "perspective_count": perspective_count,
            "issue_count": issue_count,
            "by_source": by_source,
            "by_category": by_category,
        }
    finally:
        cur.close()
        conn.close()


def _collect_postgres_stats() -> Dict[str, Any]:
    db_url = (os.getenv("DATABASE_URL") or "").strip()
    if not db_url:
        return {
            "available": False,
            "perspective_count": 0,
            "issue_count": 0,
            "by_source": [],
            "by_category": [],
            "message": "DATABASE_URL 환경변수가 설정되지 않았습니다.",
        }

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM news_perspectives;")
        perspective_count = int((cur.fetchone() or [0])[0] or 0)

        cur.execute("SELECT COUNT(*) FROM news_issues;")
        issue_count = int((cur.fetchone() or [0])[0] or 0)

        cur.execute(
            """
            SELECT COALESCE(s.name, '미상') AS source_name, COUNT(*)
            FROM news_perspectives p
            LEFT JOIN sources s ON s.id = p.source_id
            GROUP BY COALESCE(s.name, '미상')
            ORDER BY COUNT(*) DESC;
            """
        )
        by_source = [
            {"source": r[0], "count": int(r[1] or 0)} for r in cur.fetchall()
        ]

        cur.execute(
            """
            SELECT COALESCE(c.name, '미분류') AS category_name, COUNT(*)
            FROM news_perspectives p
            LEFT JOIN news_issues i ON i.id = p.issue_id
            LEFT JOIN categories c ON c.id = i.category_id
            GROUP BY COALESCE(c.name, '미분류')
            ORDER BY COUNT(*) DESC;
            """
        )
        by_category = [
            {"category": r[0], "count": int(r[1] or 0)} for r in cur.fetchall()
        ]

        return {
            "available": True,
            "perspective_count": perspective_count,
            "issue_count": issue_count,
            "by_source": by_source,
            "by_category": by_category,
        }
    finally:
        cur.close()
        conn.close()


@mcp.tool()
def get_storage_status_tool(sqlite_path: Optional[str] = None) -> Dict[str, Any]:
    """현재 활성 저장소 모드와 SQLite / PostgreSQL 연결 상태를 dict로 반환합니다."""
    active_backend = get_active_storage_backend()
    db_file = _resolve_sqlite_path(sqlite_path)
    sqlite_info = _collect_sqlite_stats(db_file)

    pg_info: Dict[str, Any]
    try:
        pg_info = _collect_postgres_stats()
    except Exception as e:
        pg_info = {
            "available": False,
            "perspective_count": 0,
            "issue_count": 0,
            "by_source": [],
            "by_category": [],
            "error": str(e),
        }

    return {
        "status": "ok",
        "active_backend": active_backend,
        "sqlite": sqlite_info,
        "postgres": pg_info,
    }


@mcp.tool()
def set_storage_backend_tool(storage_backend: str) -> Dict[str, Any]:
    """활성 저장소 백엔드('sqlite' 또는 'postgres')를 변경하고 결과를 dict로 반환합니다."""
    try:
        updated = set_active_storage_backend(storage_backend)
        return {
            "status": "ok",
            "active_backend": updated,
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
        }


@mcp.tool()
def get_storage_stats_tool(
    target_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """저장소 통계(총 건수, 언론사별·분야별 분포)를 dict로 반환합니다."""
    backend = (target_backend or "").strip().lower() or get_active_storage_backend()
    if backend == "sqlite":
        stats = _collect_sqlite_stats(_resolve_sqlite_path(sqlite_path))
        return {"status": "ok", "backend": "sqlite", "stats": stats}
    stats = _collect_postgres_stats()
    return {"status": "ok", "backend": "postgres", "stats": stats}


@mcp.tool()
def run_rss_by_request_tool(
    request_text: str,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """자연어 요청을 해석해 RSS 뉴스를 수집하고 결과를 dict로 반환합니다."""
    return execute_rss_request(
        request_text=request_text,
        storage_mode=storage_mode,
        sqlite_path=sqlite_path,
    )


@mcp.tool()
def plan_rss_request_tool(
    request_text: str,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """실제 크롤링 없이 요청에 대한 수집 계획(소스, 건수, 저장소 모드)만 dict로 반환합니다."""
    return plan_sources_from_request(
        request_text=request_text,
        storage_mode=storage_mode,
        sqlite_path=sqlite_path,
    )


@mcp.tool()
def query_stored_news_tool(
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    include_raw_content: bool = True,
    include_uncompleted: bool = True,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """저장된 뉴스 기사 목록(요약, 기자 관점, 원문, 출처, URL, 키워드 등)을 dict로 조회합니다."""
    return fetch_recent_news(
        category=category,
        limit=limit,
        days=days,
        keyword=keyword,
        source=source,
        include_raw_content=include_raw_content,
        include_uncompleted=include_uncompleted,
        storage_backend=storage_backend,
        sqlite_path=sqlite_path or _resolve_sqlite_path(None),
    )


@mcp.tool()
def query_issues_with_perspectives_tool(
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    include_raw_content: bool = True,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """이슈별 요약·키워드와 기자별 관점·원문·URL을 구조화된 dict로 반환합니다."""
    issues = load_issues_with_perspectives(
        limit=limit,
        db_path=_resolve_sqlite_path(sqlite_path),
        storage_backend=storage_backend,
        category=category,
        keyword=keyword,
        source=source,
        days=days,
        include_raw_content=include_raw_content,
    )
    return {
        "status": "ok",
        "count": len(issues),
        "issues": issues,
    }


@mcp.tool()
def sync_sqlite_to_postgres_tool(
    limit: Optional[int] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """로컬 SQLite -> PostgreSQL 단방향 동기화 결과를 dict로 반환합니다."""
    return sync_sqlite_to_postgres(limit=limit, sqlite_path=sqlite_path)


@mcp.tool()
def sync_postgres_to_sqlite_tool(
    limit: Optional[int] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """PostgreSQL -> 로컬 SQLite 단방향 동기화 결과를 dict로 반환합니다."""
    return sync_postgres_to_sqlite(limit=limit, sqlite_path=sqlite_path)


@mcp.tool()
def get_sqlite_file_info_tool(sqlite_path: Optional[str] = None) -> Dict[str, Any]:
    """로컬 SQLite DB 파일 경로와 크기, 레코드 수 정보를 dict로 반환합니다."""
    db_file = _resolve_sqlite_path(sqlite_path)
    exists = os.path.isfile(db_file)
    size_bytes = os.path.getsize(db_file) if exists else 0
    stats = _collect_sqlite_stats(db_file)
    return {
        "status": "ok" if exists else "not_found",
        "sqlite_path": db_file,
        "exists": exists,
        "size_bytes": size_bytes,
        "perspective_count": stats["perspective_count"],
        "issue_count": stats["issue_count"],
    }


@mcp.tool()
def import_sqlite_file_tool(
    uploaded_sqlite_path: str,
    target_sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """외부 SQLite 파일 스키마를 검증한 뒤 로컬 SQLite DB에 병합 결과를 dict로 반환합니다."""
    validation = validate_sqlite_file_schema(uploaded_sqlite_path)
    merge_result = import_sqlite_file_data(
        uploaded_sqlite_path=uploaded_sqlite_path,
        target_sqlite_path=target_sqlite_path,
    )
    return {
        "validation": validation,
        "merge": merge_result,
    }


@mcp.tool()
def delete_news_records_tool(
    source: Optional[str] = None,
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    order: str = "newest",
    delete_all: bool = False,
    target_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    perspective_ids: Optional[list[int]] = None,
    urls: Optional[list[str]] = None,
) -> Dict[str, Any]:
    """조건 또는 직접 선택한 기사(ID/URL)에 따라 저장된 뉴스 데이터를 삭제하고 결과를 dict로 반환합니다."""
    return delete_news_by_filter(
        source=source,
        category=category,
        keyword=keyword,
        days=days,
        limit=limit,
        order=order,
        delete_all=delete_all,
        target_backend=target_backend,
        sqlite_path=sqlite_path,
        perspective_ids=perspective_ids,
        urls=urls,
    )


@mcp.tool()
def list_rss_sources_tool() -> Dict[str, Any]:
    """현재 등록된 RSS 소스 목록과 분야 정보를 dict로 반환합니다."""
    press_map = load_press_rss_map()
    sources = [
        {
            "source_name": name,
            "category": info.get("category", "종합"),
            "urls": list(info.get("urls") or []),
        }
        for name, info in press_map.items()
    ]
    return {
        "status": "ok",
        "count": len(sources),
        "sources": sources,
    }


@mcp.tool()
def route_news_tools_tool(
    user_text: str,
    top_k: int = 4,
    min_score: float = 0.0,
) -> Dict[str, Any]:
    """사용자 요청에 맞는 Core 뉴스 MCP 도구 후보를 dict로 반환합니다."""
    candidates = retrieve_top_tools(
        user_text=user_text,
        top_k=top_k,
        min_score=min_score,
    )
    return {
        "status": "ok",
        "query": user_text,
        "count": len(candidates),
        "tools": candidates,
    }


@mcp.tool()
def plan_rss_schedule(
    user_request: str,
    interval_seconds: Optional[float] = None,
    until_iso: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    request_text: Optional[str] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """실제 실행 없이 주기 RSS 수집 스케줄 계획(시작/종료 시각, 텀, 정제된 요청)을 dict로 반환합니다."""
    plan = _core_plan_rss_schedule(
        user_request=user_request,
        interval_seconds=interval_seconds,
        until_iso=until_iso,
        duration_seconds=duration_seconds,
        request_text=request_text,
        limit=limit,
    )
    return {
        "status": "ok",
        "plan": {
            "started_at": plan["started_at_iso"],
            "deadline": plan["deadline_iso"],
            "interval_sec": plan["interval_sec"],
            "interval_text": plan["interval_text"],
            "request_text": plan["request_text"],
        },
    }


@mcp.tool()
def start_rss_schedule(
    user_request: str,
    interval_seconds: Optional[float] = None,
    until_iso: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    request_text: Optional[str] = None,
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """독립 스케줄 엔진(`NEWS.crawler.schedule`)으로 즉석 plan을 생성하고 주기 수집을 시작합니다."""
    plan = ensure_schedule_plan(
        plan=None,
        user_request=user_request,
        chosen={
            "interval_seconds": interval_seconds,
            "until_iso": until_iso,
            "duration_seconds": duration_seconds,
            "request_text": request_text,
            "limit": limit,
        },
    )
    return start_core_rss_schedule(
        plan=plan,
        storage_mode=storage_mode,
        sqlite_path=sqlite_path,
    )


@mcp.tool()
def stop_rss_schedule() -> Dict[str, Any]:
    """현재 실행 중인 주기 RSS 수집 스케줄을 중단합니다."""
    return stop_core_rss_schedule()


@mcp.tool()
def get_rss_schedule_status() -> Dict[str, Any]:
    """현재 주기 RSS 수집 스케줄 상태와 누적/회수 통계를 반환합니다."""
    return get_core_rss_schedule_status()


if __name__ == "__main__":
    mcp.run()