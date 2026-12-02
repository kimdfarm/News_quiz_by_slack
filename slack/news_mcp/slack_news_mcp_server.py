from contextvars import ContextVar
import json
import os
from typing import Any, Dict, Optional

from NEWS.core.storage_backend import (
    DEFAULT_SQLITE_PATH,
    _resolve_sqlite_path,
    fetch_recent_news,
    get_active_storage_backend,
)
from NEWS.core.storage_state import (
    STATE_FILE_PATH,
    read_persisted_storage_mode,
    write_persisted_storage_mode,
)
from NEWS.crawler.plan_sources_from_request import plan_sources_from_request
from NEWS.crawler.rss_base_crawler import crawl_multiple_rss_sources
from NEWS.crawler.schedule import plan_rss_schedule as _core_plan_rss_schedule
from NEWS.crawler.server_reader import load_issues_with_perspectives
from slack.news_mcp.progress_reporter import (
    SlackTwoMessageProgressReporter,
    make_slack_progress_callback,
)
from slack.news_mcp.rss_data_select_picker_ui import open_rss_data_picker
from slack.news_mcp.rss_picker_ui import open_rss_picker
from slack.news_mcp.schedule_worker import (
    get_schedule_status,
    handle_stop_command,
    start_rss_schedule as _worker_start_rss_schedule,
    stop_rss_schedule as _worker_stop_rss_schedule,
)

try:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass

mcp = _MCPServerClass("slack-news-mcp")

_SLACK_RUNTIME_CTX: ContextVar[Dict[str, Any]] = ContextVar(
    "slack_runtime_ctx", default={}
)


def set_slack_runtime_context(
    *,
    channel_id: Optional[str] = None,
    client: Any = None,
    say: Any = None,
    thread_ts: Optional[str] = None,
    bot_token: Optional[str] = None,
    mcp_tools: Any = None,
):
    return _SLACK_RUNTIME_CTX.set(
        {
            "channel_id": channel_id,
            "client": client,
            "say": say,
            "thread_ts": thread_ts,
            "bot_token": bot_token,
            "mcp_tools": mcp_tools,
        }
    )


def reset_slack_runtime_context(token: Any) -> None:
    _SLACK_RUNTIME_CTX.reset(token)


def _resolve_sqlite_path_safe(sqlite_path: Optional[str] = None) -> str:
    if sqlite_path and str(sqlite_path).strip():
        return str(sqlite_path).strip()
    env_path = (os.getenv("NEWS_SQLITE_PATH") or "").strip()
    if env_path:
        return env_path
    resolved = _resolve_sqlite_path(None)
    return str(resolved) if resolved else DEFAULT_SQLITE_PATH


def _resolve_slack_channel_and_client(
    channel_id: Optional[str] = None,
    client: Any = None,
) -> tuple[str, Any]:
    ctx = _SLACK_RUNTIME_CTX.get() or {}
    resolved_channel = str(channel_id or ctx.get("channel_id") or "").strip()
    resolved_client = client if client is not None else ctx.get("client")
    return resolved_channel, resolved_client


def _call_core_mcp_tool(fn_name: str, **kwargs: Any) -> Dict[str, Any]:
    ctx = _SLACK_RUNTIME_CTX.get() or {}
    mcp_tools = ctx.get("mcp_tools")
    fn = getattr(mcp_tools, fn_name, None) if mcp_tools is not None else None
    if not callable(fn):
        return {"status": "error", "message": f"코어 도구 '{fn_name}'를 찾지 못했습니다."}
    try:
        raw = fn(**kwargs)
    except TypeError:
        filtered = {k: v for k, v in kwargs.items() if v is not None}
        raw = fn(**filtered)

    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"status": "ok", "data": parsed}
        except Exception:
            return {"status": "ok", "raw": raw}
    if isinstance(raw, dict):
        return raw
    return {"status": "ok", "data": raw}


def request_sqlite_export_confirmation_for_slack_tool(
    *,
    tool_args: Optional[Dict[str, Any]] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    channel_id: Optional[str] = None,
    client: Any = None,
) -> Dict[str, Any]:
    """현재 Slack 컨텍스트 기준으로 .sqlite 추출 확인 UI를 띄웁니다."""
    from slack.news_mcp.sqlite_export_confirm_ui import start_sqlite_export_confirmation

    ch_id, sl_client = _resolve_slack_channel_and_client(channel_id=channel_id, client=client)
    if not ch_id or sl_client is None:
        return {"status": "error", "message": "Slack channel_id 또는 client 컨텍스트가 없습니다."}

    start_sqlite_export_confirmation(
        channel_id=ch_id,
        client=sl_client,
        tool_args=tool_args or {},
        storage_backend=storage_backend,
        sqlite_path=_resolve_sqlite_path_safe(sqlite_path),
    )
    return {"status": "confirmation_requested", "channel_id": ch_id}


def request_news_delete_confirmation_for_slack_tool(
    *,
    user_text: str = "",
    tool_args: Optional[Dict[str, Any]] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    channel_id: Optional[str] = None,
    client: Any = None,
) -> Dict[str, Any]:
    """현재 Slack 컨텍스트 기준으로 뉴스 삭제 확인 UI를 띄웁니다."""
    from slack.news_mcp.sqlite_delete_confirm_ui import start_sqlite_delete_confirmation

    ch_id, sl_client = _resolve_slack_channel_and_client(channel_id=channel_id, client=client)
    if not ch_id or sl_client is None:
        return {"status": "error", "message": "Slack channel_id 또는 client 컨텍스트가 없습니다."}

    start_sqlite_delete_confirmation(
        channel_id=ch_id,
        client=sl_client,
        user_text=user_text,
        tool_args=tool_args or {},
        storage_backend=storage_backend,
        sqlite_path=_resolve_sqlite_path_safe(sqlite_path),
    )
    return {"status": "confirmation_requested", "channel_id": ch_id}


def execute_sqlite_export_for_slack_tool(payload: Dict[str, Any]) -> str:
    """추출 확인([예]) 후 최종 추출 완료 메시지를 반환합니다."""
    articles = payload.get("articles") or []
    backend = payload.get("storage_backend") or "sqlite"
    filename = payload.get("filename") or "exported.sqlite"
    return f"✅ 추출 완료: 파일=`{filename}`, 백엔드=`{backend}`, 건수=`{len(articles)}건`"


def execute_news_delete_for_slack_tool(payload: Dict[str, Any]) -> str:
    """삭제 확인([삭제하기]) 후 코어 MCP의 delete_news_records_tool을 통해 실제 삭제를 수행합니다."""
    from NEWS.mcp.news_mcp_server import delete_news_records_tool

    articles = payload.get("articles") or []
    backend = str(payload.get("storage_backend") or "sqlite").strip().lower()
    sqlite_path = _resolve_sqlite_path_safe(payload.get("sqlite_path"))
    is_all_scope = bool(payload.get("is_all_scope"))
    args = payload.get("tool_args") or {}

    perspective_ids = []
    urls = []
    for art in articles:
        if not isinstance(art, dict):
            continue
        pid = art.get("perspective_id") or art.get("id")
        if pid is not None and str(pid).strip().isdigit():
            perspective_ids.append(int(str(pid).strip()))
        url = str(art.get("url") or art.get("link") or "").strip()
        if url:
            urls.append(url)

    has_explicit_items = bool(perspective_ids or urls)
    call_kwargs: Dict[str, Any] = {
        "source": None if has_explicit_items else args.get("source"),
        "category": None if has_explicit_items else args.get("category"),
        "keyword": None if has_explicit_items else args.get("keyword"),
        "days": None if has_explicit_items else args.get("days"),
        "limit": None if has_explicit_items else args.get("limit"),
        "delete_all": bool(is_all_scope and not has_explicit_items),
        "target_backend": backend,
        "sqlite_path": sqlite_path,
        "perspective_ids": perspective_ids or None,
        "urls": urls or None,
    }

    core_res = _call_core_mcp_tool("delete_news_records_tool", **call_kwargs)
    if core_res.get("status") == "error" and "찾지 못했습니다" in str(core_res.get("message") or ""):
        core_res = delete_news_records_tool(**call_kwargs)

    status = core_res.get("status")
    if status != "ok":
        return f"⚠️ 삭제 처리 결과 확인 필요 ({status}): {core_res.get('message') or core_res}"

    deleted_count = int(core_res.get("deleted_count") or 0)
    used_backend = core_res.get("backend") or backend
    return f"🗑️ 삭제 완료: 백엔드=`{used_backend}`, 실제 삭제 건수=`{deleted_count}건`"


@mcp.tool()
def collect_rss_for_slack_tool(
    request_text: str,
    channel: str,
    bot_token: Optional[str] = None,
    thread_ts: Optional[str] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Slack 요청에 맞춰 RSS 크롤링을 실행하고 단일 진행 메시지와 완료 메시지로 안내합니다."""
    planned = plan_sources_from_request(
        request_text=request_text,
        storage_mode=storage_mode,
        sqlite_path=sqlite_path,
    )
    effective_mode = planned.get("storage_mode") or "postgres"
    configs = planned.get("configs") or []

    if planned.get("mode_updated"):
        return {
            "status": "mode_updated",
            "message_count_sent": 0,
            "planned": planned,
            "processed_total": 0,
            "articles": [],
        }

    reporter = SlackTwoMessageProgressReporter(
        channel=channel,
        bot_token=bot_token,
        thread_ts=thread_ts,
    )
    reporter.start(total_sources=len(configs), storage_mode=effective_mode)

    if not configs:
        result = {
            "status": "skipped",
            "planned": planned,
            "processed_total": 0,
            "skipped_total": 0,
            "backup_total": 0,
            "sources": [],
            "articles": [],
            "message": planned.get("message") or "수집할 RSS 소스를 찾지 못했습니다.",
        }
        reporter.finish(result)
        result["message_count_sent"] = 2
        return result

    state_holder: Dict[str, Any] = {
        "step": 0,
        "total": len(configs),
        "saved_so_far": 0,
        "rss_retrieved": 0,
        "_last_src_saved": {},
    }
    cb = make_slack_progress_callback(reporter=reporter, state_holder=state_holder)

    grand_total = 0
    total_skipped = 0
    total_backup = 0
    per_source = []
    all_articles = []

    for idx, cfg in enumerate(configs, start=1):
        source_name = cfg["source_name"]
        category = cfg.get("category", "종합")
        cb(f"{source_name}/{category} 수집 중 ({idx}/{len(configs)})")

        single_res = crawl_multiple_rss_sources(
            sources_config=[cfg],
            limit=cfg.get("limit", planned.get("default_limit")),
            storage_mode=cfg.get("storage_mode") or effective_mode,
            sqlite_path=cfg.get("sqlite_path") or _resolve_sqlite_path_safe(sqlite_path),
            on_item_progress=cb,
        )
        saved_now = int(single_res.get("saved_total") or 0)
        grand_total += saved_now
        total_skipped += int(single_res.get("skipped_total") or 0)
        total_backup += int(single_res.get("backup_total") or 0)
        state_holder["saved_so_far"] = grand_total

        per_source.extend(single_res.get("sources") or [])
        all_articles.extend(single_res.get("articles") or [])

        reporter.on_progress_event(
            f"step={idx}|total={len(configs)}|source={source_name}|category={category}"
            f"|saved_so_far={grand_total}|rss_retrieved={state_holder.get('rss_retrieved', grand_total)}"
        )

    final_result: Dict[str, Any] = {
        "status": "ok",
        "message_count_sent": 2,
        "planned": planned,
        "processed_total": grand_total,
        "skipped_total": total_skipped,
        "backup_total": total_backup,
        "sources": per_source,
        "articles": all_articles,
    }
    reporter.finish(final_result)
    return final_result


def collect_selected_rss_for_slack(
    channel: str,
    mode: str,
    selected_items: list[str],
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """수동 피커 선택 결과를 자연어 요청으로 변환해 단발 수집 도구를 실행합니다."""
    count_part = f" 각 {limit}개씩" if limit else ""
    if mode == "category":
        joined = ", ".join(f"{cat} 분야" for cat in selected_items)
    else:
        joined = ", ".join(selected_items)
    request_text = f"{joined}{count_part} RSS 수집해줘"
    return collect_rss_for_slack_tool(
        request_text=request_text,
        channel=channel,
        thread_ts=None,
        storage_mode=storage_mode,
    )


@mcp.tool()
def open_rss_picker_for_slack_tool(
    channel: str,
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """사용자가 RSS 언론사 또는 카테고리를 직접 고르려는 커스텀 선택 요청 시 Slack 선택 UI를 엽니다."""
    if not channel:
        return {"status": "error", "message": "channel 값이 없습니다."}

    open_rss_picker(
        channel_id=channel,
        client=None,
        limit=limit,
        storage_mode=storage_mode,
    )
    return {
        "status": "ok",
        "opened_picker": True,
        "channel": channel,
    }


@mcp.tool()
def fetch_stored_news_for_rewrite_tool(
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    include_raw_content: bool = True,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """저장된 기존 뉴스 기사를 조회해 Slack 쪽 재작성/가공 단계에서 쓸 수 있게 반환합니다."""
    return fetch_recent_news(
        category=category,
        limit=limit,
        days=days,
        keyword=keyword,
        source=source,
        include_raw_content=include_raw_content,
        include_uncompleted=True,
        storage_backend=storage_backend,
        sqlite_path=_resolve_sqlite_path_safe(sqlite_path),
    )


@mcp.tool()
def fetch_issues_for_rewrite_tool(
    category: Optional[str] = None,
    keyword: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    include_raw_content: bool = True,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """이슈 및 기자별 관점 데이터를 조회해 Slack 쪽 재작성/가공 단계에 전달합니다."""
    issues = load_issues_with_perspectives(
        limit=limit,
        db_path=_resolve_sqlite_path_safe(sqlite_path),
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
def plan_rss_schedule(
    user_request: str,
    interval_seconds: Optional[float] = None,
    until_iso: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    request_text: Optional[str] = None,
    limit: Optional[int] = None,
) -> str:
    """주기 RSS 수집 스케줄 계획만 조회합니다."""
    plan = _core_plan_rss_schedule(
        user_request=user_request,
        interval_seconds=interval_seconds,
        until_iso=until_iso,
        duration_seconds=duration_seconds,
        request_text=request_text,
        limit=limit,
    )
    return json.dumps({"status": "ok", "plan": plan}, ensure_ascii=False, default=str)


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
) -> str:
    """현재 Slack 컨텍스트로 즉석 plan을 생성하고 주기 RSS 수집 스케줄을 시작합니다."""
    ctx = _SLACK_RUNTIME_CTX.get() or {}
    started = _worker_start_rss_schedule(
        plan=None,
        channel_id=ctx.get("channel_id"),
        client=ctx.get("client"),
        say=ctx.get("say"),
        user_request=user_request,
        chosen={
            "interval_seconds": interval_seconds,
            "until_iso": until_iso,
            "duration_seconds": duration_seconds,
            "request_text": request_text,
            "limit": limit,
        },
        storage_mode=storage_mode,
        sqlite_path=sqlite_path,
    )
    return json.dumps(started, ensure_ascii=False, default=str)


@mcp.tool()
def stop_rss_schedule() -> str:
    """현재 실행 중인 주기 RSS 수집 스케줄을 중단합니다."""
    ctx = _SLACK_RUNTIME_CTX.get() or {}
    say = ctx.get("say")
    if callable(say):
        handle_stop_command(say=say)
        return json.dumps({"status": "ok", "handled_via_say": True}, ensure_ascii=False)
    return json.dumps(_worker_stop_rss_schedule(), ensure_ascii=False, default=str)


@mcp.tool()
def get_rss_schedule_status() -> str:
    """현재 주기 RSS 수집 스케줄 상태를 조회합니다."""
    return json.dumps(get_schedule_status(), ensure_ascii=False, default=str)


@mcp.tool()
def open_stored_news_picker_for_slack_tool(
    channel: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    client: Any = None,
) -> Dict[str, Any]:
    """저장된 뉴스(SQLite/PostgreSQL)를 최신순으로 조회·필터링·선택할 수 있는 Slack UI를 엽니다."""
    ctx = _SLACK_RUNTIME_CTX.get() or {}
    target_channel = channel or ctx.get("channel_id") or ""
    target_client = client if client is not None else ctx.get("client")

    if not target_channel:
        return {"status": "error", "message": "channel 값이 없습니다."}

    open_rss_data_picker(
        channel_id=target_channel,
        client=target_client,
        keyword=keyword,
        category=category,
        source=source,
        days=days,
        storage_backend=storage_backend,
        sqlite_path=sqlite_path,
    )
    return {
        "status": "ok",
        "opened_picker": True,
        "channel": target_channel,
    }


@mcp.tool()
def set_storage_backend_for_slack_tool(
    storage_backend: str,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """활성 저장소 백엔드를 sqlite 또는 postgres로 전환합니다."""
    resolved_sqlite = _resolve_sqlite_path_safe(sqlite_path)
    res = _call_core_mcp_tool(
        "set_storage_backend",
        storage_backend=storage_backend,
        sqlite_path=resolved_sqlite,
    )
    if res.get("status") == "error":
        normalized = str(storage_backend or "").strip().lower()
        if normalized in ("sqlite", "postgres"):
            persisted = write_persisted_storage_mode(normalized)
            return {"status": "ok", "STORAGE_BACKEND": persisted}
    return res


@mcp.tool()
def get_sqlite_file_info_for_slack_tool(
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """로컬 SQLite DB 파일 경로 및 메타정보를 반환합니다."""
    resolved = _resolve_sqlite_path_safe(sqlite_path)
    res = _call_core_mcp_tool("get_sqlite_file_info", sqlite_path=resolved)
    if res.get("status") == "ok" and res.get("file_path"):
        return res
    if os.path.isfile(resolved):
        return {
            "status": "ok",
            "file_path": resolved,
            "filename": os.path.basename(resolved),
            "size_bytes": os.path.getsize(resolved),
        }
    return {
        "status": "error",
        "message": f"SQLite 파일을 찾지 못했습니다: {resolved}",
    }


@mcp.tool()
def get_storage_status_for_slack_tool(
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """현재 활성 저장소 모드(SQLite/PostgreSQL)와 연결·경로 상태를 조회합니다."""
    resolved_sqlite = _resolve_sqlite_path_safe(sqlite_path)
    res = _call_core_mcp_tool(
        "get_storage_status",
        storage_backend=storage_backend,
        sqlite_path=resolved_sqlite,
    )
    exists = os.path.isfile(resolved_sqlite)
    size_bytes = os.path.getsize(resolved_sqlite) if exists else 0
    pg_configured = bool(os.getenv("DATABASE_URL"))

    if res.get("status") != "error":
        res.setdefault("sqlite_path", resolved_sqlite)
        res.setdefault("sqlite_exists", exists)
        res.setdefault("sqlite_size_bytes", size_bytes)
        res.setdefault("postgres_configured", pg_configured)
        res.setdefault("state_file_path", str(STATE_FILE_PATH))
        return res

    active_backend = (
        str(storage_backend).strip().lower()
        if storage_backend
        else str(
            read_persisted_storage_mode()
            or get_active_storage_backend()
            or "sqlite"
        ).strip().lower()
    )
    return {
        "status": "ok",
        "active_backend": active_backend,
        "sqlite_path": resolved_sqlite,
        "sqlite_exists": exists,
        "sqlite_size_bytes": size_bytes,
        "postgres_configured": pg_configured,
        "state_file_path": str(STATE_FILE_PATH),
    }


@mcp.tool()
def get_storage_stats_for_slack_tool(
    target_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """저장소별 총 기사 수, 언론사/분야 분포, 기간 통계를 조회합니다."""
    return _call_core_mcp_tool(
        "get_storage_stats",
        target_backend=target_backend,
        sqlite_path=_resolve_sqlite_path_safe(sqlite_path),
    )


@mcp.tool()
def sync_sqlite_to_postgres_for_slack_tool(
    limit: Optional[int] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """로컬 SQLite 데이터를 PostgreSQL(Neon)로 단방향 동기화합니다."""
    return _call_core_mcp_tool(
        "sync_sqlite_to_postgres",
        limit=limit,
        sqlite_path=_resolve_sqlite_path_safe(sqlite_path),
    )


@mcp.tool()
def sync_postgres_to_sqlite_for_slack_tool(
    limit: Optional[int] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """PostgreSQL(Neon) 데이터를 로컬 SQLite로 단방향 동기화합니다."""
    return _call_core_mcp_tool(
        "sync_postgres_to_sqlite",
        limit=limit,
        sqlite_path=_resolve_sqlite_path_safe(sqlite_path),
    )


if __name__ == "__main__":
    mcp.run()