from contextvars import ContextVar
from datetime import datetime
import json
import os
import re
import threading
from typing import Any, Dict, Optional

from slack_bolt import App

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
from NEWS.crawler.plan_sources_from_request import (
    get_rss_crawling_guide,
    parse_help_topic,
    plan_sources_from_request,
)
from NEWS.crawler.rss_base_crawler import crawl_multiple_rss_sources
from NEWS.crawler.schedule import (
    ensure_schedule_plan,
    plan_rss_schedule as _core_plan_rss_schedule,
)
from NEWS.crawler.server_reader import load_issues_with_perspectives
from slack.llm_router import (
    resolve_backend_value_with_llm,
    resolve_positive_int_with_llm,
    unwrap_tool_args,
)
from slack.news_mcp.progress_reporter import (
    SlackTwoMessageProgressReporter,
    make_slack_progress_callback,
)
from slack.news_mcp.rss_data_select_picker_ui import (
    FILTER_MODAL_CALLBACK_ID,
    expire_active_data_picker,
    handle_rss_data_modal_action,
    handle_rss_data_picker_action,
    handle_rss_data_search_modal_submit,
    open_rss_data_picker,
    open_rss_data_search_modal,
)
from slack.news_mcp.rss_picker_ui import (
    LIMIT_MODAL_CALLBACK_ID,
    SCHEDULE_MODAL_CALLBACK_ID,
    expire_active_picker,
    handle_rss_picker_action,
    handle_rss_picker_limit_modal_submit,
    handle_rss_picker_schedule_modal_submit,
    open_rss_picker,
    open_rss_picker_limit_modal,
    open_rss_picker_schedule_modal,
)
from slack.news_mcp.schedule_worker import (
    get_schedule_status,
    handle_stop_command,
    start_rss_schedule as _worker_start_rss_schedule,
    stop_rss_schedule as _worker_stop_rss_schedule,
)
from slack.news_mcp.sqlite_delete_confirm_ui import handle_sqlite_delete_action
from slack.news_mcp.sqlite_export_confirm_ui import (
    FILENAME_MODAL_CALLBACK_ID,
    handle_sqlite_export_action,
    handle_sqlite_export_filename_modal_submit,
)
from slack.news_mcp.storage_file_ops import process_slack_files

try:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass

mcp = _MCPServerClass("slack-news-mcp")

_SLACK_RUNTIME_CTX: ContextVar[Dict[str, Any]] = ContextVar(
    "slack_runtime_ctx", default={}
)

NEWS_ROUTER_TOOL_NAMES = {
    "run_rss_by_request",
    "collect_rss_for_slack_tool",
    "open_rss_picker_for_slack_tool",
    "custom_rss_picker",
    "plan_rss_schedule",
    "start_rss_schedule",
    "stop_rss_schedule",
    "get_rss_schedule_status",
    "query_stored_news",
    "open_stored_news_picker_for_slack_tool",
    "delete_news_records",
    "set_storage_backend",
    "get_sqlite_file_info",
    "get_storage_status",
    "get_storage_stats",
    "sync_sqlite_to_postgres",
    "sync_postgres_to_sqlite",
}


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


# --- 뉴스 라우터 분별 및 실행 헬퍼 ---


def _has_positive_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return float(str(val).strip()) > 0
    except Exception:
        return False


def _has_valid_schedule_config(args: Dict[str, Any], user_text: str) -> bool:
    req_text = str(
        args.get("request_text") or args.get("user_request") or user_text or ""
    ).strip()
    if not req_text:
        return False

    has_interval = (
        _has_positive_number(args.get("interval_seconds"))
        or _has_positive_number(args.get("interval_minutes"))
        or _has_positive_number(args.get("interval_hours"))
        or bool(re.search(r"\d+(?:\.\d+)?\s*(?:시간|분|초)\s*(?:마다|텀|간격|에)", req_text))
    )

    until_val = str(args.get("until_iso") or args.get("deadline_iso") or "").strip()
    has_deadline = (
        bool(until_val and until_val.lower() not in ("null", "none"))
        or _has_positive_number(args.get("duration_seconds"))
        or _has_positive_number(args.get("duration_minutes"))
        or _has_positive_number(args.get("duration_hours"))
        or bool(re.search(r"\d+(?:\.\d+)?\s*(?:시간|분|초)\s*동안", req_text))
        or bool(
            re.search(
                r"(?:월|화|수|목|금|토|일)(?:요일)?\s*\d{1,2}\s*시|\d{1,2}\s*시\s*(?:\d{1,2}\s*분)?\s*까지",
                req_text,
            )
        )
    )
    return bool(has_interval and has_deadline)


def _has_valid_single_rss_config(args: Dict[str, Any], user_text: str) -> bool:
    req_text = str(args.get("request_text") or user_text or "").strip()
    if not req_text:
        return False
    generic_only = re.fullmatch(
        r"(?:뉴스|기사|정보|rss|수집|크롤링|가져와|모아줘|긁어와|해줘)+",
        req_text.replace(" ", "").lower(),
    )
    return not bool(generic_only)


def _open_fallback_picker_ui(
    *,
    channel_id: str,
    client: Any,
    limit: Any = None,
    storage_mode: Optional[str] = None,
    initial_run_mode: str = "once",
    reason_text: Optional[str] = None,
) -> None:
    if not channel_id:
        return
    if reason_text:
        try:
            client.chat_postMessage(channel=channel_id, text=reason_text)
        except Exception:
            pass
    open_rss_picker(
        channel_id=channel_id,
        client=client,
        limit=limit,
        storage_mode=storage_mode,
    )
    if initial_run_mode == "schedule":
        from slack.news_mcp.rss_picker_ui import (
            ACTIVE_RSS_PICKERS,
            _PICKER_LOCK,
            build_rss_picker_blocks,
        )

        with _PICKER_LOCK:
            session = ACTIVE_RSS_PICKERS.get(channel_id)
            if session and session.get("ts"):
                session["run_mode"] = "schedule"
                blocks = build_rss_picker_blocks(session)
                try:
                    client.chat_update(
                        channel=channel_id,
                        ts=session["ts"],
                        text="RSS 주기 스케줄 및 대상을 선택해 주세요.",
                        blocks=blocks,
                    )
                except Exception:
                    pass


def _format_sync_result(data: Dict[str, Any], direction_label: str) -> str:
    if data.get("status") != "ok":
        return (
            f"⚠️ 동기화 실패 ({direction_label}):"
            f" {data.get('message', '알 수 없는 오류')}"
        )

    limit_val = data.get("limit")
    limit_text = f"최근 {limit_val}건" if limit_val else "전체"
    return (
        f"🔄 *동기화 완료* ({direction_label})\n"
        f"• 대상 범위: {limit_text} (조회 {data.get('fetched_count', 0)}건)\n"
        f"• 신규 반영: *{data.get('inserted_count', 0)}건*\n"
        f"• 중복 건너뜀: {data.get('skipped_count', 0)}건"
    )


def is_news_router_tool(tool_name: str) -> bool:
    return (tool_name or "").strip() in NEWS_ROUTER_TOOL_NAMES


def handle_news_router_tool(
    *,
    tool_name: str,
    chosen: Dict[str, Any],
    user_text: str,
    channel_id: str,
    client: Any,
    say: Any,
    thread_ts: Optional[str] = None,
    mcp_tools: Any = None,
    is_human_event: bool = True,
) -> bool:
    """뉴스 도메인 도구인지 분별하여 slack_news_mcp_server 쪽 로직을 실행합니다."""
    if not is_news_router_tool(tool_name):
        return False

    args = unwrap_tool_args(chosen if isinstance(chosen, dict) else {})
    token = set_slack_runtime_context(
        channel_id=channel_id,
        client=client,
        say=say,
        thread_ts=thread_ts,
        mcp_tools=mcp_tools,
    )
    try:
        if tool_name == "plan_rss_schedule":
            plan = ensure_schedule_plan(
                plan=None,
                user_request=str(args.get("user_request") or user_text),
                chosen=args,
            )
            say(
                text=(
                    f"🗓️ *스케줄 계획 미리보기*\n"
                    f"• 요청: `{plan.get('request_text')}`\n"
                    f"• 구간: `{plan.get('started_at_iso')}` ~ `{plan.get('deadline_iso')}`\n"
                    f"• 반복 텀: `{plan.get('interval_text')}`"
                )
            )
            return True

        if tool_name == "start_rss_schedule":
            if not _has_valid_schedule_config(args, user_text):
                _open_fallback_picker_ui(
                    channel_id=channel_id,
                    client=client,
                    limit=args.get("limit"),
                    storage_mode=args.get("storage_mode"),
                    initial_run_mode="schedule",
                    reason_text="ℹ️ 스케줄 기간/주기 또는 대상 정보가 충분하지 않아 선택 UI를 열었습니다.",
                )
                return True

            received_at = datetime.now()

            def _start_schedule_bg() -> None:
                bg_token = set_slack_runtime_context(
                    channel_id=channel_id,
                    client=client,
                    say=say,
                    thread_ts=thread_ts,
                    mcp_tools=mcp_tools,
                )
                try:
                    plan = ensure_schedule_plan(
                        plan=None,
                        user_request=str(args.get("user_request") or user_text),
                        chosen=args,
                        reference_now=received_at,
                    )
                    _worker_start_rss_schedule(
                        plan=plan,
                        channel_id=channel_id,
                        client=client,
                        say=say,
                        storage_mode=args.get("storage_mode"),
                        sqlite_path=args.get("sqlite_path"),
                    )
                except Exception as e:
                    say(text=f"⚠️ 스케줄 처리 중 오류가 발생했습니다: {e}")
                finally:
                    reset_slack_runtime_context(bg_token)

            threading.Thread(target=_start_schedule_bg, daemon=True).start()
            return True

        if tool_name == "stop_rss_schedule":
            handle_stop_command(say=say)
            return True

        if tool_name == "get_rss_schedule_status":
            raw_status = get_schedule_status()
            if not raw_status.get("active"):
                say(text="ℹ️ 현재 실행 중인 주기 RSS 수집 스케줄이 없어요.")
            else:
                say(
                    text=(
                        f"📊 *현재 주기 RSS 수집 스케줄 상태*\n"
                        f"• 요청: `{raw_status.get('request_text')}` ({raw_status.get('target_summary')})\n"
                        f"• 구간: `{raw_status.get('started_at')}` ~ `{raw_status.get('deadline')}`\n"
                        f"• 반복 텀: `{raw_status.get('interval_text')}` | 수집 중 여부: `{raw_status.get('is_crawling_now')}`"
                    )
                )
            return True

        if tool_name == "set_storage_backend":
            target_mode = resolve_backend_value_with_llm(
                args.get("storage_backend"), user_text=user_text
            )
            if not target_mode:
                cur = get_storage_status_for_slack_tool(sqlite_path=DEFAULT_SQLITE_PATH).get(
                    "active_backend"
                )
                target_mode = "postgres" if cur == "sqlite" else "sqlite"
            data = set_storage_backend_for_slack_tool(
                storage_backend=target_mode,
                sqlite_path=args.get("sqlite_path") or DEFAULT_SQLITE_PATH,
            )
            say(
                text=(
                    f"✅ 저장소 백엔드를 `{data.get('STORAGE_BACKEND') or target_mode}`로"
                    " 변경했어요."
                )
            )
            return True

        if tool_name == "get_sqlite_file_info":
            request_sqlite_export_confirmation_for_slack_tool(
                tool_args=args,
                storage_backend=args.get("storage_backend"),
                sqlite_path=args.get("sqlite_path"),
                channel_id=channel_id,
                client=client,
            )
            return True

        if tool_name == "get_storage_status":
            status_data = get_storage_status_for_slack_tool(
                storage_backend=args.get("storage_backend") or args.get("target_backend"),
                sqlite_path=args.get("sqlite_path"),
            )
            active_backend = str(
                status_data.get("active_backend") or get_active_storage_backend() or "sqlite"
            ).lower()
            mode_label = (
                "PostgreSQL (Neon)" if active_backend == "postgres" else "SQLite (로컬)"
            )
            lines = [
                "📦 *현재 저장소 상태*",
                f"• 활성 백엔드: *{mode_label}* (`{active_backend}`)",
            ]
            if status_data.get("sqlite_path"):
                exists_str = "존재함" if status_data.get("sqlite_exists") else "없음"
                size_kb = round((status_data.get("sqlite_size_bytes") or 0) / 1024, 1)
                lines.append(
                    f"• SQLite 경로: `{status_data['sqlite_path']}` ({exists_str}, {size_kb} KB)"
                )
            if "postgres_configured" in status_data:
                pg_str = "설정됨" if status_data.get("postgres_configured") else "미설정"
                lines.append(f"• PostgreSQL(`DATABASE_URL`): {pg_str}")
            say(text="\n".join(lines))
            return True

        if tool_name == "get_storage_stats":
            raw_backend = resolve_backend_value_with_llm(
                args.get("target_backend"), user_text=user_text
            )
            explicit_keywords = (
                "sqlite",
                "파일",
                "로컬",
                "postgres",
                "postgresql",
                "neon",
                "네온",
            )
            has_explicit_backend = any(
                k in (user_text or "").lower() for k in explicit_keywords
            )
            target_backend = raw_backend if has_explicit_backend else None
            data = get_storage_stats_for_slack_tool(
                target_backend=target_backend,
                sqlite_path=args.get("sqlite_path") or DEFAULT_SQLITE_PATH,
            )
            backend = str(data.get("backend") or "미확인").strip().lower()
            backend_label = (
                f"`{backend}` (파일 저장중)"
                if backend == "sqlite"
                else f"`{backend}` (neon db로 저장중)"
                if backend == "postgres"
                else f"`{backend}`"
            )
            if data.get("status") != "ok":
                say(
                    text=(
                        f"📈 *저장소 통계*\n"
                        f"• 대상 저장소: {backend_label}\n"
                        f"• 상태: {data.get('message') or '통계를 불러올 수 없어요.'}"
                    )
                )
                return True

            by_source = data.get("by_source") or []
            by_category = data.get("by_category") or []
            src_text = (
                ", ".join(f"{x['name']} {x['count']}건" for x in by_source)
                if by_source
                else "데이터 없음"
            )
            cat_text = (
                ", ".join(f"{x['name']} {x['count']}건" for x in by_category)
                if by_category
                else "데이터 없음"
            )
            oldest = data.get("oldest_published_at") or "없음"
            latest = data.get("latest_published_at") or "없음"
            period_text = (
                f"`{oldest}` ~ `{latest}`"
                if (oldest != "없음" and latest != "없음")
                else f"`{latest}`"
            )
            say(
                text=(
                    f"📈 *저장소 통계*\n"
                    f"• 대상 저장소: {backend_label}\n"
                    f"• 총 기사 수: *{data.get('total_count', 0)}건*\n"
                    f"• 언론사별(상위): {src_text}\n"
                    f"• 분야별(상위): {cat_text}\n"
                    f"• 기사 기간: {period_text}"
                )
            )
            return True

        if tool_name == "sync_sqlite_to_postgres":
            sync_limit = resolve_positive_int_with_llm(
                args.get("limit"), user_text=user_text, default=None
            )
            data = sync_sqlite_to_postgres_for_slack_tool(
                limit=sync_limit,
                sqlite_path=args.get("sqlite_path") or DEFAULT_SQLITE_PATH,
            )
            say(text=_format_sync_result(data, "SQLite → Neon DB"))
            return True

        if tool_name == "sync_postgres_to_sqlite":
            sync_limit = resolve_positive_int_with_llm(
                args.get("limit"), user_text=user_text, default=None
            )
            data = sync_postgres_to_sqlite_for_slack_tool(
                limit=sync_limit,
                sqlite_path=args.get("sqlite_path") or DEFAULT_SQLITE_PATH,
            )
            say(text=_format_sync_result(data, "Neon DB → SQLite"))
            return True

        if tool_name == "delete_news_records":
            request_news_delete_confirmation_for_slack_tool(
                user_text=user_text,
                tool_args=args,
                storage_backend=args.get("storage_backend"),
                sqlite_path=args.get("sqlite_path"),
                channel_id=channel_id,
                client=client,
            )
            return True

        if tool_name in ("run_rss_by_request", "collect_rss_for_slack_tool"):
            storage_mode = args.get("storage_mode")
            if not _has_valid_single_rss_config(args, user_text):
                _open_fallback_picker_ui(
                    channel_id=channel_id,
                    client=client,
                    limit=args.get("limit"),
                    storage_mode=storage_mode,
                    initial_run_mode="once",
                    reason_text="ℹ️ 수집 대상이 명확하지 않아 RSS 선택 UI를 열었습니다.",
                )
                return True

            if channel_id and is_human_event:
                expire_active_picker(
                    channel_id=channel_id,
                    client=client,
                    reason="새 채팅이 입력되어 이전 RSS 수동 선택 창은 비활성화되었습니다.",
                )

            def _run_slack_rss() -> None:
                try:
                    req_text = str(args.get("request_text") or user_text)
                    res = collect_rss_for_slack_tool(
                        request_text=req_text,
                        channel=channel_id,
                        thread_ts=None,
                        storage_mode=storage_mode,
                    )
                    if res.get("status") == "skipped":
                        _open_fallback_picker_ui(
                            channel_id=channel_id,
                            client=client,
                            limit=args.get("limit"),
                            storage_mode=storage_mode,
                            initial_run_mode="once",
                            reason_text="ℹ️ 자동 매칭된 RSS 대상이 없어 선택 UI를 열었습니다.",
                        )
                    elif res.get("status") == "mode_updated":
                        planned = res.get("planned") or {}
                        say(text=planned.get("message") or "저장소 모드를 변경했습니다.")
                except Exception as e:
                    say(text=f"⚠️ RSS 수집 중 오류가 발생했습니다: {e}")

            threading.Thread(target=_run_slack_rss, daemon=True).start()
            return True

        if tool_name in ("open_rss_picker_for_slack_tool", "custom_rss_picker"):
            if not channel_id:
                say(text="⚠️ 선택 창을 열지 못했습니다: channel 값이 없습니다.")
                return True
            open_rss_picker(
                channel_id=channel_id,
                client=client,
                limit=args.get("limit"),
                storage_mode=args.get("storage_mode"),
            )
            return True

        if tool_name in ("query_stored_news", "open_stored_news_picker_for_slack_tool"):
            say(text="🔍 저장된 뉴스 데이터를 불러오는 중이에요...")
            active_backend = (get_active_storage_backend() or "sqlite").strip().lower()
            target_backend = (
                args.get("storage_backend")
                or args.get("target_backend")
                or active_backend
            )
            target_sqlite = (
                None
                if str(target_backend).strip().lower() in ("postgres", "postgresql", "neon")
                else (args.get("sqlite_path") or DEFAULT_SQLITE_PATH)
            )
            open_stored_news_picker_for_slack_tool(
                channel=channel_id,
                keyword=args.get("keyword"),
                category=args.get("category"),
                source=args.get("source"),
                days=args.get("days"),
                storage_backend=target_backend,
                sqlite_path=target_sqlite,
                client=client,
            )
            return True
    finally:
        reset_slack_runtime_context(token)

    return False


# --- 뉴스 전용 Slack Bolt 핸들러 등록 ---


def register_slack_news_handlers(bolt_app: App) -> None:
    """slack_bolt App에 뉴스·RSS·저장소·스케줄 관련 이벤트/액션/모달을 등록합니다."""

    @bolt_app.view(FILENAME_MODAL_CALLBACK_ID)
    def _on_sqlite_export_filename_view(ack, body, client):
        result = handle_sqlite_export_filename_modal_submit(body=body, client=client)
        if result:
            ack(**result)
        else:
            ack()

    @bolt_app.action("rss_picker_limit_edit")
    def _on_rss_picker_limit_edit_action(ack, body, client):
        ack()
        open_rss_picker_limit_modal(body=body, client=client)

    @bolt_app.action("rss_picker_schedule_edit")
    def _on_rss_picker_schedule_edit_action(ack, body, client):
        ack()
        open_rss_picker_schedule_modal(body=body, client=client)

    @bolt_app.view(LIMIT_MODAL_CALLBACK_ID)
    def _on_rss_picker_limit_modal_view(ack, body, client):
        result = handle_rss_picker_limit_modal_submit(body=body, client=client)
        if result:
            ack(**result)
        else:
            ack()

    @bolt_app.view(SCHEDULE_MODAL_CALLBACK_ID)
    def _on_rss_picker_schedule_modal_view(ack, body, client):
        result = handle_rss_picker_schedule_modal_submit(body=body, client=client)
        if result:
            ack(**result)
        else:
            ack()

    @bolt_app.action(re.compile(r"^rss_picker_"))
    def _on_rss_picker_actions(ack, body, client):
        ack()
        action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""

        def _on_submit(
            ch: str,
            mode: str,
            selected: list[str],
            lim: Any,
            st_mode: Optional[str],
            schedule_cfg: Optional[Dict[str, Any]] = None,
        ) -> None:
            if schedule_cfg and schedule_cfg.get("enabled"):
                limit_hint = f" {lim}개씩" if lim is not None else ""
                req_text = f"{mode}:{','.join(selected)}{limit_hint}".strip()
                plan = ensure_schedule_plan(
                    plan={
                        "started_at": datetime.now(),
                        "deadline": schedule_cfg["deadline"],
                        "interval_sec": schedule_cfg["interval_seconds"],
                        "request_text": req_text,
                    },
                    user_request=req_text,
                )
                threading.Thread(
                    target=_worker_start_rss_schedule,
                    kwargs={
                        "plan": plan,
                        "channel_id": ch,
                        "client": client,
                        "say": lambda text: client.chat_postMessage(channel=ch, text=text),
                    },
                    daemon=True,
                ).start()
                return

            threading.Thread(
                target=collect_selected_rss_for_slack,
                args=(ch, mode, selected, lim, st_mode),
                daemon=True,
            ).start()

        handle_rss_picker_action(
            action_id=action_id,
            body=body,
            client=client,
            on_submit_collect=_on_submit,
        )

    @bolt_app.action("rss_data_open_search_modal")
    def _on_rss_data_search_modal_open_action(ack, body, client):
        ack()
        open_rss_data_search_modal(body=body, client=client)

    @bolt_app.action(re.compile(r"^rss_data_modal_"))
    def _on_rss_data_modal_actions(ack, body, client):
        ack()
        action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
        try:
            handle_rss_data_modal_action(action_id=action_id, body=body, client=client)
        except Exception as e:
            print(f"[MODAL_ACTION_ERR] action_id={action_id}: {e}")

    @bolt_app.view(FILTER_MODAL_CALLBACK_ID)
    def _on_rss_data_search_modal_view(ack, body, client):
        result = handle_rss_data_search_modal_submit(body=body, client=client)
        if result:
            ack(**result)
        else:
            ack()

    @bolt_app.action(re.compile(r"^rss_data_"))
    def _on_rss_data_picker_actions(ack, body, client):
        ack()
        action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
        handle_rss_data_picker_action(
            action_id=action_id,
            body=body,
            client=client,
        )

    @bolt_app.action(re.compile(r"^sqlite_export_"))
    def _on_sqlite_export_actions(ack, body, client):
        ack()
        action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
        handle_sqlite_export_action(
            action_id=action_id,
            body=body,
            client=client,
            execute_export_fn=execute_sqlite_export_for_slack_tool,
        )

    @bolt_app.action(re.compile(r"^sqlite_delete_"))
    def _on_sqlite_delete_actions(ack, body, client):
        ack()
        action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
        handle_sqlite_delete_action(
            action_id=action_id,
            body=body,
            client=client,
            execute_delete_fn=execute_news_delete_for_slack_tool,
        )


def handle_news_mention_precheck(
    *,
    user_text: str,
    attached_files: list[Any],
    say: Any,
) -> bool:
    """!stop, --help, 파일 첨부 등 뉴스/공통 멘션 전처리를 처리합니다."""
    if user_text.strip().lower() == "!stop":
        handle_stop_command(say)
        return True

    help_topic = parse_help_topic(user_text)
    if help_topic:
        say(text=get_rss_crawling_guide(help_topic))
        return True

    if attached_files:
        process_slack_files(
            attached_files,
            say=say,
            sqlite_path=DEFAULT_SQLITE_PATH,
        )
        if not user_text:
            return True

    return False


def handle_news_message_event(
    *,
    raw_text: str,
    cleaned_text: str,
    channel_id: str,
    attached_files: list[Any],
    client: Any,
    say: Any,
) -> None:
    """일반 메시지 이벤트에서 활성 뉴스 피커 만료, !stop, 파일 처리를 담당합니다."""
    if channel_id:
        expire_active_picker(
            channel_id=channel_id,
            client=client,
            reason="새 채팅이 입력되어 이전 RSS 수동 선택 창은 비활성화되었습니다.",
        )
        expire_active_data_picker(
            channel_id=channel_id,
            client=client,
            reason="새 채팅이 입력되어 이전 저장 뉴스 조회 창은 비활성화되었습니다.",
        )

    if raw_text.lower() == "!stop":
        handle_stop_command(say)
        return

    if attached_files:
        process_slack_files(attached_files, say=say)
        if not cleaned_text:
            return


if __name__ == "__main__":
    mcp.run()