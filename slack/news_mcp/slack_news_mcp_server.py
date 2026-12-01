from contextvars import ContextVar
import json
from typing import Any, Dict, Optional

from NEWS.core.storage_backend import _resolve_sqlite_path, fetch_recent_news
from NEWS.crawler.plan_sources_from_request import plan_sources_from_request
from NEWS.crawler.rss_base_crawler import crawl_multiple_rss_sources
from NEWS.crawler.schedule import plan_rss_schedule as _core_plan_rss_schedule
from NEWS.crawler.server_reader import load_issues_with_perspectives
from slack.news_mcp.progress_reporter import (
    SlackTwoMessageProgressReporter,
    make_slack_progress_callback,
)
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
from slack.news_mcp.rss_data_select_picker_ui import open_rss_data_picker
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
            sqlite_path=cfg.get("sqlite_path") or sqlite_path or _resolve_sqlite_path(None),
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
        sqlite_path=sqlite_path or _resolve_sqlite_path(None),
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

if __name__ == "__main__":
    mcp.run()