from contextvars import ContextVar
import json
from typing import Any, Dict, Optional
from NEWS.core.storage_backend import _resolve_sqlite_path, fetch_recent_news
from NEWS.crawler.plan_sources_from_request import plan_sources_from_request
from NEWS.crawler.rss_base_crawler import crawl_multiple_rss_sources
from NEWS.crawler.server_reader import load_issues_with_perspectives
from slack.news_mcp.progress_reporter import (
    SlackTwoMessageProgressReporter,
    make_slack_progress_callback,
)
from NEWS.core.schedule_planner import parse_schedule_plan
from slack.llm_router import extract_json, invoke_llm_with_fallback
from slack.news_mcp.schedule_worker import (
    get_schedule_status,
    handle_stop_command,
    start_rss_schedule,
    stop_rss_schedule,
)


try:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass


mcp = _MCPServerClass("slack-news-mcp")


@mcp.tool()
def collect_rss_for_slack_tool(
    request_text: str,
    channel: str,
    bot_token: Optional[str] = None,
    thread_ts: Optional[str] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Slack 요청에 맞춰 RSS 크롤링을 실행하면서
    진행 중 메시지 1개(chat.update) + 완료 메시지 1개(총 2개)로 안내합니다.
    """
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
            "message": planned.get("message")
            or "수집할 RSS 소스를 찾지 못했습니다.",
        }
        reporter.finish(result)
        result["message_count_sent"] = 2
        return result

    state_holder: Dict[str, int] = {
        "step": 0,
        "total": len(configs),
        "saved_so_far": 0,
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
        )
        saved_now = int(single_res.get("saved_total") or 0)
        grand_total += saved_now
        total_skipped += int(single_res.get("skipped_total") or 0)
        total_backup += int(single_res.get("backup_total") or 0)
        state_holder["saved_so_far"] = grand_total

        per_source.extend(single_res.get("sources") or [])
        all_articles.extend(single_res.get("articles") or [])

        reporter.on_progress_event(
            f"step={idx}|total={len(configs)}|source={source_name}|category={category}|saved_so_far={grand_total}"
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
    """
    저장된 기존 뉴스 기사를 조회해 Slack 쪽 재작성/가공 단계에서 쓸 수 있게 반환합니다.
    """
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
    """
    이슈 및 기자별 관점 데이터를 조회해 Slack 쪽 재작성/가공 단계에 전달합니다.
    """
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

def collect_selected_rss_for_slack(
    channel: str,
    mode: str,
    selected_items: list[str],
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    수동 피커에서 선택된 이름(언론사/카테고리 키) 또는 카테고리 목록을
    자연어 요청 문구로 변환해 2-메시지 수집 흐름을 실행합니다.
    """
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

from slack.news_mcp.rss_picker_ui import open_rss_picker


@mcp.tool()
def open_rss_picker_for_slack_tool(
    channel: str,
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    사용자가 RSS 언론사 또는 카테고리를 직접 고르려는 커스텀 선택 요청 시
    Slack에 인터랙티브 선택 UI(1개 메시지)를 띄웁니다.
    """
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

_SLACK_RUNTIME_CTX: ContextVar[Dict[str, Any]] = ContextVar(
    "slack_runtime_ctx", default={}
)


def set_slack_runtime_context(
    *,
    channel_id: Optional[str] = None,
    client: Any = None,
    say: Any = None,
    mcp_tools: Any = None,
):
    token = _SLACK_RUNTIME_CTX.set(
        {
            "channel_id": channel_id,
            "client": client,
            "say": say,
            "mcp_tools": mcp_tools,
        }
    )
    return token


def reset_slack_runtime_context(token: Any) -> None:
    _SLACK_RUNTIME_CTX.reset(token)


def _llm_json_for_plan(prompt: str) -> Optional[Dict[str, Any]]:
    from langchain_core.messages import HumanMessage

    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.0,
        max_tokens=180,
        prefer_local=True,
    )
    return extract_json(raw or "")


def _llm_text_for_plan(prompt: str) -> Optional[str]:
    from langchain_core.messages import HumanMessage, SystemMessage

    return invoke_llm_with_fallback(
        messages=[
            SystemMessage(content="오직 정제된 수집 요청 한 문장만 출력하세요."),
            HumanMessage(content=prompt),
        ],
        temperature=0.0,
        max_tokens=150,
        prefer_local=True,
    )


@mcp.tool()
def start_periodic_rss_schedule(
    user_request: str,
    interval_seconds: Optional[float] = None,
    until_iso: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    request_text: Optional[str] = None,
) -> str:
    """
    주기적으로 RSS 뉴스를 수집하는 스케줄을 시작합니다.
    예: '13시 20분까지 4분마다 IT 뉴스 5개씩 수집', '1시간 동안 10분 간격으로 경제 뉴스 수집'
    """
    ctx = _SLACK_RUNTIME_CTX.get() or {}
    channel_id = ctx.get("channel_id")
    client = ctx.get("client")
    say = ctx.get("say")
    mcp_tools = ctx.get("mcp_tools")

    chosen_hint: Dict[str, Any] = {}
    if interval_seconds is not None:
        chosen_hint["interval_seconds"] = interval_seconds
    if until_iso:
        chosen_hint["until_iso"] = until_iso
    if duration_seconds is not None:
        chosen_hint["duration_seconds"] = duration_seconds
    if request_text:
        chosen_hint["request_text"] = request_text

    plan = parse_schedule_plan(
        user_text=user_request,
        chosen=chosen_hint,
        llm_json_fn=_llm_json_for_plan,
        llm_text_fn=_llm_text_for_plan,
    )
    started_plan = start_rss_schedule(
        plan=plan,
        channel_id=channel_id,
        client=client,
        say=say,
        mcp_tools=mcp_tools,
    )
    return json.dumps(
        {
            "status": "started",
            "started_at": started_plan["started_at_iso"],
            "deadline": started_plan["deadline_iso"],
            "interval_sec": started_plan["interval_sec"],
            "interval_text": started_plan["interval_text"],
            "request_text": started_plan["request_text"],
            "target_summary": started_plan.get("target_summary", ""),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def stop_periodic_rss_schedule() -> str:
    """현재 실행 중인 주기 RSS 수집 스케줄을 중단합니다."""
    ctx = _SLACK_RUNTIME_CTX.get() or {}
    say = ctx.get("say")
    if callable(say):
        handle_stop_command(say=say)
    result = stop_rss_schedule()
    return json.dumps(result, ensure_ascii=False, default=str)


@mcp.tool()
def get_periodic_rss_schedule_status() -> str:
    """현재 주기 RSS 수집 스케줄의 활성 여부와 표준 시간 설정을 조회합니다."""
    status = (
        get_schedule_status()
        if callable(globals().get("get_schedule_status"))
        else {"active": False}
    )
    return json.dumps(status, ensure_ascii=False, default=str)

if __name__ == "__main__":
    mcp.run()