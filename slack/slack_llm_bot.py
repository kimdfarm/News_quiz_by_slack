from datetime import datetime
import importlib.util
import os
import re
import sys
import threading
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_THIS_DIR)
_MCP_DIR = os.path.join(_BASE_DIR, "mcp")

for _p in (_BASE_DIR, _THIS_DIR, _MCP_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH, get_active_storage_backend
from NEWS.crawler.plan_sources_from_request import get_rss_crawling_guide, parse_help_topic
from NEWS.crawler.schedule import ensure_schedule_plan
from NEWS.crawler.sqlite_store import init_sqlite_db
from QUIZ.router.quiz_tool_router import route_quiz_tool
from slack.llm_router import (
    choose_mcp_tool,
    resolve_backend_value_with_llm,
    resolve_positive_int_with_llm,
    unwrap_tool_args,
)
from slack.news_mcp.rss_data_select_picker_ui import (
    FILTER_MODAL_CALLBACK_ID,
    expire_active_data_picker,
    handle_rss_data_modal_action,
    handle_rss_data_picker_action,
    handle_rss_data_search_modal_submit,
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
    start_rss_schedule,
    stop_rss_schedule,
)
from slack.news_mcp.slack_news_mcp_server import (
    collect_rss_for_slack_tool,
    collect_selected_rss_for_slack,
    execute_news_delete_for_slack_tool,
    execute_sqlite_export_for_slack_tool,
    get_sqlite_file_info_for_slack_tool,
    get_storage_stats_for_slack_tool,
    get_storage_status_for_slack_tool,
    open_stored_news_picker_for_slack_tool,
    request_news_delete_confirmation_for_slack_tool,
    request_sqlite_export_confirmation_for_slack_tool,
    reset_slack_runtime_context,
    set_slack_runtime_context,
    set_storage_backend_for_slack_tool,
    sync_postgres_to_sqlite_for_slack_tool,
    sync_sqlite_to_postgres_for_slack_tool,
)
from slack.news_mcp.sqlite_delete_confirm_ui import handle_sqlite_delete_action
from slack.news_mcp.sqlite_export_confirm_ui import (
    FILENAME_MODAL_CALLBACK_ID,
    handle_sqlite_export_action,
    handle_sqlite_export_filename_modal_submit,
)
from slack.news_mcp.storage_file_ops import process_slack_files
from slack.quiz_mcp.slack_quiz_mcp_server import (
    dispatch_quiz_request_for_slack_tool,
    generate_quiz_for_slack_tool,
    handle_quiz_choice_submit_for_slack,
    handle_quiz_essay_open_for_slack,
    handle_quiz_essay_submit_for_slack,
    handle_quiz_thread_for_slack,
    manage_quiz_project_for_slack_tool,
    reset_slack_quiz_context,
    set_slack_quiz_context,
)
from slack.quiz_mcp.quiz_news_fetcher import (
    get_recent_news_for_quiz,
    patch_quiz_engine_fetcher,
)

patch_quiz_engine_fetcher()
QUIZ_ALL_TOOLS = {
    "get_recent_news_for_quiz",
    "create_quiz_with_template",
    "manage_quiz_project_db",
    "list_project_quiz_jsons",
    "delete_project_quiz_items",
    "extract_project_quiz_fields",
    "generate_quiz_from_sources_tool",
    "regenerate_quiz_tool",
    "index_external_documents_tool",
    "sync_quiz_rag_index_tool",
    "list_quiz_topics_tool",
    "query_quizzes_tool",
    "import_quiz_records_tool",
    "delete_quiz_tool",
    "export_quiz_bundle_tool",
}
load_dotenv()


def _resolve_server_path() -> str:
    candidates = [
        os.path.join(_BASE_DIR, "NEWS", "mcp", "news_mcp_server.py"),
        os.path.join(_MCP_DIR, "news_mcp_server.py"),
        os.path.join(_BASE_DIR, "news_mcp_server.py"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


_spec = importlib.util.spec_from_file_location("news_mcp_server", _resolve_server_path())
mcp_tools: Any = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
if not hasattr(mcp_tools, "get_recent_news_for_quiz"):
    setattr(mcp_tools, "get_recent_news_for_quiz", get_recent_news_for_quiz)

app = App(token=os.environ.get("SLACK_BOT_TOKEN"))

_SCHEDULE_PLAN_TOOLS = {"plan_rss_schedule"}
_SCHEDULE_START_TOOLS = {"start_rss_schedule"}
_SCHEDULE_STOP_TOOLS = {"stop_rss_schedule"}
_SCHEDULE_STATUS_TOOLS = {"get_rss_schedule_status"}

_STORAGE_MCP_TOOLS = {
    "set_storage_backend",
    "get_sqlite_file_info",
    "get_storage_status",
    "get_storage_stats",
    "sync_sqlite_to_postgres",
    "sync_postgres_to_sqlite",
}


def _clean_mention_text(text: str) -> str:
    return re.sub(r"<@[A-Z0-9_]+>", "", text or "").strip()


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


def _try_handle_storage_mcp_tool(
    tool_name: str,
    args: Dict[str, Any],
    *,
    user_text: str,
    channel_id: str,
    client: Any,
    say: Any,
    thread_ts: Optional[str] = None,
) -> bool:
    if tool_name not in _STORAGE_MCP_TOOLS:
        return False

    token = set_slack_runtime_context(
        channel_id=channel_id,
        client=client,
        say=say,
        thread_ts=thread_ts,
        mcp_tools=mcp_tools,
    )
    try:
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
    finally:
        reset_slack_runtime_context(token)

    return False


def _try_handle_schedule_tool(
    tool_name: str,
    chosen: Dict[str, Any],
    *,
    user_text: str,
    channel_id: str,
    client: Any,
    say: Any,
    thread_ts: Optional[str] = None,
) -> bool:
    if tool_name not in (
        _SCHEDULE_PLAN_TOOLS
        | _SCHEDULE_START_TOOLS
        | _SCHEDULE_STOP_TOOLS
        | _SCHEDULE_STATUS_TOOLS
    ):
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
        if tool_name in _SCHEDULE_PLAN_TOOLS:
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

        if tool_name in _SCHEDULE_START_TOOLS:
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

            start_rss_schedule(
                plan=None,
                channel_id=channel_id,
                client=client,
                say=say,
                user_request=str(args.get("user_request") or user_text),
                chosen=args,
                storage_mode=args.get("storage_mode"),
                sqlite_path=args.get("sqlite_path"),
            )
            return True

        if tool_name in _SCHEDULE_STOP_TOOLS:
            handle_stop_command(say=say)
            return True

        if tool_name in _SCHEDULE_STATUS_TOOLS:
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
    except Exception as e:
        say(text=f"⚠️ 스케줄 처리 중 오류가 발생했습니다: {e}")
        return True
    finally:
        reset_slack_runtime_context(token)

    return False


@app.event("app_mention")
def handle_mention(event, say, client):
    user_text = _clean_mention_text(event.get("text", ""))
    thread_ts = event.get("thread_ts")
    if thread_ts and user_text:
        if handle_quiz_thread_for_slack(
            thread_ts=str(thread_ts),
            answer_text=user_text,
            user_id=event.get("user") or "unknown",
            say=say,
        ):
            return

    if user_text.strip().lower() == "!stop":
        handle_stop_command(say)
        return

    help_topic = parse_help_topic(user_text)
    if help_topic:
        say(text=get_rss_crawling_guide(help_topic))
        return

    attached_files = event.get("files") or []
    if attached_files:
        process_slack_files(
            attached_files,
            say=say,
            sqlite_path=DEFAULT_SQLITE_PATH,
        )
        if not user_text:
            return

    if not user_text:
        say(text="명령을 입력해 주세요. (`--help`로 확인)")
        return

    channel_id = event.get("channel") or ""
    chosen = choose_mcp_tool(user_text)
    tool = chosen.get("tool", "none")

    if tool == "none":
        say(
        text=(
            f"'{user_text}' 요청은 실행할 도구를 확정하지 못했어요 🤔\n"
            "아래 중 원하는 작업이 있다면 예시처럼 다시 말씀해 주세요!\n"
            "• *뉴스 수집 / 스케줄*: `과학 뉴스 5개 모아줘` / `1시간마다 IT 뉴스 수집해줘`\n"
            "• *저장소 조회 / 통계*: `저장된 뉴스 조회해줘` / `현재 저장소 통계 알려줘`\n"
            "• *뉴스 퀴즈 생성 / 관리*: `반도체 뉴스로 서술형 문제 만들어줘` / `퀴즈 목록 보여줘`\n"
            "• 자세한 명령어 가이드가 필요하면 `--help`를 입력해 주세요."
        )
    )   

    if tool in QUIZ_ALL_TOOLS:
        token = set_slack_quiz_context(
            channel_id=channel_id,
            client=client,
            say=say,
            thread_ts=event.get("thread_ts"),
            event=event,
            user_text=user_text,
            mcp_tools=mcp_tools,
        )
        try:
            dispatch_quiz_request_for_slack_tool(
                user_text=user_text,
                chosen=chosen,
            )
        finally:
            reset_slack_quiz_context(token)
        return
    if tool in _SCHEDULE_START_TOOLS:
        if not _has_valid_schedule_config(args, user_text):
            _open_fallback_picker_ui(
                channel_id=channel_id,
                client=client,
                limit=args.get("limit"),
                storage_mode=args.get("storage_mode"),
                initial_run_mode="schedule",
                reason_text="ℹ️ 스케줄 기간/주기 또는 대상 정보가 충분하지 않아 선택 UI를 열었습니다.",
            )
            return

        received_at = datetime.now()

        def _start_schedule_bg() -> None:
            token = set_slack_runtime_context(
                channel_id=channel_id,
                client=client,
                say=say,
                thread_ts=event.get("thread_ts"),
                mcp_tools=mcp_tools,
            )
            try:
                plan = ensure_schedule_plan(
                    plan=None,
                    user_request=str(args.get("user_request") or user_text),
                    chosen=args,
                    reference_now=received_at,
                )
                start_rss_schedule(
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
                reset_slack_runtime_context(token)

        threading.Thread(target=_start_schedule_bg, daemon=True).start()
        return

    if _try_handle_schedule_tool(
        tool,
        chosen,
        user_text=user_text,
        channel_id=channel_id,
        client=client,
        say=say,
        thread_ts=event.get("thread_ts"),
    ):
        return

    if _try_handle_storage_mcp_tool(
        tool,
        args,
        user_text=user_text,
        channel_id=channel_id,
        client=client,
        say=say,
        thread_ts=event.get("thread_ts"),
    ):
        return

    if tool == "delete_news_records":
        token = set_slack_runtime_context(
            channel_id=channel_id,
            client=client,
            say=say,
            thread_ts=event.get("thread_ts"),
            mcp_tools=mcp_tools,
        )
        try:
            request_news_delete_confirmation_for_slack_tool(
                user_text=user_text,
                tool_args=args,
                storage_backend=args.get("storage_backend"),
                sqlite_path=args.get("sqlite_path"),
                channel_id=channel_id,
                client=client,
            )
        finally:
            reset_slack_runtime_context(token)
        return

    if tool == "run_rss_by_request":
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
            return

        if channel_id and not event.get("bot_id") and event.get("subtype") != "bot_message":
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
        return

    if tool in ("open_rss_picker_for_slack_tool", "custom_rss_picker"):
        if not channel_id:
            say(text="⚠️ 선택 창을 열지 못했습니다: channel 값이 없습니다.")
            return
        open_rss_picker(
            channel_id=channel_id,
            client=client,
            limit=args.get("limit"),
            storage_mode=args.get("storage_mode"),
        )
        return

    if tool == "query_stored_news":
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
        token = set_slack_runtime_context(
            channel_id=channel_id,
            client=client,
            say=say,
            thread_ts=event.get("thread_ts"),
            mcp_tools=mcp_tools,
        )
        try:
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
        finally:
            reset_slack_runtime_context(token)
        return

    if tool in ("get_recent_news_for_quiz", "create_quiz_with_template"):
        token = set_slack_quiz_context(
            channel_id=channel_id,
            client=client,
            say=say,
            thread_ts=event.get("thread_ts"),
            event=event,
            user_text=user_text,
            mcp_tools=mcp_tools,
        )
        try:
            generate_quiz_for_slack_tool(
                user_text=user_text,
                keyword=args.get("keyword"),
                category=args.get("category"),
                question_type=args.get("question_type"),
                limit=args.get("limit") or 4,
                llm_rule=args.get("llm_rule"),
                custom_rubric=args.get("custom_rubric"),
            )
        finally:
            reset_slack_quiz_context(token)
        return

    if tool in (
        "manage_quiz_project_db",
        "list_project_quiz_jsons",
        "delete_project_quiz_items",
        "extract_project_quiz_fields",
    ):
        token = set_slack_quiz_context(
            channel_id=channel_id,
            client=client,
            say=say,
            thread_ts=event.get("thread_ts"),
            event=event,
            user_text=user_text,
            mcp_tools=mcp_tools,
        )
        try:
            manage_quiz_project_for_slack_tool(
                user_text=user_text,
                action=args.get("action"),
                topic=args.get("topic"),
                quiz_id=args.get("quiz_id"),
                keyword=args.get("keyword"),
                limit=args.get("limit"),
                template_style=args.get("template_style"),
                json_payload=args.get("json_payload"),
                file_path=args.get("file_path"),
                overwrite=bool(args.get("overwrite")),
                delete_all=bool(args.get("delete_all")),
            )
        finally:
            reset_slack_quiz_context(token)
        return


@app.view(FILENAME_MODAL_CALLBACK_ID)
def handle_sqlite_export_filename_view(ack, body, client):
    result = handle_sqlite_export_filename_modal_submit(body=body, client=client)
    if result:
        ack(**result)
    else:
        ack()


@app.action("quiz_choice_select")
def handle_quiz_radio_select(ack):
    ack()


@app.action("quiz_choice_submit")
def handle_quiz_submit_button(ack, body, client):
    ack()
    handle_quiz_choice_submit_for_slack(body=body, client=client)


@app.action("quiz_essay_modal_open")
def handle_essay_modal_open_action(ack, body, client):
    ack()
    handle_quiz_essay_open_for_slack(body=body, client=client)


@app.action("rss_picker_limit_edit")
def handle_rss_picker_limit_edit_action(ack, body, client):
    ack()
    open_rss_picker_limit_modal(body=body, client=client)


@app.action("rss_picker_schedule_edit")
def handle_rss_picker_schedule_edit_action(ack, body, client):
    ack()
    open_rss_picker_schedule_modal(body=body, client=client)


@app.view(LIMIT_MODAL_CALLBACK_ID)
def handle_rss_picker_limit_modal_view(ack, body, client):
    result = handle_rss_picker_limit_modal_submit(body=body, client=client)
    if result:
        ack(**result)
    else:
        ack()


@app.view(SCHEDULE_MODAL_CALLBACK_ID)
def handle_rss_picker_schedule_modal_view(ack, body, client):
    result = handle_rss_picker_schedule_modal_submit(body=body, client=client)
    if result:
        ack(**result)
    else:
        ack()


@app.view("quiz_essay_modal_submit")
def handle_essay_modal_submit_view(ack, body, client):
    ack()
    handle_quiz_essay_submit_for_slack(body=body, client=client)


@app.event("message")
def handle_message_events(event, say, client):
    if event.get("subtype") == "bot_message" or event.get("bot_id"):
        return

    channel_id = event.get("channel") or ""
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

    thread_ts = event.get("thread_ts")
    cleaned_text = _clean_mention_text(event.get("text") or "")
    if thread_ts and cleaned_text:
        if handle_quiz_thread_for_slack(
            thread_ts=str(thread_ts),
            answer_text=cleaned_text,
            user_id=event.get("user") or "unknown",
            say=say,
        ):
            return

    raw_text = (event.get("text") or "").strip()
    if re.search(r"<@[A-Z0-9_]+>", raw_text):
        return

    if raw_text.lower() == "!stop":
        handle_stop_command(say)
        return

    attached_files = event.get("files") or []
    if attached_files:
        process_slack_files(attached_files, say=say)
        if not cleaned_text:
            return


@app.action(re.compile(r"^rss_picker_"))
def handle_rss_picker_actions(ack, body, client):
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
                target=start_rss_schedule,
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


@app.action("rss_data_open_search_modal")
def handle_rss_data_search_modal_open_action(ack, body, client):
    ack()
    open_rss_data_search_modal(body=body, client=client)


@app.action(re.compile(r"^rss_data_modal_"))
def handle_rss_data_modal_actions(ack, body, client):
    ack()
    action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
    try:
        handle_rss_data_modal_action(action_id=action_id, body=body, client=client)
    except Exception as e:
        print(f"[MODAL_ACTION_ERR] action_id={action_id}: {e}")


@app.view(FILTER_MODAL_CALLBACK_ID)
def handle_rss_data_search_modal_view(ack, body, client):
    result = handle_rss_data_search_modal_submit(body=body, client=client)
    if result:
        ack(**result)
    else:
        ack()


@app.action(re.compile(r"^rss_data_"))
def handle_rss_data_picker_actions(ack, body, client):
    ack()
    action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
    handle_rss_data_picker_action(
        action_id=action_id,
        body=body,
        client=client,
    )


@app.action(re.compile(r"^sqlite_export_"))
def handle_sqlite_export_actions(ack, body, client):
    ack()
    action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
    handle_sqlite_export_action(
        action_id=action_id,
        body=body,
        client=client,
        execute_export_fn=execute_sqlite_export_for_slack_tool,
    )


@app.action(re.compile(r"^sqlite_delete_"))
def handle_sqlite_delete_actions(ack, body, client):
    ack()
    action_id = ((body.get("actions") or [{}])[0]).get("action_id") or ""
    handle_sqlite_delete_action(
        action_id=action_id,
        body=body,
        client=client,
        execute_delete_fn=execute_news_delete_for_slack_tool,
    )


if __name__ == "__main__":
    current_backend = get_active_storage_backend()
    if current_backend == "postgres" and os.getenv("DATABASE_URL"):
        from database import init_db

        init_db()
    elif current_backend == "sqlite":
        init_sqlite_db(DEFAULT_SQLITE_PATH)

    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()