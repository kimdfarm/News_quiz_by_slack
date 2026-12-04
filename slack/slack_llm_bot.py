import importlib.util
import os
import re
import sys
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from slack.quiz_mcp.uikit.Quiz_list import expire_active_quiz_list
from slack.news_mcp.rss_data_select_picker_ui import expire_active_data_picker

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_THIS_DIR)
_MCP_DIR = os.path.join(_BASE_DIR, "mcp")

for _p in (_BASE_DIR, _THIS_DIR, _MCP_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import json
from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH, get_active_storage_backend
from NEWS.crawler.sqlite_store import init_sqlite_db
from QUIZ.router.quiz_tool_router import VALID_QUIZ_TOOLS, route_quiz_tool
from slack.llm_router import choose_mcp_tool, unwrap_tool_args
from slack.news_mcp.slack_news_mcp_server import (
    handle_news_mention_precheck,
    handle_news_message_event,
    handle_news_router_tool,
    register_slack_news_handlers,
)
from slack.quiz_mcp.quiz_news_fetcher import get_recent_news_for_quiz
from slack.quiz_mcp.uikit.delete_ui import expire_active_delete_ui
from slack.quiz_mcp.slack_quiz_mcp_server import (
    format_quiz_mcp_response_for_slack,
    get_mcp_quiz_tool,
    handle_thread_quiz_id_only_request,
    invoke_mcp_quiz_tool,
    register_slack_quiz_handlers,
    _extract_quiz_id_from_text,
    _bind_channel_quiz,
        _find_quiz_record,
        get_core_dbms,
)

load_dotenv()

QUIZ_EVAL_KEYWORDS = ("평가해줘", "채점해줘", "피드백 줘", "제출한 거", "제출한 답안")
QUIZ_HINT_KEYWORDS = (
    "퀴즈",
    "문제 출제",
    "단답형",
    "객관식",
    "서술형",
    "ox",
    "OX",
    "빈칸",
    "선택한 뉴스",
    "선택한 자료",
    "고른 자료",
)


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
register_slack_news_handlers(app)
register_slack_quiz_handlers(app)


def _clean_mention_text(text: str) -> str:
    return re.sub(r"<@[A-Z0-9_]+>", "", text or "").strip()


def _try_handle_quiz_evaluation(
    *,
    tool: str,
    args: Dict[str, Any],
    user_text: str,
    user_id: str,
    channel_id: str,
    thread_ts: Optional[str],
    say: Any,
) -> bool:
    is_eval = tool == "evaluate_submitted_quiz" or any(k in user_text for k in QUIZ_EVAL_KEYWORDS)
    if not is_eval:
        return False

    eval_args = dict(args or {})
    eval_args.setdefault("user_id", user_id)
    eval_args.setdefault("channel_id", channel_id)
    if thread_ts:
        eval_args.setdefault("thread_ts", thread_ts)

    payload = invoke_mcp_quiz_tool("evaluate_submitted_quiz", eval_args, user_text=user_text)
    res = (payload or {}).get("result") or {}
    out_text = (
        res.get("feedback_text")
        if payload.get("ok") and res.get("feedback_text")
        else f"⚠️ 평가 도구 실행 중 오류가 발생했습니다: {payload.get('error')}"
    )
    say_kwargs: Dict[str, Any] = {"text": out_text}
    if thread_ts:
        say_kwargs["thread_ts"] = thread_ts
    say(**say_kwargs)
    return True


def _try_handle_quiz_request(
    *,
    tool: str,
    args: Dict[str, Any],
    user_text: str,
    channel_id: str,
    say: Any,
    thread_ts: Optional[str] = None,
) -> bool:
    """quiz_tool_router 기반으로 선택된 tool을 slack_quiz_mcp_server에서 추출해 실행합니다."""
    is_quiz_hint = (
        tool in VALID_QUIZ_TOOLS
        or tool in {
            "get_recent_news_for_quiz",
            "create_quiz_with_template",
            "manage_quiz_project_db",
            "list_project_quiz_jsons",
            "delete_project_quiz_items",
            "extract_project_quiz_fields",
        }
        or any(k in user_text for k in QUIZ_HINT_KEYWORDS)
    )
    if not is_quiz_hint:
        return False

    routed = route_quiz_tool(
        user_text=user_text,
        context={
            "initial_tool": tool,
            "initial_args": args,
            "channel_id": channel_id,
        },
    )
    routed_tool = str((routed or {}).get("tool") or "").strip()
    if not routed_tool or routed_tool == "none" or routed_tool not in VALID_QUIZ_TOOLS:
        return False

    if get_mcp_quiz_tool(routed_tool) is None:
        return False

    routed_args = dict(unwrap_tool_args(routed) or {})
    routed_args.pop("tool", None)
    if channel_id and not routed_args.get("channel_id"):
        routed_args["channel_id"] = channel_id

    payload = invoke_mcp_quiz_tool(routed_tool, routed_args, user_text=user_text)
    if not isinstance(payload, dict):
        payload = {
            "ok": False,
            "error": f"`{routed_tool}` 실행 결과가 비어 있습니다(None).",
        }

    formatted = format_quiz_mcp_response_for_slack(routed_tool, payload)
    if isinstance(formatted, dict):
        msg_text = formatted.get("text") or ""
        msg_blocks = formatted.get("blocks")
    else:
        msg_text = str(formatted or "")
        msg_blocks = None

    say_kwargs: Dict[str, Any] = {"text": msg_text or "퀴즈 목록을 조회했습니다."}
    if msg_blocks:
        say_kwargs["blocks"] = msg_blocks
    if thread_ts:
        say_kwargs["thread_ts"] = thread_ts
    try:
        resp = say(**say_kwargs)
        print(f"[SLACK_SAY_OK] tool={routed_tool} ts={resp.get('ts') if isinstance(resp, dict) else resp}", file=sys.stderr)
    except Exception as exc:
        print(f"[SLACK_SAY_ERR] tool={routed_tool} err={exc}", file=sys.stderr)
        say_kwargs.pop("blocks", None)
        say(**say_kwargs)
    # slack_llm_bot.py (_try_handle_quiz_request 내부 say(**say_kwargs) 성공 직후)
    posted_ts = str(
        resp.get("ts")
        if isinstance(resp, dict)
        else (getattr(resp, "data", {}) or {}).get("ts") or ""
    ).strip()
    res_body = (payload or {}).get("result") or {}
    rec_obj = res_body.get("quiz_record") if isinstance(res_body.get("quiz_record"), dict) else res_body
    posted_qid = str(
        rec_obj.get("quiz_id")
        or res_body.get("quiz_id")
        or _extract_quiz_id_from_payload(payload)
        or ""
    ).strip()
    _LIST_ALL_HINTS = ("퀴즈 데이터 조회", "퀴즈 조회", "퀴즈 목록", "저장된 퀴즈")
    if any(h in user_text for h in _LIST_ALL_HINTS) and "quiz_" not in user_text:
        routed_args.pop("topic", None)
        routed_args.pop("quiz_id", None)
        routed_args.pop("keyword", None)
    if posted_ts and posted_qid and not thread_ts:
        try:
            from slack.quiz_mcp.slack_quiz_mcp_server import get_core_dbms, _find_quiz_record

            dbms = get_core_dbms()
            full_rec = _find_quiz_record(dbms, quiz_id=posted_qid) or (
                rec_obj if isinstance(rec_obj, dict) else {"quiz_id": posted_qid}
            )
            dbms.save_quiz(
                topic=str(full_rec.get("topic") or "general"),
                quiz_record=full_rec,
                thread_ts=posted_ts,
                channel_id=channel_id,
            )
            _bind_channel_quiz(
                dbms,
                channel_id=channel_id,
                quiz_id=posted_qid,
                topic=str(full_rec.get("topic") or "general"),
                thread_ts=posted_ts,
            )
        except Exception as exc:
            print(f"[THREAD_BIND_ERR] ts={posted_ts} qid={posted_qid} err={exc}", file=sys.stderr)

    
    
    


@app.event("app_mention")
def handle_mention(event, say, client):
    user_text = _clean_mention_text(event.get("text", ""))
    thread_ts = event.get("thread_ts")
    channel_id = event.get("channel") or ""
    user_id = event.get("user") or ""
    attached_files = event.get("files") or []

    if not user_text:
        say_kwargs: Dict[str, Any] = {"text": "명령을 입력해 주세요. (`--help`로 확인)"}
        if thread_ts:
            say_kwargs["thread_ts"] = thread_ts
        say(**say_kwargs)
        return

    # 스레드(thread_ts) 멘션이면 일반 도구를 실행하지 않고 quiz_id 스레드 전용 처리만 수행
    if thread_ts:
        _try_handle_thread_quiz_only(
            event=event,
            user_text=user_text,
            channel_id=channel_id,
            user_id=user_id,
            client=client,
        )
        return

    if not any(k in user_text for k in ("퀴즈 목록", "저장된 퀴즈", "퀴즈 조회")):
        expire_active_quiz_list(
            channel_id=channel_id,
            client=client,
            reason="새 요청이 입력되어 이전 퀴즈 목록 창이 비활성화되었습니다.",
        )
    if not any(k in user_text for k in ("퀴즈 삭제", "문제 삭제", "삭제해줘")):
        expire_active_delete_ui(
            channel_id=channel_id,
            client=client,
            reason="새 요청이 입력되어 이전 삭제 창이 비활성화되었습니다.",
        )
    if not any(k in user_text for k in QUIZ_HINT_KEYWORDS):
        expire_active_data_picker(
            channel_id=channel_id,
            client=client,
            reason="새 요청이 입력되어 이전 저장 뉴스 조회 창이 비활성화되었습니다.",
        )

    if handle_news_mention_precheck(
        user_text=user_text,
        attached_files=attached_files,
        say=say,
    ):
        return

    chosen = choose_mcp_tool(user_text) or {}
    args = unwrap_tool_args(chosen if isinstance(chosen, dict) else {})
    tool = str(chosen.get("tool") or "none")

    if _try_handle_quiz_evaluation(
        tool=tool,
        args=args,
        user_text=user_text,
        user_id=user_id,
        channel_id=channel_id,
        thread_ts=thread_ts,
        say=say,
    ):
        return

    if _try_handle_quiz_request(
        tool=tool,
        args=args,
        user_text=user_text,
        channel_id=channel_id,
        say=say,
        thread_ts=thread_ts,
    ):
        return

    is_human_event = bool(
        channel_id and not event.get("bot_id") and event.get("subtype") != "bot_message"
    )
    if handle_news_router_tool(
        tool_name=tool,
        chosen=chosen,
        user_text=user_text,
        channel_id=channel_id,
        client=client,
        say=say,
        thread_ts=thread_ts,
        mcp_tools=mcp_tools,
        is_human_event=is_human_event,
    ):
        return

    if tool == "none":
        say(
            text=(
                f"'{user_text}' 요청은 실행할 도구를 확정하지 못했어요 🤔\n"
                "아래 중 원하는 작업이 있다면 예시처럼 다시 말씀해 주세요!\n"
                "• *뉴스 수집 / 스케줄*: `과학 뉴스 5개 모아줘` / `1시간마다 IT 뉴스 수집해줘`\n"
                "• *저장소 조회 / 통계*: `저장된 뉴스 조회해줘` / `현재 저장소 통계 알려줘`\n"
                "• *뉴스 퀴즈 생성 / 관리*: `반도체 뉴스로 서술형 문제 만들어줘` / `선택한 뉴스로 문제 만들어줘`\n"
                "• 자세한 명령어 가이드가 필요하면 `--help`를 입력해 주세요."
            )
        )

def _extract_quiz_id_from_payload(obj: Any) -> str:
    if isinstance(obj, dict):
        for key in ("quiz_id", "id"):
            val = str(obj.get(key) or "").strip()
            if val.startswith("quiz_"):
                return val
        for v in obj.values():
            found = _extract_quiz_id_from_payload(v)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _extract_quiz_id_from_payload(item)
            if found:
                return found
    return ""

def _try_handle_thread_quiz_only(
    *,
    event: Dict[str, Any],
    user_text: str,
    channel_id: str,
    user_id: str,
    client: Any,
) -> bool:
    thread_ts = str(event.get("thread_ts") or "").strip()
    if not thread_ts:
        return False

    parent_text = ""
    resolved_qid = ""
    if channel_id:
        try:
            replies = client.conversations_replies(channel=channel_id, ts=thread_ts, limit=30)
            
            msgs = (replies or {}).get("messages") or []
            chunks = []
            for m in msgs:
                m_ts = str(m.get("ts") or "").strip()
                if m_ts:
                    chunks.append(f"[ts:{m_ts}]")
                if m.get("text"):
                    chunks.append(str(m["text"]))
                for b in m.get("blocks") or []:
                    chunks.append(json.dumps(b, ensure_ascii=False))
            parent_text = "\n".join(chunks)
        except Exception:
            pass
        if not _extract_quiz_id_from_text(parent_text) and channel_id:
            try:
                hist = client.conversations_history(channel=channel_id, limit=15)
                for hm in (hist or {}).get("messages") or []:
                    blob = json.dumps(hm, ensure_ascii=False)
                    if _extract_quiz_id_from_text(blob):
                        parent_text = f"{parent_text}\n[CHANNEL_RECENT_QUIZ_MSG]\n{blob}"
                        break
            except Exception:
                pass

    return handle_thread_quiz_id_only_request(
        client=client,
        user_id=user_id,
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_text=user_text,
        parent_message_text=parent_text,
        quiz_id=resolved_qid or None,
    )

@app.event("message")
def handle_message_events(event, say, client):
    if event.get("subtype") == "bot_message" or event.get("bot_id"):
        return

    raw_text = (event.get("text") or "").strip()
    if re.search(r"<@[A-Z0-9_]+>", raw_text):
        return

    channel_id = event.get("channel") or ""
    user_id = event.get("user") or ""
    cleaned_text = _clean_mention_text(raw_text)
    attached_files = event.get("files") or []

    # 스레드 일반 메시지(멘션 없이 답글)도 quiz_id 스레드 전용 처리로 연결
    if event.get("thread_ts") and cleaned_text:
        if _try_handle_thread_quiz_only(
            event=event,
            user_text=cleaned_text,
            channel_id=channel_id,
            user_id=user_id,
            client=client,
        ):
            return

    handle_news_message_event(
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        channel_id=channel_id,
        attached_files=attached_files,
        client=client,
        say=say,
    )
if __name__ == "__main__":
    current_backend = get_active_storage_backend()
    if current_backend == "postgres" and os.getenv("DATABASE_URL"):
        from database import init_db

        init_db()
    elif current_backend == "sqlite":
        init_sqlite_db(DEFAULT_SQLITE_PATH)

    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()