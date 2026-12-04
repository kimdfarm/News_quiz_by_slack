from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS

from slack.quiz_mcp.quiz_tools import core_mcp, format_quiz_mcp_response_for_slack
from slack.quiz_mcp.registry import (
    MCP_QUIZ_TOOL_FUNCS,
    create_slack_app,
    get_mcp_quiz_tool,
    invoke_mcp_quiz_tool,
)
from slack.quiz_mcp.slack_handlers import register_slack_quiz_handlers
from slack.quiz_mcp.thread_quiz_tools import (
    THREAD_QUIZ_ID_TOOL_FUNCS,
    handle_thread_quiz_id_only_request,
    invoke_thread_quiz_id_tool,
    post_thread_quiz_id_reply,
)
_QUIZ_ID_PATTERN = re.compile(r"\b(quiz_[A-Za-z0-9_-]{4,})\b", flags=re.IGNORECASE)

# 채널 -> 퀴즈 ID 바인딩 인메모리 캐시 (DB에 별도 바인딩 메서드가 없을 때 폴백용)
_CHANNEL_QUIZ_BINDINGS: Dict[str, str] = {}
_CORE_DBMS_INSTANCE: Optional[QuizProjectDBMS] = None


def _extract_quiz_id_from_text(text: Optional[str]) -> Optional[str]:
    """문자열에서 quiz_... 형태의 퀴즈 ID를 추출합니다."""
    if not text:
        return None
    m = _QUIZ_ID_PATTERN.search(str(text))
    if not m:
        return None
    return m.group(1)


def get_core_dbms() -> QuizProjectDBMS:
    """공용 QuizProjectDBMS 인스턴스를 반환합니다."""
    global _CORE_DBMS_INSTANCE
    if _CORE_DBMS_INSTANCE is not None:
        return _CORE_DBMS_INSTANCE

    base_dir = os.environ.get("QUIZ_DATA_DIR") or os.path.join(
        os.getcwd(), "quiz_data"
    )
    try:
        _CORE_DBMS_INSTANCE = QuizProjectDBMS(base_dir=base_dir)
    except TypeError:
        _CORE_DBMS_INSTANCE = QuizProjectDBMS()
    return _CORE_DBMS_INSTANCE


def _iter_all_quiz_records(
    dbms: QuizProjectDBMS,
    topic: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """DBMS에서 퀴즈 레코드 목록을 안전하게 조회합니다."""
    records: List[Dict[str, Any]] = []
    try:
        if topic:
            res = dbms.select_quizzes(topic=topic)
        else:
            res = dbms.select_quizzes()
        if isinstance(res, list):
            records.extend([r for r in res if isinstance(r, dict)])
    except TypeError:
        try:
            res = dbms.select_quizzes()
            if isinstance(res, list):
                records.extend([r for r in res if isinstance(r, dict)])
        except Exception:
            pass
    except Exception:
        pass
    return records


def _find_quiz_record(
    quiz_id: Optional[str] = None,
    *,
    topic: Optional[str] = None,
    channel_id: Optional[str] = None,
    dbms: Optional[QuizProjectDBMS] = None,
) -> Optional[Dict[str, Any]]:
    """quiz_id 또는 channel_id에 해당하는 퀴즈 레코드를 찾습니다."""
    active_dbms = dbms or get_core_dbms()
    target_id = (quiz_id or "").strip()

    if not target_id and channel_id:
        target_id = _CHANNEL_QUIZ_BINDINGS.get(str(channel_id).strip(), "")

    records = _iter_all_quiz_records(active_dbms, topic=topic)
    if not records and topic:
        records = _iter_all_quiz_records(active_dbms, topic=None)

    if target_id:
        for rec in reversed(records):
            rec_id = str(rec.get("quiz_id") or rec.get("id") or "").strip()
            if rec_id == target_id:
                return rec

    if channel_id:
        ch = str(channel_id).strip()
        for rec in reversed(records):
            if str(rec.get("channel_id") or "").strip() == ch:
                return rec

    return None


def _bind_channel_quiz(
    channel_id: Optional[str],
    quiz_id: Optional[str],
    *,
    topic: Optional[str] = None,
    dbms: Optional[QuizProjectDBMS] = None,
) -> bool:
    """Slack 채널에 현재 활성 퀴즈 ID를 연결합니다."""
    ch = str(channel_id or "").strip()
    qid = str(quiz_id or "").strip()
    if not ch or not qid:
        return False

    _CHANNEL_QUIZ_BINDINGS[ch] = qid

    active_dbms = dbms or get_core_dbms()
    rec = _find_quiz_record(qid, topic=topic, dbms=active_dbms)
    if isinstance(rec, dict):
        rec["channel_id"] = ch
        save_topic = str(rec.get("topic") or topic or "general")
        try:
            active_dbms.save_quiz(topic=save_topic, quiz_record=rec)
        except Exception:
            pass
    return True

slack_app = create_slack_app()
if slack_app is not None:
    register_slack_quiz_handlers(slack_app)

__all__ = [
    "core_mcp",
    "slack_app",
    "MCP_QUIZ_TOOL_FUNCS",
    "THREAD_QUIZ_ID_TOOL_FUNCS",
    "get_mcp_quiz_tool",
    "invoke_mcp_quiz_tool",
    "format_quiz_mcp_response_for_slack",
    "invoke_thread_quiz_id_tool",
    "handle_thread_quiz_id_only_request",
    "post_thread_quiz_id_reply",
    "register_slack_quiz_handlers",
]

if __name__ == "__main__":
    core_mcp.run()