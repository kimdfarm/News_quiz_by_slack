from __future__ import annotations

import inspect
import os
from typing import Any, Dict, Optional

from slack_bolt import App
from slack.quiz_mcp.quiz_tools import (
    delete_quiz,
    evaluate_submitted_quiz,
    export_quiz_bundle,
    generate_essay_quiz,
    generate_fill_blank_quiz,
    generate_multi_perspective_quiz,
    generate_multiple_choice_quiz,
    generate_ox_quiz,
    generate_quiz,
    generate_short_answer_quiz,
    get_quiz_detail,
    generate_template_ox_quiz,
    import_quiz_records,
    index_external_documents,
    list_quiz_types,
    list_quizzes,
    query_quizzes,
    regenerate_quiz,
    search_rag,
    sync_rag_index,
)
from slack.quiz_mcp.runtime import log_stderr

MCP_QUIZ_TOOL_FUNCS: Dict[str, Any] = {
    "generate_multiple_choice_quiz": generate_multiple_choice_quiz,
    "generate_short_answer_quiz": generate_short_answer_quiz,
    "generate_essay_quiz": generate_essay_quiz,
    "generate_ox_quiz": generate_ox_quiz,
    "generate_fill_blank_quiz": generate_fill_blank_quiz,
    "generate_multi_perspective_quiz": generate_multi_perspective_quiz,
    "generate_quiz": generate_quiz,
    "regenerate_quiz": regenerate_quiz,
    "search_rag": search_rag,
    "index_external_documents": index_external_documents,
    "sync_rag_index": sync_rag_index,
    "list_quizzes": list_quizzes,
    "get_quiz_detail": get_quiz_detail,
    "list_quiz_types": list_quiz_types,
    "query_quizzes": query_quizzes,
    "import_quiz_records": import_quiz_records,
    "delete_quiz": delete_quiz,
    "export_quiz_bundle": export_quiz_bundle,
    "evaluate_submitted_quiz": evaluate_submitted_quiz,
    "generate_template_ox_quiz": generate_template_ox_quiz,
}


def get_mcp_quiz_tool(tool_name: str) -> Optional[Any]:
    fn = MCP_QUIZ_TOOL_FUNCS.get(tool_name)
    if fn is None:
        return None
    return getattr(fn, "fn", fn)


def invoke_mcp_quiz_tool(tool_name: str, args: Dict[str, Any], user_text: str = "") -> Dict[str, Any]:
    fn = get_mcp_quiz_tool(tool_name)
    if fn is None:
        return {"ok": False, "error": f"지원하지 않는 퀴즈 도구입니다: {tool_name}"}

    call_args = dict(args or {})
    call_args.pop("tool", None)

    if tool_name in {
        "generate_multiple_choice_quiz",
        "generate_short_answer_quiz",
        "generate_essay_quiz",
        "generate_ox_quiz",
        "generate_fill_blank_quiz",
        "generate_multi_perspective_quiz",
        "generate_quiz",
        "regenerate_quiz",
    } and not str(call_args.get("user_text") or "").strip():
        call_args["user_text"] = user_text

    if tool_name == "search_rag" and not str(call_args.get("query_text") or "").strip():
        call_args["query_text"] = str(call_args.get("keyword") or user_text or "핵심 쟁점").strip()

    sig = inspect.signature(fn)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not accepts_kwargs:
        allowed_keys = set(sig.parameters.keys())
        call_args = {k: v for k, v in call_args.items() if k in allowed_keys}

    try:
        result = fn(**call_args)
        if isinstance(result, dict):
            return {"ok": True, "tool": tool_name, "result": result}
        return {"ok": True, "tool": tool_name, "result": {"data": result}}
    except Exception as exc:
        log_stderr(f"[SLACK_QUIZ_MCP_ERR] tool={tool_name}: {exc}")
        return {"ok": False, "tool": tool_name, "error": str(exc)}


def create_slack_app() -> Optional[App]:
    token = (os.getenv("SLACK_BOT_TOKEN") or "").strip()
    if not token:
        return None
    return App(token=token)