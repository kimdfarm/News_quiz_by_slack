from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, Callable, Dict, List, Optional, Set
from mcp.server.mcpserver import MCPServer

from QUIZ.router.quiz_tool_router import (
    QUIZ_TOOL_REGISTRY,
    QUIZ_TYPE_META_BY_TOOL,
    route_quiz_tool,
)
from slack.quiz_mcp.quiz_db_io import handle_quiz_db_manage
from slack.quiz_mcp.quiz_generation import handle_quiz_generate
from slack.quiz_mcp.quiz_grading import (
    handle_quiz_essay_modal_open,
    handle_quiz_essay_modal_submit,
    handle_quiz_ui_submit,
    try_handle_quiz_thread_reply,
)
from slack.quiz_mcp.quiz_news_fetcher import (
    get_recent_news_for_quiz,
    patch_quiz_engine_fetcher,
)

patch_quiz_engine_fetcher()

_SLACK_CTX: ContextVar[Dict[str, Any]] = ContextVar("slack_quiz_ctx", default={})

slack_quiz_mcp = MCPServer("slack-quiz-mcp")

_DB_MANAGE_TOOLS: Set[str] = {
    "manage_quiz_project_db",
    "list_project_quiz_jsons",
    "delete_project_quiz_items",
    "extract_project_quiz_fields",
    "sync_quiz_rag_index_tool",
    "list_quiz_topics_tool",
    "query_quizzes_tool",
    "import_quiz_records_tool",
    "delete_quiz_tool",
    "export_quiz_bundle_tool",
}

_BASE_GENERATE_TOOLS: Set[str] = {
    "generate_quiz_from_sources_tool",
    "regenerate_quiz_tool",
    "index_external_documents_tool",
    "create_quiz_with_template",
    "get_recent_news_for_quiz",
}


def set_slack_quiz_context(
    *,
    channel_id: str = "",
    client: Any = None,
    say: Any = None,
    thread_ts: Optional[str] = None,
    event: Optional[Dict[str, Any]] = None,
    user_text: str = "",
    mcp_tools: Any = None,
) -> Token:
    prev = dict(_SLACK_CTX.get() or {})
    merged = {
        **prev,
        "channel_id": channel_id or prev.get("channel_id") or "",
        "client": client if client is not None else prev.get("client"),
        "say": say if say is not None else prev.get("say"),
        "thread_ts": thread_ts if thread_ts is not None else prev.get("thread_ts"),
        "event": event if event is not None else prev.get("event") or {},
        "user_text": user_text if user_text else prev.get("user_text") or "",
        "mcp_tools": mcp_tools if mcp_tools is not None else prev.get("mcp_tools"),
    }
    return _SLACK_CTX.set(merged)


def reset_slack_quiz_context(token: Token) -> None:
    _SLACK_CTX.reset(token)


def _run_quiz_generate_from_ctx(chosen: Dict[str, Any], user_text: str = "") -> Dict[str, Any]:
    ctx = _SLACK_CTX.get() or {}
    say = ctx.get("say")
    event = dict(ctx.get("event") or {})
    if ctx.get("channel_id") and not event.get("channel"):
        event["channel"] = ctx["channel_id"]

    effective_text = (user_text or ctx.get("user_text") or "").strip()
    if not callable(say):
        return {"status": "error", "message": "Slack say 콜백이 설정되지 않았습니다."}

    handle_quiz_generate(
        event=event,
        user_text=effective_text,
        chosen=chosen,
        say=say,
        mcp_tools=ctx.get("mcp_tools"),
    )
    return {
        "status": "ok",
        "tool": chosen.get("tool"),
        "question_type": chosen.get("question_type"),
        "channel_id": event.get("channel"),
    }


def _make_type_quiz_tool_fn(tool_name: str, meta: Dict[str, Any]) -> Callable[..., Dict[str, Any]]:
    def _tool_handler(
        user_text: str = "",
        topic: Optional[str] = None,
        keyword: Optional[str] = None,
        category: Optional[str] = None,
        texts: Optional[List[str]] = None,
        documents: Optional[List[Dict[str, Any]]] = None,
        json_payload: Any = None,
        file_path: Optional[str] = None,
        source_name: str = "rag",
        limit: Optional[int] = None,
        num_choices: Optional[int] = None,
        num_correct: Optional[int] = None,
        rag_namespace: Optional[str] = None,
        llm_rule: Optional[str] = None,
        custom_rubric: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        chosen: Dict[str, Any] = {
            "tool": tool_name,
            "question_type": meta.get("question_type"),
            "is_essay": meta.get("is_essay"),
            "user_text": user_text,
            "topic": topic,
            "keyword": keyword,
            "category": category,
            "texts": texts,
            "documents": documents,
            "json_payload": json_payload,
            "file_path": file_path,
            "source_name": source_name,
            "limit": limit if limit is not None else meta.get("default_limit"),
            "num_choices": num_choices,
            "num_correct": num_correct,
            "rag_namespace": rag_namespace,
            "llm_rule": llm_rule,
            "custom_rubric": custom_rubric,
        }
        return _run_quiz_generate_from_ctx(chosen=chosen, user_text=user_text)

    _tool_handler.__name__ = tool_name
    _tool_handler.__doc__ = (
        f"[{meta.get('question_type')}] {tool_name} - "
        "컨텍스트 및 RAG 데이터를 기반으로 해당 유형의 퀴즈를 생성합니다."
    )
    return _tool_handler


def _register_dynamic_quiz_type_tools() -> Set[str]:
    registered_names: Set[str] = set()
    for spec in QUIZ_TOOL_REGISTRY:
        t_name = str(spec.get("tool") or "").strip()
        if not t_name or t_name in _DB_MANAGE_TOOLS or t_name in _BASE_GENERATE_TOOLS:
            continue
        meta = QUIZ_TYPE_META_BY_TOOL.get(t_name) or {
            "question_type": t_name.replace("generate_", "").replace("_quiz_tool", ""),
            "is_essay": False,
            "default_limit": 4,
        }
        handler_fn = _make_type_quiz_tool_fn(t_name, meta)
        slack_quiz_mcp.tool(name=t_name)(handler_fn)
        globals()[t_name] = handler_fn
        registered_names.add(t_name)
    return registered_names


_DYNAMIC_TYPE_TOOLS: Set[str] = _register_dynamic_quiz_type_tools()
_GENERATE_TOOLS: Set[str] = _BASE_GENERATE_TOOLS | _DYNAMIC_TYPE_TOOLS


def get_registered_quiz_tool_names() -> Set[str]:
    """llm_bot이 가져다 쓸 수 있도록 등록된 전체 퀴즈 도구 이름을 반환합니다."""
    registry_names = {
        str(item.get("tool") or "").strip()
        for item in QUIZ_TOOL_REGISTRY
        if item.get("tool")
    }
    return _GENERATE_TOOLS | _DB_MANAGE_TOOLS | registry_names


@slack_quiz_mcp.tool()
def generate_quiz_for_slack_tool(
    user_text: str,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    question_type: Optional[str] = None,
    limit: Optional[int] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Slack 채널에 퀴즈를 생성·게시하고 스레드 채점 세션을 바인딩합니다."""
    chosen: Dict[str, Any] = {
        "tool": "create_quiz_with_template",
        "keyword": keyword,
        "category": category,
        "question_type": question_type,
        "llm_rule": llm_rule,
        "custom_rubric": custom_rubric,
    }
    if limit is not None:
        chosen["limit"] = limit
    return _run_quiz_generate_from_ctx(chosen=chosen, user_text=user_text)


@slack_quiz_mcp.tool()
def manage_quiz_project_for_slack_tool(
    user_text: str = "",
    action: Optional[str] = None,
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: Optional[int] = None,
    template_style: Optional[str] = None,
    json_payload: Optional[str] = None,
    file_path: Optional[str] = None,
    overwrite: bool = False,
    delete_all: bool = False,
) -> Dict[str, Any]:
    """Slack에서 PROJECT 퀴즈 DB 조회/파일전송/가져오기/삭제/번들내보내기/RAG동기화를 처리합니다."""
    ctx = _SLACK_CTX.get() or {}
    say = ctx.get("say")
    client = ctx.get("client")
    event = dict(ctx.get("event") or {})
    if ctx.get("channel_id") and not event.get("channel"):
        event["channel"] = ctx["channel_id"]

    chosen = {
        "tool": "manage_quiz_project_db",
        "action": action,
        "topic": topic,
        "quiz_id": quiz_id,
        "keyword": keyword,
        "limit": limit,
        "template_style": template_style,
        "json_payload": json_payload,
        "file_path": file_path,
        "overwrite": overwrite,
        "delete_all": delete_all,
    }
    if callable(say):
        handle_quiz_db_manage(
            event=event,
            chosen=chosen,
            say=say,
            client=client,
            mcp_tools=ctx.get("mcp_tools"),
            user_text=user_text or ctx.get("user_text") or "",
        )
        return {"status": "ok", "action": action or "auto", "topic": topic}
    return {"status": "error", "message": "Slack say 콜백이 설정되지 않았습니다."}


@slack_quiz_mcp.tool()
def dispatch_quiz_request_for_slack_tool(
    user_text: str = "",
    chosen: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """QUIZ 전용 라우터(`route_quiz_tool`) 결과에 따라 Slack 퀴즈 생성 또는 DB 관리 핸들러를 실행합니다."""
    ctx = _SLACK_CTX.get() or {}
    say = ctx.get("say")
    client = ctx.get("client")
    event = dict(ctx.get("event") or {})
    if ctx.get("channel_id") and not event.get("channel"):
        event["channel"] = ctx["channel_id"]

    effective_text = (user_text or ctx.get("user_text") or "").strip()
    routed = dict(chosen or {})
    if not routed.get("tool") or routed.get("tool") == "none":
        routed = route_quiz_tool(
            user_text=effective_text,
            context={"has_files": bool(event.get("files"))},
        )

    tool_name = str(routed.get("tool") or "none")
    if tool_name == "none":
        return {"status": "skipped", "tool": "none"}

    if not callable(say):
        return {"status": "error", "message": "Slack say 콜백이 설정되지 않았습니다."}

    if tool_name in _GENERATE_TOOLS:
        handle_quiz_generate(
            event=event,
            user_text=effective_text,
            chosen=routed,
            say=say,
            mcp_tools=ctx.get("mcp_tools"),
        )
        return {"status": "ok", "tool": tool_name, "mode": "generate"}

    handle_quiz_db_manage(
        event=event,
        chosen=routed,
        say=say,
        client=client,
        mcp_tools=ctx.get("mcp_tools"),
        user_text=effective_text,
    )
    return {"status": "ok", "tool": tool_name, "mode": "db_manage"}


def handle_quiz_thread_for_slack(
    thread_ts: str, answer_text: str, user_id: str, say: Any
) -> bool:
    return try_handle_quiz_thread_reply(
        thread_ts=thread_ts,
        answer_text=answer_text,
        user_id=user_id,
        say=say,
    )


def handle_quiz_choice_submit_for_slack(body: Dict[str, Any], client: Any) -> None:
    handle_quiz_ui_submit(body=body, client=client)


def handle_quiz_essay_open_for_slack(body: Dict[str, Any], client: Any) -> None:
    handle_quiz_essay_modal_open(body=body, client=client)


def handle_quiz_essay_submit_for_slack(body: Dict[str, Any], client: Any) -> None:
    handle_quiz_essay_modal_submit(body=body, client=client)