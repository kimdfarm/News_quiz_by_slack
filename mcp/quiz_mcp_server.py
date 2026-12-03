import json
import os
import sys
from typing import Any, Dict, List, Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
for _p in (
    _ROOT_DIR,
    _THIS_DIR,
    os.path.join(_ROOT_DIR, "crawler"),
    os.path.join(_ROOT_DIR, "crawler", "news"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from mcp.server.mcpserver import MCPServer

from QUIZ.engine.quiz_engine_main import (
    QUIZ_TYPES,
    QuizProjectDBMS,
    format_quiz_for_slack,
    generate_and_save_quiz_with_graph,
)
from project_quiz_mcp import (
    delete_project_quizzes,
    extract_project_quiz_values,
    query_project_quizzes,
)
from NEWS.core.storage_backend import (
    DEFAULT_SQLITE_PATH,
    fetch_recent_news,
    get_active_storage_backend,
)

mcp = MCPServer("quiz-project-mcp")

_QUIZ_DBMS = QuizProjectDBMS(base_dir=os.path.join(_ROOT_DIR, "PROJECT"))


def _resolve_sqlite_target(sqlite_path: Optional[str] = None) -> str:
    raw = (sqlite_path or os.getenv("NEWS_SQLITE_PATH") or DEFAULT_SQLITE_PATH).strip()
    if not os.path.isabs(raw) and not os.path.exists(raw):
        candidate = os.path.join(_ROOT_DIR, "SQLITE", os.path.basename(raw))
        if os.path.exists(candidate):
            raw = candidate
    return os.path.abspath(raw)


def _server_fetch_articles(keyword: Optional[str], limit: int) -> List[Dict[str, Any]]:
    path = _resolve_sqlite_target()
    res = fetch_recent_news(
        category=keyword or "전체",
        limit=max(limit, 4),
        days=7,
        storage_backend=get_active_storage_backend(),
        sqlite_path=path,
    )
    return list((res or {}).get("articles") or [])[:limit]


def _server_llm_call(prompt: str, max_tokens: int = 1500) -> Optional[str]:
    try:
        from langchain_core.messages import HumanMessage
        from slack.slack_llm_bot import _invoke_llm_with_fallback

        return _invoke_llm_with_fallback(
            messages=[HumanMessage(content=prompt)],
            temperature=0.3,
            max_tokens=max_tokens,
            prefer_local=False,
        )
    except Exception:
        return None


@mcp.tool()
def create_quiz_with_template(
    keyword: Optional[str] = None,
    question_type: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
    llm_rule: Optional[str] = None,
    limit: int = 4,
) -> str:
    """LLM이 결정한 유형/키워드/규칙으로 RAG 기반 퀴즈를 생성하고 PROJECT/<주제>.json에 저장합니다."""
    q_type = question_type if question_type in QUIZ_TYPES else None
    user_req = llm_rule or f"주제={keyword or '랜덤'}, 유형={q_type or '자동선택'} 퀴즈 생성"
    bundle = generate_and_save_quiz_with_graph(
        user_text=user_req,
        fetch_articles_fn=_server_fetch_articles,
        llm_call_fn=_server_llm_call,
        dbms=_QUIZ_DBMS,
        keyword=keyword,
        question_type=q_type,
        custom_rubric=custom_rubric,
        llm_rule=llm_rule,
        limit=limit,
    )
    return json.dumps(
        {
            "status": "ok",
            "saved_path": bundle["saved_path"],
            "ls_project": bundle["ls_project"],
            "quiz_record": bundle["quiz_record"],
            "formatted_text": format_quiz_for_slack(bundle),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def manage_quiz_project_db(
    action: str = "list",
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    export_path: Optional[str] = None,
    import_path: Optional[str] = None,
    template_style: str = "csat_2col",
) -> str:
    """PROJECT/<주제>.json DBMS의 조회/추출/불러오기/삭제를 수행합니다."""
    act = (action or "list").strip().lower()
    if act == "list":
        return json.dumps({"status": "ok", "topics": _QUIZ_DBMS.list_topics()}, ensure_ascii=False)
    if act == "get":
        items = _QUIZ_DBMS.select_quizzes(topic=topic, quiz_id=quiz_id)
        return json.dumps({"status": "ok", "count": len(items), "items": items}, ensure_ascii=False)
    if act == "export":
        out_file = export_path or os.path.join(_ROOT_DIR, "PROJECT", "_export_workbook.json")
        saved = _QUIZ_DBMS.export_bundle(
            export_path=out_file,
            topics=[topic] if topic else None,
            template_style=template_style,
        )
        return json.dumps({"status": "ok", "export_path": saved}, ensure_ascii=False)
    if act == "import" and import_path:
        cnt = _QUIZ_DBMS.import_bundle(import_path)
        return json.dumps({"status": "ok", "imported_count": cnt}, ensure_ascii=False)
    if act == "delete" and quiz_id:
        ok = _QUIZ_DBMS.delete_quiz(quiz_id)
        return json.dumps({"status": "ok" if ok else "not_found", "deleted": ok}, ensure_ascii=False)
    return json.dumps({"status": "error", "message": f"지원하지 않는 action: {action}"}, ensure_ascii=False)


@mcp.tool()
def list_project_quiz_jsons(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: int = 20,
) -> str:
    """PROJECT/ 폴더의 퀴즈 JSON 파일 및 records 항목을 조회합니다."""
    res = query_project_quizzes(
        topic=topic,
        quiz_id=quiz_id,
        keyword_in_text=keyword,
        limit=limit,
    )
    return json.dumps({"status": "ok", **res}, ensure_ascii=False)


@mcp.tool()
def delete_project_quiz_items(
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
    delete_file: bool = False,
    dry_run: bool = False,
    delete_all: bool = False,
) -> str:
    """PROJECT/ 폴더에서 quiz_id, topic 또는 delete_all 기준으로 퀴즈 항목(또는 파일)을 삭제합니다."""
    res = delete_project_quizzes(
        quiz_id=quiz_id,
        topic=topic,
        delete_entire_topic_file=delete_file,
        dry_run=dry_run,
        delete_all=delete_all,
    )
    return json.dumps({"status": "ok", **res}, ensure_ascii=False)


@mcp.tool()
def extract_project_quiz_fields(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    fields: Optional[List[str]] = None,
    save_to_file: bool = True,
    output_path: Optional[str] = None,
    limit: int = 100,
) -> str:
    """PROJECT/ 퀴즈 JSON에서 조건에 맞는 전체 JSON 레코드를 추출하고 .json 파일로 저장합니다."""
    res = extract_project_quiz_values(
        fields=fields,
        topic=topic,
        quiz_id=quiz_id,
        limit=limit,
        save_to_file=save_to_file,
        output_path=output_path,
    )
    return json.dumps({"status": "ok", **res}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")