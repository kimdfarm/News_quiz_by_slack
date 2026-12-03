from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
from mcp.server.mcpserver import MCPServer 

from QUIZ.rag.hybrid_rag_store import (
    DEFAULT_COOKIE_RAG_FAISS_DIR,
    get_rag_store,
    normalize_storage_mode,
    sync_rag_index_standalone,
)
from QUIZ.engine.quiz_engine_main import (
    generate_and_save_quiz_with_graph,
    regenerate_quiz_from_record,
)
from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from QUIZ.types import get_quiz_type_names, load_all_quiz_types

core_mcp = MCPServer("quiz-core-mcp")


def _default_llm_call(prompt: str, max_tokens: int = 3200) -> Optional[str]:
    """환경변수 기반 기본 LLM 호출기 (Ollama / Groq 등 프로젝트 설정에 맞게 연결)."""
    provider = (os.getenv("QUIZ_LLM_PROVIDER") or "ollama").strip().lower()
    if provider == "groq":
        from groq import Groq

        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        res = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.3,
        )
        return res.choices[0].message.content

    import requests

    base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL") or "gemma3:4b"
    resp = requests.post(
        f"{base_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.3},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json().get("response")


def get_core_dbms() -> QuizProjectDBMS:
    return QuizProjectDBMS()


@core_mcp.tool()
def core_sync_rag_index(
    storage_mode: str = "sqlite",
    candidate_articles_json: Optional[str] = None,
    max_fetch: int = 300,
) -> Dict[str, Any]:
    """지정된 DB 모드('sqlite' 또는 'postgres')의 RAG 인덱스를 동기화합니다."""
    mode = normalize_storage_mode(storage_mode)
    candidates: List[Dict[str, Any]] = []
    if candidate_articles_json:
        parsed = json.loads(candidate_articles_json)
        if isinstance(parsed, list):
            candidates = [x for x in parsed if isinstance(x, dict)]
    return sync_rag_index_standalone(
        storage_mode=mode,
        index_dir=DEFAULT_COOKIE_RAG_FAISS_DIR,
        candidate_articles=candidates,
        max_fetch=max_fetch,
    )


@core_mcp.tool()
def core_search_rag(
    query_text: str,
    keyword: Optional[str] = None,
    storage_mode: str = "sqlite",
    top_k: int = 6,
) -> Dict[str, Any]:
    """지정된 DB 모드('sqlite' 또는 'postgres')에서 하이브리드 RAG 검색을 수행합니다."""
    mode = normalize_storage_mode(storage_mode)
    store = get_rag_store(storage_mode=mode)
    docs = store.hybrid_search(query_text=query_text, keyword=keyword, top_k=top_k)
    return {
        "storage_mode": mode,
        "count": len(docs),
        "documents": docs,
    }


@core_mcp.tool()
def core_generate_quiz(
    user_text: str,
    keyword: Optional[str] = None,
    storage_mode: str = "sqlite",
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    llm_rule: Optional[str] = None,
    limit: int = 4,
) -> Dict[str, Any]:
    """Core LangGraph 파이프라인으로 퀴즈를 생성하고 저장합니다."""
    mode = normalize_storage_mode(storage_mode)
    dbms = get_core_dbms()
    active_llm = _default_llm_call
    def _rag_fetcher(
        keyword: Optional[str] = None,
        limit: int = 24,
        query_text: str = "",
        storage_mode: str = mode,
    ) -> List[Dict[str, Any]]:
        store = get_rag_store(storage_mode=normalize_storage_mode(storage_mode))
        return store.hybrid_search(
            query_text=query_text or keyword or "핵심 쟁점",
            keyword=keyword,
            top_k=limit,
        )

    return generate_and_save_quiz_with_graph(
        user_text=user_text,
        fetch_articles_fn=_rag_fetcher,
        llm_call_fn=active_llm,
        dbms=dbms,
        keyword=keyword,
        question_type=question_type,
        llm_rule=llm_rule,
        limit=limit,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
        auto_postprocess=True,
    )


@core_mcp.tool()
def core_list_quizzes(
    topic: Optional[str] = None,
    limit: int = 10,
) -> Dict[str, Any]:
    """저장된 퀴즈 목록을 조회합니다."""
    dbms = get_core_dbms()
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    sliced = records[-limit:] if limit > 0 else records
    compact = [
        {
            "quiz_id": r.get("quiz_id"),
            "topic": r.get("topic"),
            "title": r.get("title"),
            "question_type": r.get("question_type"),
            "is_essay": bool(r.get("is_essay")),
            "storage_mode": r.get("storage_mode", "sqlite"),
        }
        for r in sliced
    ]
    return {"count": len(compact), "quizzes": compact}


@core_mcp.tool()
def core_get_quiz_detail(quiz_id: str, topic: Optional[str] = None) -> Dict[str, Any]:
    """quiz_id로 퀴즈 상세 데이터를 조회합니다."""
    dbms = get_core_dbms()
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    for rec in records:
        if str(rec.get("quiz_id")) == str(quiz_id):
            return {"found": True, "quiz_record": rec}
    return {"found": False, "quiz_record": None}


@core_mcp.tool()
def core_regenerate_quiz(
    quiz_id: str,
    user_text: str,
    storage_mode: Optional[str] = None,
    target_format: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
) -> Dict[str, Any]:
    """기존 퀴즈 ID를 기반으로 형식을 바꾸거나 재출제합니다."""
    dbms = get_core_dbms()
    found = core_get_quiz_detail(quiz_id=quiz_id)
    if not found.get("found") or not found.get("quiz_record"):
        return {"aborted": True, "error": f"quiz_id='{quiz_id}' 를 찾을 수 없습니다."}

    source_quiz = found["quiz_record"]
    mode = normalize_storage_mode(storage_mode or source_quiz.get("storage_mode") or "sqlite")
    active_llm = _default_llm_call

    return regenerate_quiz_from_record(
        source_quiz=source_quiz,
        user_text=user_text,
        llm_call_fn=active_llm,
        dbms=dbms,
        target_format=target_format,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
    )


@core_mcp.tool()
def core_list_quiz_types() -> Dict[str, Any]:
    """등록된 퀴즈 유형 플러그인 목록을 반환합니다."""
    loaded = load_all_quiz_types()
    return {
        "types": [
            {
                "name": name,
                "label": spec.get("label", name),
                "allow_choices": bool(spec.get("allow_choices")),
                "description": spec.get("description", ""),
            }
            for name, spec in loaded.items()
        ]
    }


if __name__ == "__main__":
    core_mcp.run()