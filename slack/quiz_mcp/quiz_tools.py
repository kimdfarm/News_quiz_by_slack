from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from QUIZ.engine.quiz_engine_main import (
    generate_and_save_quiz_with_graph,
    regenerate_quiz_from_record,
)
from QUIZ.rag.hybrid_rag_store import (
    DEFAULT_COOKIE_RAG_FAISS_DIR,
    get_rag_store,
    normalize_storage_mode,
    sync_rag_index_standalone,
)
from QUIZ.router.quiz_tool_router import QUIZ_TYPE_META_BY_QTYPE, _QUIZ_TYPE_DEFINITIONS
from QUIZ.types import load_all_quiz_types
from slack.quiz_mcp.index_submissions import evaluate_recent_submission
from slack.quiz_mcp.runtime import (
    default_llm_call,
    find_closest_quiz_by_embedding,
    find_quiz_record,
    find_similar_quizzes_for_delete,
    get_core_dbms,
)
from slack.quiz_mcp.uikit.delete_ui import build_delete_confirm_blocks
from slack.quiz_mcp.uikit.Quiz_list import build_quiz_list_select_blocks
from slack.quiz_mcp.uikit.slack_quiz_ui_kit import build_quiz_slack_blocks, extract_quiz_record

core_mcp = MCPServer("slack-quiz-mcp")


def _compose_source_context(
    user_text: str,
    topic: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> str:
    parts: List[str] = []
    if user_text and user_text.strip():
        parts.append(user_text.strip())
    if topic:
        parts.append(f"[주제] {topic}")
    if category:
        parts.append(f"[카테고리] {category}")
    if source_name:
        parts.append(f"[출처] {source_name}")
    if texts:
        parts.append("[제공 텍스트]\n" + "\n\n".join(t for t in texts if t))
    if documents:
        parts.append("[제공 문서]\n" + json.dumps(documents, ensure_ascii=False, default=str))
    if json_payload is not None:
        parts.append("[제공 JSON]\n" + json.dumps(json_payload, ensure_ascii=False, default=str))
    if file_path:
        p = Path(file_path)
        if p.exists() and p.is_file():
            try:
                content = p.read_text(encoding="utf-8")
                parts.append(f"[첨부 파일: {p.name}]\n{content[:12000]}")
            except Exception as exc:
                parts.append(f"[첨부 파일 경로: {file_path} (읽기 오류: {exc})]")
        else:
            parts.append(f"[첨부 파일 경로] {file_path}")
    if custom_rubric:
        parts.append("[평가 루브릭]\n" + "\n".join(f"- {r}" for r in custom_rubric))
    if llm_rule:
        parts.append(f"[출제 규칙] {llm_rule}")
    return "\n\n".join(parts).strip()


def _run_quiz_generation(
    *,
    user_text: str,
    question_type: Optional[str],
    default_limit: int,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    mode = normalize_storage_mode(storage_mode)
    dbms = get_core_dbms()
    resolved_limit = limit if (limit is not None and limit > 0) else default_limit
    combined_text = _compose_source_context(
        user_text=user_text,
        topic=topic,
        category=category,
        texts=texts,
        documents=documents,
        json_payload=json_payload,
        file_path=file_path,
        source_name=source_name,
        llm_rule=llm_rule,
        custom_rubric=custom_rubric,
    )

    def _rag_fetcher(
        keyword: Optional[str] = None,
        limit: int = 24,
        query_text: str = "",
        storage_mode: str = mode,
    ) -> List[Dict[str, Any]]:
        store = get_rag_store(storage_mode=normalize_storage_mode(storage_mode))
        docs = store.hybrid_search(
            query_text=query_text or keyword or topic or "핵심 쟁점",
            keyword=keyword,
            top_k=limit,
        )
        if rag_namespace and isinstance(docs, list):
            filtered = [
                d for d in docs
                if isinstance(d, dict) and d.get("rag_namespace") in (None, rag_namespace)
            ]
            if filtered:
                docs = filtered

        if not docs:
            from slack.quiz_mcp.quiz_news_fetcher import get_recent_news_for_quiz
            docs = get_recent_news_for_quiz(
                keyword=keyword or topic,
                category=category,
                limit=limit,
                storage_backend=normalize_storage_mode(storage_mode),
            )
        return docs or []

    result = generate_and_save_quiz_with_graph(
        user_text=combined_text,
        fetch_articles_fn=_rag_fetcher,
        llm_call_fn=default_llm_call,
        dbms=dbms,
        keyword=keyword or topic,
        question_type=question_type,
        llm_rule=llm_rule,
        limit=resolved_limit,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
        auto_postprocess=True,
    )
    if isinstance(result, dict) and topic and not result.get("topic"):
        result["topic"] = topic
    return result


@core_mcp.tool()
def generate_multiple_choice_quiz(
    user_text: str,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return _run_quiz_generation(
        user_text=user_text, question_type="multiple_choice", default_limit=4,
        topic=topic, keyword=keyword, category=category, texts=texts, documents=documents,
        json_payload=json_payload, file_path=file_path, source_name=source_name,
        storage_mode=storage_mode, limit=limit, num_choices=num_choices, num_correct=num_correct,
        rag_namespace=rag_namespace, llm_rule=llm_rule, custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_short_answer_quiz(
    user_text: str,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return _run_quiz_generation(
        user_text=user_text, question_type="short_answer", default_limit=3,
        topic=topic, keyword=keyword, category=category, texts=texts, documents=documents,
        json_payload=json_payload, file_path=file_path, source_name=source_name,
        storage_mode=storage_mode, limit=limit, num_choices=num_choices, num_correct=num_correct,
        rag_namespace=rag_namespace, llm_rule=llm_rule, custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_essay_quiz(
    user_text: str,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return _run_quiz_generation(
        user_text=user_text, question_type="essay", default_limit=5,
        topic=topic, keyword=keyword, category=category, texts=texts, documents=documents,
        json_payload=json_payload, file_path=file_path, source_name=source_name,
        storage_mode=storage_mode, limit=limit, num_choices=num_choices, num_correct=num_correct,
        rag_namespace=rag_namespace, llm_rule=llm_rule, custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_ox_quiz(
    user_text: str,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return _run_quiz_generation(
        user_text=user_text, question_type="ox_quiz", default_limit=3,
        topic=topic, keyword=keyword, category=category, texts=texts, documents=documents,
        json_payload=json_payload, file_path=file_path, source_name=source_name,
        storage_mode=storage_mode, limit=limit, num_choices=num_choices, num_correct=num_correct,
        rag_namespace=rag_namespace, llm_rule=llm_rule, custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_fill_blank_quiz(
    user_text: str,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return _run_quiz_generation(
        user_text=user_text, question_type="fill_in_the_blank", default_limit=3,
        topic=topic, keyword=keyword, category=category, texts=texts, documents=documents,
        json_payload=json_payload, file_path=file_path, source_name=source_name,
        storage_mode=storage_mode, limit=limit, num_choices=num_choices, num_correct=num_correct,
        rag_namespace=rag_namespace, llm_rule=llm_rule, custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_multi_perspective_quiz(
    user_text: str,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return _run_quiz_generation(
        user_text=user_text, question_type="multi_perspective", default_limit=6,
        topic=topic, keyword=keyword, category=category, texts=texts, documents=documents,
        json_payload=json_payload, file_path=file_path, source_name=source_name,
        storage_mode=storage_mode, limit=limit, num_choices=num_choices, num_correct=num_correct,
        rag_namespace=rag_namespace, llm_rule=llm_rule, custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_quiz(
    user_text: str,
    question_type: Optional[str] = None,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    q_meta = QUIZ_TYPE_META_BY_QTYPE.get(question_type or "") or {}
    return _run_quiz_generation(
        user_text=user_text,
        question_type=question_type,
        default_limit=int(q_meta.get("default_limit") or 4),
        topic=topic, keyword=keyword, category=category, texts=texts, documents=documents,
        json_payload=json_payload, file_path=file_path, source_name=source_name,
        storage_mode=storage_mode, limit=limit, num_choices=num_choices, num_correct=num_correct,
        rag_namespace=rag_namespace, llm_rule=llm_rule, custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def regenerate_quiz(
    quiz_id: str,
    user_text: str,
    topic: Optional[str] = None,
    storage_mode: Optional[str] = None,
    target_format: Optional[str] = None,
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    source_quiz = find_quiz_record(dbms, quiz_id=quiz_id, topic=topic)
    if not source_quiz:
        return {"aborted": True, "error": f"quiz_id='{quiz_id}' 를 찾을 수 없습니다."}

    mode = normalize_storage_mode(storage_mode or source_quiz.get("storage_mode") or "sqlite")
    return regenerate_quiz_from_record(
        source_quiz=source_quiz,
        user_text=user_text,
        llm_call_fn=default_llm_call,
        dbms=dbms,
        target_format=target_format or question_type,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
    )


@core_mcp.tool()
def sync_rag_index(
    storage_mode: str = "sqlite",
    candidate_articles_json: Optional[str] = None,
    max_fetch: int = 300,
    rag_namespace: Optional[str] = None,
) -> Dict[str, Any]:
    mode = normalize_storage_mode(storage_mode)
    candidates: List[Dict[str, Any]] = []
    if candidate_articles_json:
        parsed = json.loads(candidate_articles_json)
        if isinstance(parsed, list):
            candidates = [x for x in parsed if isinstance(x, dict)]
    if rag_namespace:
        for item in candidates:
            item.setdefault("rag_namespace", rag_namespace)
    return sync_rag_index_standalone(
        storage_mode=mode,
        index_dir=DEFAULT_COOKIE_RAG_FAISS_DIR,
        candidate_articles=candidates,
        max_fetch=max_fetch,
    )


@core_mcp.tool()
def search_rag(
    query_text: str,
    keyword: Optional[str] = None,
    storage_mode: str = "sqlite",
    top_k: int = 6,
    rag_namespace: Optional[str] = None,
) -> Dict[str, Any]:
    mode = normalize_storage_mode(storage_mode)
    store = get_rag_store(storage_mode=mode)
    docs = store.hybrid_search(query_text=query_text, keyword=keyword, top_k=top_k)
    if rag_namespace and isinstance(docs, list):
        docs = [
            d for d in docs
            if isinstance(d, dict) and d.get("rag_namespace") in (None, rag_namespace)
        ]
    return {
        "storage_mode": mode,
        "rag_namespace": rag_namespace,
        "count": len(docs),
        "documents": docs,
    }


@core_mcp.tool()
def index_external_documents(
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    category: Optional[str] = None,
    rag_namespace: Optional[str] = None,
    storage_mode: str = "sqlite",
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    if texts:
        for idx, t in enumerate(texts):
            if t and t.strip():
                items.append({
                    "id": f"{source_name or 'text'}_{idx}",
                    "title": source_name or f"문서_{idx + 1}",
                    "content": t.strip(),
                    "category": category or "external",
                    "rag_namespace": rag_namespace or "default",
                })
    if documents:
        for idx, doc in enumerate(documents):
            if isinstance(doc, dict):
                copied = dict(doc)
                copied.setdefault("id", f"{source_name or 'doc'}_{idx}")
                copied.setdefault("category", category or "external")
                copied.setdefault("rag_namespace", rag_namespace or "default")
                items.append(copied)
    if json_payload is not None:
        items.append({
            "id": source_name or "json_payload",
            "title": source_name or "JSON 자료",
            "content": json.dumps(json_payload, ensure_ascii=False, default=str),
            "category": category or "json",
            "rag_namespace": rag_namespace or "default",
        })
    if file_path:
        p = Path(file_path)
        if p.exists() and p.is_file():
            items.append({
                "id": p.stem,
                "title": source_name or p.name,
                "content": p.read_text(encoding="utf-8"),
                "category": category or "file",
                "rag_namespace": rag_namespace or "default",
            })

    mode = normalize_storage_mode(storage_mode)
    result = sync_rag_index_standalone(
        storage_mode=mode,
        index_dir=DEFAULT_COOKIE_RAG_FAISS_DIR,
        candidate_articles=items,
        max_fetch=max(len(items), 50),
    )
    return {"indexed_count": len(items), "rag_namespace": rag_namespace or "default", "sync_result": result}


@core_mcp.tool()
def list_quizzes(topic: Optional[str] = None, limit: Optional[int] = 10) -> Dict[str, Any]:
    dbms = get_core_dbms()
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    try:
        safe_limit = 10 if limit is None else int(limit)
    except (TypeError, ValueError):
        safe_limit = 10
    sliced = records[-safe_limit:] if safe_limit > 0 else records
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
    return {"count": len(compact), "topic": topic, "quizzes": compact}


@core_mcp.tool()
def get_quiz_detail(
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
    query: Optional[str] = None,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    raw_id = str(quiz_id or "").strip()
    search_q = str(query or "").strip()

    if raw_id and not search_q and ("찾아줘" in raw_id or "검색" in raw_id or " " in raw_id):
        if find_quiz_record(dbms, quiz_id=raw_id, topic=topic) is None:
            search_q = raw_id
            raw_id = ""

    if raw_id:
        rec = find_quiz_record(dbms, quiz_id=raw_id, topic=topic)
        if not rec:
            return {"found": False, "query": raw_id, "message": "해당 퀴즈를 찾을 수 없습니다."}
        return {"found": True, "quiz_record": rec}

    target_query = search_q or str(topic or "").strip()
    if not target_query:
        return {"found": False, "query": "", "message": "찾으려는 퀴즈 주제나 키워드를 입력해 주세요."}

    matched = find_closest_quiz_by_embedding(dbms, target_query, topic=topic)
    if not matched:
        return {"found": False, "query": target_query, "message": f"'{target_query}'와 관련된 저장된 퀴즈가 없습니다."}
    return {"found": True, "matched_by": "embedding", "query": target_query, "quiz_record": matched}


@core_mcp.tool()
def list_quiz_types() -> Dict[str, Any]:
    loaded = load_all_quiz_types()
    return {
        "definitions": _QUIZ_TYPE_DEFINITIONS,
        "types": [
            {
                "name": name,
                "label": spec.get("label", name),
                "allow_choices": bool(spec.get("allow_choices")),
                "description": spec.get("description", ""),
            }
            for name, spec in loaded.items()
        ],
    }


@core_mcp.tool()
def query_quizzes(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: Optional[int] = 10,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    matched: List[Dict[str, Any]] = []
    kw = (keyword or "").strip().lower()
    for rec in records:
        if quiz_id and str(rec.get("quiz_id")) != str(quiz_id):
            continue
        if kw and kw not in json.dumps(rec, ensure_ascii=False, default=str).lower():
            continue
        matched.append(rec)

    try:
        safe_limit = 10 if limit is None else int(limit)
    except (TypeError, ValueError):
        safe_limit = 10
    sliced = matched[-safe_limit:] if safe_limit > 0 else matched
    return {"count": len(sliced), "quizzes": sliced}


@core_mcp.tool()
def import_quiz_records(
    json_payload: Any,
    fallback_topic: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    items = json_payload if isinstance(json_payload, list) else ([json_payload] if isinstance(json_payload, dict) else [])
    saved_ids: List[Any] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        record = dict(item)
        if fallback_topic and not record.get("topic"):
            record["topic"] = fallback_topic
        if hasattr(dbms, "insert_quiz"):
            dbms.insert_quiz(record, overwrite=overwrite)
        elif hasattr(dbms, "save_quiz"):
            dbms.save_quiz(record)
        saved_ids.append(record.get("quiz_id") or record.get("title"))
    return {"imported_count": len(saved_ids), "items": saved_ids}


@core_mcp.tool()
def delete_quiz(
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
    query: Optional[str] = None,
    top_k: int = 5,
    delete_all: bool = False,
    confirmed: bool = False,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    if confirmed:
        target_ids: List[str] = []
        if delete_all:
            all_recs = dbms.select_quizzes() or []
            target_ids = [str(r.get("quiz_id")).strip() for r in all_recs if isinstance(r, dict) and str(r.get("quiz_id") or "").strip()]
        elif quiz_id:
            target_ids = [str(quiz_id).strip()]
        elif topic:
            topic_recs = dbms.select_quizzes(topic=topic) or []
            target_ids = [str(r.get("quiz_id")).strip() for r in topic_recs if isinstance(r, dict) and str(r.get("quiz_id") or "").strip()]

        if not target_ids:
            return {"deleted": False, "deleted_ids": [], "failed_ids": [], "error": "삭제할 quiz_id가 없습니다."}

        deleted_ids: List[str] = []
        failed_ids: List[str] = []
        for qid in target_ids:
            (deleted_ids if dbms.delete_quiz(qid) else failed_ids).append(qid)

        return {
            "deleted": len(deleted_ids) > 0,
            "deleted_count": len(deleted_ids),
            "deleted_ids": deleted_ids,
            "failed_ids": failed_ids,
        }

    search_q = str(query or topic or quiz_id or "").strip()
    candidates = find_similar_quizzes_for_delete(dbms, query=search_q, topic=topic, top_k=top_k)
    return {"needs_confirmation": True, "query": search_q, "candidates": candidates}


@core_mcp.tool()
def export_quiz_bundle(
    topics: Optional[List[str]] = None,
    template_style: str = "csat_2col",
    output_filename: Optional[str] = None,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    collected: List[Dict[str, Any]] = []
    if topics:
        for t in topics:
            collected.extend(dbms.select_quizzes(topic=t))
    else:
        collected = dbms.select_quizzes()

    out_path = Path(output_filename or f"quiz_bundle_{template_style}.json")
    payload = {"template_style": template_style, "count": len(collected), "quizzes": collected}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"exported": True, "path": str(out_path.resolve()), "count": len(collected)}


@core_mcp.tool()
def evaluate_submitted_quiz(
    user_id: Optional[str] = None,
    channel_id: Optional[str] = None,
    thread_ts: Optional[str] = None,
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    feedback_text = evaluate_recent_submission(
        user_id=user_id or "",
        channel_id=channel_id or "",
        thread_ts=thread_ts,
        quiz_id=quiz_id,
        topic=topic,
    )
    return {"evaluated": True, "feedback_text": feedback_text}


@core_mcp.tool()
def generate_custom_selected_quiz(
    user_text: str,
    channel_id: str = "",
    question_type: Optional[str] = None,
    topic: Optional[str] = None,
    data_dict: Optional[Dict[str, Any]] = None,
    texts: Optional[List[str]] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    llm_rule: Optional[str] = None,
    storage_mode: str = "sqlite",
) -> Dict[str, Any]:
    from slack.quiz_mcp.uikit.search_making_quiz import run_custom_selected_quiz

    return run_custom_selected_quiz(
        channel_id=channel_id,
        user_text=user_text,
        llm_call_fn=default_llm_call,
        dbms=get_core_dbms(),
        question_type=question_type,
        topic=topic,
        data_dict=data_dict,
        texts=texts,
        num_choices=num_choices,
        num_correct=num_correct,
        llm_rule=llm_rule,
        storage_mode=storage_mode,
    )
@core_mcp.tool()
def generate_template_ox_quiz(
    user_text: str,
    channel_id: str = "",
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    data_dict: Optional[Dict[str, Any]] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    resolved_topic = topic or keyword
    if data_dict or texts or documents:
        from slack.quiz_mcp.uikit.search_making_quiz import run_custom_selected_quiz

        return run_custom_selected_quiz(
            channel_id=channel_id,
            user_text=user_text,
            llm_call_fn=default_llm_call,
            dbms=get_core_dbms(),
            question_type="ox_quiz",
            topic=resolved_topic,
            data_dict=data_dict,
            texts=texts,
            num_choices=num_choices,
            num_correct=num_correct,
            llm_rule=llm_rule,
            storage_mode=storage_mode,
        )

    return _run_quiz_generation(
        user_text=user_text,
        question_type="ox_quiz",
        default_limit=3,
        topic=resolved_topic,
        keyword=keyword or topic,
        category=category,
        texts=texts,
        documents=documents,
        json_payload=json_payload,
        file_path=file_path,
        source_name=source_name,
        storage_mode=storage_mode,
        limit=limit,
        num_choices=num_choices,
        num_correct=num_correct,
        rag_namespace=rag_namespace,
        llm_rule=llm_rule,
        custom_rubric=custom_rubric,
    )


def format_quiz_mcp_response_for_slack(tool_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if not payload.get("ok"):
        return {"text": f"⚠️ 퀴즈 도구(`{tool_name}`) 실행 중 오류가 발생했습니다: {payload.get('error')}", "blocks": None}

    res = payload.get("result") or {}
    if isinstance(res, dict) and res.get("aborted"):
        return {"text": f"⚠️ 퀴즈 처리가 중단되었습니다: {res.get('error') or '조건 불충족'}", "blocks": None}

    if tool_name in ("list_quizzes", "query_quizzes"):
        return build_quiz_list_select_blocks(res.get("quizzes") or [], page=0, topic_filter=res.get("topic"))

    if tool_name == "get_quiz_detail":
        if not res.get("found"):
            return {"text": f"❌ `{res.get('query') or '요청하신 조건'}`에 해당하는 퀴즈가 없습니다.", "blocks": None}
        return build_quiz_slack_blocks(res.get("quiz_record") or {}, tool_name=tool_name)

    if tool_name == "delete_quiz":
        if isinstance(res, dict) and res.get("needs_confirmation"):
            return build_delete_confirm_blocks(res.get("candidates") or [], query_text=res.get("query"))
        return {"text": f"🗑️ 퀴즈 삭제 결과: `{json.dumps(res, ensure_ascii=False)}`", "blocks": None}

    if tool_name == "export_quiz_bundle":
        return {"text": f"📦 문제집 번들 내보내기 완료: `{res.get('path')}` ({res.get('count', 0)}건)", "blocks": None}

    if tool_name in ("search_rag", "sync_rag_index", "index_external_documents"):
        return {"text": f"🧠 RAG 작업(`{tool_name}`) 완료: `{json.dumps(res, ensure_ascii=False)[:800]}`", "blocks": None}

    if tool_name in ("evaluate_submitted_quiz", "grade_pending_submissions_by_id"):
        if isinstance(res, dict) and res.get("feedback_text"):
            return {"text": str(res["feedback_text"]), "blocks": None}
        results = res.get("results") if isinstance(res, dict) else None
        if results:
            lines = [f"📊 *채점 완료 ({res.get('quiz_id', '')} — {len(results)}건)*"]
            for r in results:
                ev = r.get("evaluation") or {}
                verdict = ev.get("verdict") or ev.get("status") or "완료"
                score = ev.get("score")
                score_str = f" ({score}점)" if score is not None else ""
                lines.append(f"• <@{r.get('user_id', 'learner')}>: *{verdict}*{score_str} — 답안: `{r.get('user_answer', '')}`")
                fb = ev.get("feedback") or ev.get("summary_feedback") or ev.get("explanation")
                if fb:
                    lines.append(f"  └ {fb}")
            return {"text": "\n".join(lines), "blocks": None}
        return {"text": str((res or {}).get("message") or "채점할 제출 답안이 없습니다."), "blocks": None}

    if tool_name == "set_quiz_grading_mode_by_id" and isinstance(res, dict) and res.get("feedback_text"):
        return {"text": str(res["feedback_text"]), "blocks": None}

    quiz_rec = extract_quiz_record(payload)
    saved_path = res.get("saved_path") if isinstance(res, dict) else None
    ls_project = res.get("ls_project") if isinstance(res, dict) else None
    return build_quiz_slack_blocks(quiz_rec, tool_name=tool_name, saved_path=saved_path, ls_project=ls_project)