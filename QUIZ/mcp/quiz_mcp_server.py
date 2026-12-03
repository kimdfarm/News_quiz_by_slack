from __future__ import annotations

import json
import os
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
from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from QUIZ.types import load_all_quiz_types
from datetime import datetime, timezone
import uuid
from QUIZ.engine.engine_essay import grade_essay_submission
from QUIZ.storage.quiz_grader import grade_quiz_submission, review_quiz_rebuttal ,_extract_json
from QUIZ.storage.quiz_postprocess import extract_urls_from_record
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


import math
import re


def _quiz_record_to_delete_text(rec: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in ("quiz_id", "title", "topic", "question_type", "passage", "summary"):
        val = rec.get(key)
        if val:
            parts.append(str(val))
    questions = rec.get("questions")
    if isinstance(questions, list):
        for q in questions[:3]:
            if isinstance(q, dict):
                if q.get("question"):
                    parts.append(str(q["question"]))
                if q.get("answer"):
                    parts.append(str(q["answer"]))
    return " | ".join(parts).strip()


def _embed_texts_for_delete_match(texts: List[str]) -> Optional[List[List[float]]]:
    if not texts:
        return None

    # 1) Ollama embeddings API 시도
    try:
        import requests

        base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        embed_model = os.getenv("QUIZ_EMBED_MODEL") or os.getenv("OLLAMA_MODEL") or "gemma3:4b"
        vectors: List[List[float]] = []
        for t in texts:
            resp = requests.post(
                f"{base_url}/api/embeddings",
                json={"model": embed_model, "prompt": t},
                timeout=30,
            )
            resp.raise_for_status()
            emb = resp.json().get("embedding")
            if not isinstance(emb, list) or not emb:
                vectors = []
                break
            vectors.append([float(x) for x in emb])
        if vectors and len(vectors) == len(texts):
            return vectors
    except Exception:
        pass

    # 2) SentenceTransformer 폴백 시도
    try:
        from sentence_transformers import SentenceTransformer

        model_name = os.getenv("QUIZ_ST_MODEL") or "paraphrase-multilingual-MiniLM-L12-v2"
        model = SentenceTransformer(model_name)
        encoded = model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in encoded]
    except Exception:
        return None

def _cosine_similarity_for_delete(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def find_similar_quizzes_for_delete(
    dbms: QuizProjectDBMS,
    query: str,
    *,
    topic: Optional[str] = None,
    top_k: int = 5,
    min_similarity: float = 0.22,
) -> List[Dict[str, Any]]:
    """삭제 요청 질의와 임베딩 유사도가 높은 상위 N개 퀴즈를 반환합니다."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    candidates = [r for r in (records or []) if isinstance(r, dict)]
    if not candidates:
        return []

    doc_texts = [_quiz_record_to_delete_text(r) for r in candidates]
    vectors = _embed_texts_for_delete_match([cleaned_query] + doc_texts)

    if vectors and len(vectors) == len(candidates) + 1:
        q_vec = vectors[0]
        doc_vecs = vectors[1:]
        scored: List[tuple[float, Dict[str, Any]]] = []
        for rec, d_vec in zip(candidates, doc_vecs):
            score = _cosine_similarity_for_delete(q_vec, d_vec)
            if score >= min_similarity:
                copied = dict(rec)
                copied["_similarity"] = score
                scored.append((score, copied))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[: max(1, int(top_k))]]

    # 임베딩 사용 불가 시 토큰/키워드 매칭 폴백
    tokens = [t.lower() for t in re.findall(r"[가-힣A-Za-z0-9_]+", cleaned_query) if len(t) >= 2]
    if not tokens:
        tokens = [cleaned_query.lower()]

    matched: List[tuple[int, Dict[str, Any]]] = []
    for rec, text in zip(candidates, doc_texts):
        low = text.lower()
        hits = sum(1 for tok in tokens if tok in low)
        if hits > 0:
            copied = dict(rec)
            copied["_similarity"] = float(hits) / max(1, len(tokens))
            matched.append((hits, copied))
    matched.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in matched[: max(1, int(top_k))]]

def get_core_dbms() -> QuizProjectDBMS:
    """퀴즈 저장소 DBMS 인스턴스를 반환합니다."""
    return QuizProjectDBMS()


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
    """외부 텍스트/문서/JSON/파일 및 추가 규칙을 출제용 입력 텍스트로 조합합니다."""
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
    """공통 퀴즈 생성 파이프라인 실행기."""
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
                return filtered
        return docs

    result = generate_and_save_quiz_with_graph(
        user_text=combined_text,
        fetch_articles_fn=_rag_fetcher,
        llm_call_fn=_default_llm_call,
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
    """객관식(선지 선택형) 퀴즈를 생성하고 저장소에 저장합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="multiple_choice",
        default_limit=4,
        topic=topic,
        keyword=keyword,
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
    """주관식(단답형) 퀴즈를 생성하고 저장소에 저장합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="short_answer",
        default_limit=3,
        topic=topic,
        keyword=keyword,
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
    """서술형(논술형) 퀴즈를 생성하고 저장소에 저장합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="essay",
        default_limit=5,
        topic=topic,
        keyword=keyword,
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
    """진술의 참/거짓(O/X)을 판별하는 퀴즈를 생성하고 저장소에 저장합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="ox_quiz",
        default_limit=3,
        topic=topic,
        keyword=keyword,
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
    """빈칸 추론형 퀴즈를 생성하고 저장소에 저장합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="fill_in_the_blank",
        default_limit=3,
        topic=topic,
        keyword=keyword,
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
    """복수 관점과 입장을 비교·논증하는 다각도 비교 서술형 퀴즈를 생성하고 저장소에 저장합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="multi_perspective",
        default_limit=6,
        topic=topic,
        keyword=keyword,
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
    """Core LangGraph 파이프라인으로 퀴즈를 생성하고 저장소에 저장합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type=question_type,
        default_limit=4,
        topic=topic,
        keyword=keyword,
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
    """기존 퀴즈 ID를 기반으로 형식을 바꾸거나 재출제합니다."""
    dbms = get_core_dbms()
    found = get_quiz_detail(quiz_id=quiz_id, topic=topic)
    if not found.get("found") or not found.get("quiz_record"):
        return {"aborted": True, "error": f"quiz_id='{quiz_id}' 를 찾을 수 없습니다."}

    source_quiz = found["quiz_record"]
    mode = normalize_storage_mode(storage_mode or source_quiz.get("storage_mode") or "sqlite")
    resolved_format = target_format or question_type

    return regenerate_quiz_from_record(
        source_quiz=source_quiz,
        user_text=user_text,
        llm_call_fn=_default_llm_call,
        dbms=dbms,
        target_format=resolved_format,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
    )


# --- RAG & 조회/관리 툴 ---


@core_mcp.tool()
def sync_rag_index(
    storage_mode: str = "sqlite",
    candidate_articles_json: Optional[str] = None,
    max_fetch: int = 300,
    rag_namespace: Optional[str] = None,
) -> Dict[str, Any]:
    """지정된 DB 모드('sqlite' 또는 'postgres')의 RAG 인덱스를 동기화합니다."""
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
    """지정된 DB 모드('sqlite' 또는 'postgres')에서 하이브리드 RAG 검색을 수행합니다."""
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
    """외부 텍스트/문서/JSON/파일을 RAG 인덱스에 색인합니다."""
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
def list_quizzes(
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
def get_quiz_detail(quiz_id: str, topic: Optional[str] = None) -> Dict[str, Any]:
    """quiz_id로 퀴즈 상세 데이터를 조회합니다."""
    dbms = get_core_dbms()
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    for rec in records:
        if str(rec.get("quiz_id")) == str(quiz_id):
            return {"found": True, "quiz_record": rec}
    return {"found": False, "quiz_record": None}


@core_mcp.tool()
def list_quiz_types() -> Dict[str, Any]:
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


@core_mcp.tool()
def query_quizzes(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: int = 10,
) -> Dict[str, Any]:
    """주제, quiz_id, 키워드로 저장된 퀴즈 레코드를 검색·조회합니다."""
    dbms = get_core_dbms()
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    matched: List[Dict[str, Any]] = []
    kw = (keyword or "").strip().lower()
    for rec in records:
        if quiz_id and str(rec.get("quiz_id")) != str(quiz_id):
            continue
        if kw:
            haystack = json.dumps(rec, ensure_ascii=False, default=str).lower()
            if kw not in haystack:
                continue
        matched.append(rec)
    sliced = matched[-limit:] if limit > 0 else matched
    return {"count": len(sliced), "quizzes": sliced}


@core_mcp.tool()
def import_quiz_records(
    json_payload: Any,
    fallback_topic: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """외부 퀴즈 JSON 데이터를 검증한 뒤 저장소에 적재합니다."""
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
    """quiz_id, topic, 전체 또는 검색어(~~ 삭제해줘)로 퀴즈를 삭제하거나 삭제 후보를 찾습니다."""
    dbms = get_core_dbms()

    if confirmed:
        target_ids: List[str] = []

        if delete_all:
            all_recs = dbms.select_quizzes() or []
            target_ids = [
                str(r.get("quiz_id")).strip()
                for r in all_recs
                if isinstance(r, dict) and str(r.get("quiz_id") or "").strip()
            ]
        elif quiz_id:
            target_ids = [str(quiz_id).strip()]
        elif topic:
            topic_recs = dbms.select_quizzes(topic=topic) or []
            target_ids = [
                str(r.get("quiz_id")).strip()
                for r in topic_recs
                if isinstance(r, dict) and str(r.get("quiz_id") or "").strip()
            ]

        if not target_ids:
            return {"deleted": False, "deleted_ids": [], "failed_ids": [], "error": "삭제할 quiz_id가 없습니다."}

        deleted_ids: List[str] = []
        failed_ids: List[str] = []
        for qid in target_ids:
            if dbms.delete_quiz(qid):
                deleted_ids.append(qid)
            else:
                failed_ids.append(qid)

        return {
            "deleted": len(deleted_ids) > 0,
            "deleted_count": len(deleted_ids),
            "deleted_ids": deleted_ids,
            "failed_ids": failed_ids,
        }

    search_q = str(query or topic or quiz_id or "").strip()
    candidates = find_similar_quizzes_for_delete(
        dbms,
        query=search_q,
        topic=topic,
        top_k=top_k,
    )
    return {
        "needs_confirmation": True,
        "query": search_q,
        "candidates": candidates,
    }

@core_mcp.tool()
def export_quiz_bundle(
    topics: Optional[List[str]] = None,
    template_style: str = "csat_2col",
    output_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """저장된 퀴즈들을 문제집 번들 JSON 파일로 내보냅니다."""
    dbms = get_core_dbms()
    collected: List[Dict[str, Any]] = []
    if topics:
        for t in topics:
            collected.extend(dbms.select_quizzes(topic=t))
    else:
        collected = dbms.select_quizzes()

    out_path = Path(output_filename or f"quiz_bundle_{template_style}.json")
    payload = {
        "template_style": template_style,
        "count": len(collected),
        "quizzes": collected,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"exported": True, "path": str(out_path.resolve()), "count": len(collected)}

@core_mcp.tool()
def generate_custom_quiz(
    user_text: str,
    data_dict: Optional[Dict[str, Any]] = None,
    question_type: Optional[str] = None,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[Any] = None,
    json_payload: Any = None,
    file_path: Optional[str] = None,
    source_name: Optional[str] = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    use_rag: bool = False,
    rag_namespace: Optional[str] = None,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """사용자가 dict/문서/텍스트로 직접 고른 커스텀 데이터를 기반으로 퀴즈를 생성합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type=question_type,
        default_limit=4,
        topic=topic,
        keyword=keyword,
        category=category,
        texts=texts,
        documents=documents,
        data_dict=data_dict,
        json_payload=json_payload,
        file_path=file_path,
        source_name=source_name,
        storage_mode=storage_mode,
        limit=limit,
        num_choices=num_choices,
        num_correct=num_correct,
        use_rag=use_rag,
        rag_namespace=rag_namespace,
        llm_rule=llm_rule,
        custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_template_csat_quiz(
    user_text: str,
    data_dict: Optional[Dict[str, Any]] = None,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[Any] = None,
    json_payload: Any = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    use_rag: bool = False,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """수능 지문형 템플릿(M지선 N답형 지원)과 선택한 데이터(dict)로 퀴즈를 생성합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="csat_passage_set",
        default_limit=4,
        topic=topic,
        keyword=keyword,
        texts=texts,
        documents=documents,
        data_dict=data_dict,
        json_payload=json_payload,
        storage_mode=storage_mode,
        limit=limit,
        num_choices=num_choices,
        num_correct=num_correct,
        use_rag=use_rag,
        llm_rule=llm_rule,
        custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_template_comparison_quiz(
    user_text: str,
    data_dict: Optional[Dict[str, Any]] = None,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[Any] = None,
    json_payload: Any = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    use_rag: bool = False,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """다각도 관점 비교 템플릿과 선택한 데이터(dict)로 비교 서술형 퀴즈를 생성합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="multi_perspective",
        default_limit=5,
        topic=topic,
        keyword=keyword,
        texts=texts,
        documents=documents,
        data_dict=data_dict,
        json_payload=json_payload,
        storage_mode=storage_mode,
        limit=limit,
        use_rag=use_rag,
        llm_rule=llm_rule,
        custom_rubric=custom_rubric,
    )


@core_mcp.tool()
def generate_template_ox_quiz(
    user_text: str,
    data_dict: Optional[Dict[str, Any]] = None,
    topic: Optional[str] = None,
    keyword: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[Any] = None,
    json_payload: Any = None,
    storage_mode: str = "sqlite",
    limit: Optional[int] = None,
    use_rag: bool = False,
    llm_rule: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """OX 진위 판별 템플릿과 선택한 데이터(dict)로 OX 퀴즈를 생성합니다."""
    return _run_quiz_generation(
        user_text=user_text,
        question_type="ox_quiz",
        default_limit=3,
        topic=topic,
        keyword=keyword,
        texts=texts,
        documents=documents,
        data_dict=data_dict,
        json_payload=json_payload,
        storage_mode=storage_mode,
        limit=limit,
        use_rag=use_rag,
        llm_rule=llm_rule,
        custom_rubric=custom_rubric,
    )





def _load_quiz_or_error(
    quiz_id: str,
    topic: Optional[str] = None,
) -> tuple[Optional[QuizProjectDBMS], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    qid = str(quiz_id or "").strip()
    if not qid:
        return None, None, {"ok": False, "error": "quiz_id가 비어 있습니다."}

    dbms = get_core_dbms()
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    for rec in records or []:
        if isinstance(rec, dict) and str(rec.get("quiz_id") or "").strip() == qid:
            return dbms, dict(rec), None
    return dbms, None, {"ok": False, "error": f"quiz_id='{qid}'에 해당하는 퀴즈를 찾을 수 없습니다."}


def _save_updated_quiz_record(
    dbms: QuizProjectDBMS,
    rec: Dict[str, Any],
    fallback_topic: Optional[str] = None,
) -> str:
    target_topic = str(rec.get("topic") or fallback_topic or "general").strip() or "general"
    rec["topic"] = target_topic
    return dbms.save_quiz(topic=target_topic, quiz_record=rec)


@core_mcp.tool()
def rewrite_quiz_by_id(
    quiz_id: str,
    instruction: str,
    topic: Optional[str] = None,
    target_format: Optional[str] = None,
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    custom_rubric: Optional[List[str]] = None,
    storage_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """quiz_id로 지정된 한 문제를 요청 지시에 따라 재작성하고 저장합니다."""
    dbms, source_quiz, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or source_quiz is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    mode = normalize_storage_mode(storage_mode or source_quiz.get("storage_mode") or "sqlite")
    resolved_format = target_format or question_type

    regen_res = regenerate_quiz_from_record(
        source_quiz=source_quiz,
        user_text=instruction,
        llm_call_fn=_default_llm_call,
        dbms=dbms,
        target_format=resolved_format,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
    )
    updated_rec = dict((regen_res or {}).get("quiz_record") or {})
    if updated_rec:
        if custom_rubric:
            updated_rec["rubric"] = list(custom_rubric)
        updated_rec["rewritten_from_quiz_id"] = str(quiz_id).strip()
        updated_rec["rewrite_instruction"] = instruction
        saved_path = _save_updated_quiz_record(dbms, updated_rec, fallback_topic=topic or source_quiz.get("topic"))
        regen_res["quiz_record"] = updated_rec
        regen_res["saved_path"] = saved_path

    return {
        "ok": True,
        "source_quiz_id": str(quiz_id).strip(),
        "new_quiz_id": updated_rec.get("quiz_id"),
        "result": regen_res,
    }


def _quiz_submission_file_path(dbms: QuizProjectDBMS, quiz_id: str) -> str:
    """각 quiz_id별 제출 메시지 전용 JSON 파일 경로를 반환합니다."""
    safe_qid = re.sub(r'[\\/*?:"<>|]+', "_", str(quiz_id or "").strip()) or "unknown_quiz"
    sub_dir = os.path.join(dbms.base_dir, "submissions")
    os.makedirs(sub_dir, exist_ok=True)
    return os.path.join(sub_dir, f"{safe_qid}.json")


def _read_quiz_submissions_doc(dbms: QuizProjectDBMS, quiz_id: str) -> Dict[str, Any]:
    fp = _quiz_submission_file_path(dbms, quiz_id)
    now_iso = datetime.now(timezone.utc).isoformat()
    if os.path.exists(fp):
        try:
            data = dbms._read_json(fp)
            if isinstance(data, dict):
                data.setdefault("quiz_id", str(quiz_id).strip())
                data.setdefault("grading_mode", "auto")
                data.setdefault("messages", [])
                return data
        except Exception:
            pass
    return {
        "schema_version": "1.0",
        "quiz_id": str(quiz_id).strip(),
        "grading_mode": "auto",
        "created_at": now_iso,
        "updated_at": now_iso,
        "messages": [],
    }


def _write_quiz_submissions_doc(dbms: QuizProjectDBMS, quiz_id: str, doc: Dict[str, Any]) -> str:
    fp = _quiz_submission_file_path(dbms, quiz_id)
    doc["quiz_id"] = str(quiz_id).strip()
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    dbms._atomic_write(fp, doc)
    return fp


def _grade_single_answer_against_record(
    *,
    dbms: QuizProjectDBMS,
    rec: Dict[str, Any],
    user_id: str,
    user_answer: str,
    selected_indices: Optional[List[int]] = None,
    persist_evaluation: bool = True,
) -> Dict[str, Any]:
    q_list = rec.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    choices = first_q.get("choices") or []
    is_mc = bool(choices) and not bool(rec.get("is_essay"))
    grading_policy = rec.get("grading_policy") or {}

    if is_mc:
        return grade_quiz_submission(
            quiz_record=rec,
            user_answer=user_answer,
            user_id=user_id,
            llm_call_fn=_default_llm_call,
            selected_indices=selected_indices or None,
            dbms=dbms if persist_evaluation else None,
        )

    graded = grade_essay_submission(
        quiz_record=rec,
        user_answer=user_answer,
        llm_call_fn=_default_llm_call,
    )
    if grading_policy:
        graded["applied_grading_policy"] = grading_policy
    return {
        "status": "ok",
        "mode": "essay",
        "user_id": user_id,
        "evaluation": graded,
    }


@core_mcp.tool()
def feedback_quiz_by_id(
    quiz_id: str,
    focus: Optional[str] = None,
    rebuttal_text: Optional[str] = None,
    user_id: str = "learner",
    topic: Optional[str] = None,
    persist_to_record: bool = True,
) -> Dict[str, Any]:
    """quiz_id 문제에 대한 피드백을 제공하며, 사용자의 반박이 있으면 근거 기반으로 논리적으로 반박합니다."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    argument_text = str(rebuttal_text or focus or "").strip()
    rebuttal_result: Optional[Dict[str, Any]] = None
    if argument_text:
        rebuttal_result = review_quiz_rebuttal(
            quiz_record=rec,
            user_message=argument_text,
            user_id=user_id,
            llm_call_fn=_default_llm_call,
            dbms=dbms if persist_to_record else None,
        )

    q_list = rec.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    evidence = {
        "quiz_id": rec.get("quiz_id"),
        "title": rec.get("title"),
        "passage": rec.get("passage") or "",
        "question": first_q,
        "rubric": rec.get("rubric") or [],
        "source_excerpts": rec.get("source_excerpts") or [],
        "source_urls": extract_urls_from_record(rec),
    }

    prompt = (
        "당신은 엄밀한 논증 검증관이자 출제 피드백 전문가입니다. 반드시 한국어 JSON만 출력하세요.\n"
        "제공된 문제 근거만 사실로 인정하고, 사용자의 반박/의견이 있다면 감정이나 추측 없이 "
        "근거 대조 → 논리적 반박(또는 반박 타당성 검토) → 결론 순으로 논리적으로 반박하세요.\n"
        "사용자가 지문에 없는 전제를 가져오거나 범위를 과도하게 확장한 경우 그 논리적 비약을 명확히 지적하세요.\n\n"
        f"[사용자 반박/요청]\n{argument_text or '전반적 문항 피드백'}\n\n"
        f"[문제 근거]\n{json.dumps(evidence, ensure_ascii=False, default=str)[:3600]}\n\n"
        "출력 JSON 형식:\n"
        "{\n"
        '  "rebuttal_verdict": "반박 기각(기존 출제 타당) | 부분 수용 | 반박 타당",\n'
        '  "logical_rebuttal": "근거 대조 및 논리적 반박 본문",\n'
        '  "summary": "핵심 요약",\n'
        '  "feedback_points": ["구체적 피드백"],\n'
        '  "study_tip": "학습 가이드"\n'
        "}"
    )
    raw = _default_llm_call(prompt, 1800) or ""
    parsed = _extract_json(raw) or {
        "rebuttal_verdict": "반박 검토 완료",
        "logical_rebuttal": (rebuttal_result or {}).get("raw_reply") or raw.strip(),
        "summary": raw.strip()[:200],
        "feedback_points": [raw.strip()],
    }

    entry = {
        "feedback_id": f"fb_{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "rebuttal_text": argument_text,
        "feedback": parsed,
    }
    if persist_to_record:
        fb_list = list(rec.get("item_feedbacks") or [])
        fb_list.append(entry)
        rec["item_feedbacks"] = fb_list[-30:]
        _save_updated_quiz_record(dbms, rec, fallback_topic=topic or rec.get("topic"))

    return {
        "ok": True,
        "quiz_id": str(quiz_id).strip(),
        "question_stem": first_q.get("stem", ""),
        "rebuttal_review": rebuttal_result,
        "feedback": parsed,
        "saved": persist_to_record,
    }


@core_mcp.tool()
def set_quiz_grading_mode_by_id(
    quiz_id: str,
    grading_mode: str = "auto",
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """quiz_id 문제의 채점 모드를 'auto'(즉시 채점) 또는 'batch'(한꺼번에 채점)로 설정합니다."""
    mode = str(grading_mode or "auto").strip().lower()
    if mode not in ("auto", "batch"):
        return {"ok": False, "error": "grading_mode는 'auto' 또는 'batch'여야 합니다."}

    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    sub_doc = _read_quiz_submissions_doc(dbms, str(quiz_id).strip())
    sub_doc["grading_mode"] = mode
    sub_file = _write_quiz_submissions_doc(dbms, str(quiz_id).strip(), sub_doc)

    rec["submission_grading_mode"] = mode
    _save_updated_quiz_record(dbms, rec, fallback_topic=topic or rec.get("topic"))

    pending_cnt = sum(1 for m in (sub_doc.get("messages") or []) if not m.get("graded"))
    return {
        "ok": True,
        "quiz_id": str(quiz_id).strip(),
        "grading_mode": mode,
        "pending_ungraded_count": pending_cnt,
        "submissions_file": sub_file,
    }


@core_mcp.tool()
def submit_quiz_answer_message_by_id(
    quiz_id: str,
    user_id: str,
    user_answer: str = "",
    selected_indices: Optional[List[int]] = None,
    message_text: Optional[str] = None,
    grading_mode: Optional[str] = None,
    channel_id: Optional[str] = None,
    thread_ts: Optional[str] = None,
    message_ts: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """각 quiz_id 전용 JSON 파일에 제출 메시지를 저장하고, 'auto' 모드면 즉시 채점하며 'batch' 모드면 미채점으로 누적합니다."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    qid = str(quiz_id).strip()
    sub_doc = _read_quiz_submissions_doc(dbms, qid)
    effective_mode = str(grading_mode or sub_doc.get("grading_mode") or rec.get("submission_grading_mode") or "auto").strip().lower()
    if effective_mode not in ("auto", "batch"):
        effective_mode = "auto"
    sub_doc["grading_mode"] = effective_mode

    ans_clean = str(user_answer or "").strip()
    msg_clean = str(message_text if message_text is not None else ans_clean).strip()
    sel_clean = [int(x) for x in (selected_indices or []) if str(x).isdigit()]

    msg_entry: Dict[str, Any] = {
        "message_id": f"msg_{uuid.uuid4().hex[:8]}",
        "quiz_id": qid,
        "user_id": str(user_id or "anonymous").strip(),
        "user_answer": ans_clean,
        "selected_indices": sel_clean,
        "message_text": msg_clean,
        "channel_id": channel_id or "",
        "thread_ts": thread_ts or "",
        "message_ts": message_ts or "",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "graded": False,
        "evaluation": None,
    }

    immediate_eval: Optional[Dict[str, Any]] = None
    if effective_mode == "auto" and (ans_clean or sel_clean):
        immediate_eval = _grade_single_answer_against_record(
            dbms=dbms,
            rec=rec,
            user_id=msg_entry["user_id"],
            user_answer=ans_clean or msg_clean,
            selected_indices=sel_clean or None,
            persist_evaluation=True,
        )
        msg_entry["graded"] = True
        msg_entry["graded_at"] = datetime.now(timezone.utc).isoformat()
        msg_entry["evaluation"] = immediate_eval

    messages = list(sub_doc.get("messages") or [])
    messages.append(msg_entry)
    sub_doc["messages"] = messages
    sub_file = _write_quiz_submissions_doc(dbms, qid, sub_doc)

    # 메인 퀴즈 레코드에도 제출 메시지 이력 동기화
    rec_subs = list(rec.get("submissions") or [])
    rec_subs.append({
        "submission_id": msg_entry["message_id"],
        "quiz_id": qid,
        "user_id": msg_entry["user_id"],
        "user_answer": ans_clean,
        "selected_indices": sel_clean,
        "message_text": msg_clean,
        "submitted_at": msg_entry["submitted_at"],
        "graded": msg_entry["graded"],
    })
    rec["submissions"] = rec_subs[-200:]
    _save_updated_quiz_record(dbms, rec, fallback_topic=topic or rec.get("topic"))

    pending_cnt = sum(1 for m in messages if not m.get("graded"))
    return {
        "ok": True,
        "quiz_id": qid,
        "grading_mode": effective_mode,
        "graded_immediately": bool(immediate_eval),
        "pending_ungraded_count": pending_cnt,
        "message_entry": msg_entry,
        "evaluation": immediate_eval,
        "submissions_file": sub_file,
    }


@core_mcp.tool()
def grade_pending_submissions_by_id(
    quiz_id: str,
    include_already_graded: bool = False,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """채점 요청 시 quiz_id 전용 제출 JSON 파일에서 채점 이전의 답안 메시지들을 한꺼번에 모두 채점합니다."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    qid = str(quiz_id).strip()
    sub_doc = _read_quiz_submissions_doc(dbms, qid)
    messages = list(sub_doc.get("messages") or [])

    targets = [
        m for m in messages
        if isinstance(m, dict) and (include_already_graded or not bool(m.get("graded")))
    ]
    if not targets:
        return {
            "ok": True,
            "quiz_id": qid,
            "graded_count": 0,
            "results": [],
            "message": "채점할 미채점 답안 메시지가 없습니다.",
            "submissions_file": _quiz_submission_file_path(dbms, qid),
        }

    graded_results: List[Dict[str, Any]] = []
    numeric_scores: List[float] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for m in targets:
        ans_text = str(m.get("user_answer") or m.get("message_text") or "").strip()
        sel_idx = list(m.get("selected_indices") or [])
        uid = str(m.get("user_id") or "learner")

        ev_res = _grade_single_answer_against_record(
            dbms=dbms,
            rec=rec,
            user_id=uid,
            user_answer=ans_text,
            selected_indices=sel_idx or None,
            persist_evaluation=True,
        )
        m["graded"] = True
        m["graded_at"] = now_iso
        m["evaluation"] = ev_res

        graded_results.append({
            "message_id": m.get("message_id"),
            "user_id": uid,
            "user_answer": ans_text,
            "evaluation": ev_res,
        })

        inner_ev = ev_res.get("evaluation") if isinstance(ev_res, dict) else {}
        if isinstance(inner_ev, dict) and isinstance(inner_ev.get("score"), (int, float)):
            numeric_scores.append(float(inner_ev["score"]))

    sub_doc["messages"] = messages
    sub_file = _write_quiz_submissions_doc(dbms, qid, sub_doc)

    avg_score = round(sum(numeric_scores) / len(numeric_scores), 2) if numeric_scores else None
    return {
        "ok": True,
        "quiz_id": qid,
        "graded_count": len(graded_results),
        "average_score": avg_score,
        "results": graded_results,
        "submissions_file": sub_file,
    }

@core_mcp.tool()
def critique_quiz_by_id(
    quiz_id: str,
    critique_angle: Optional[str] = None,
    user_id: str = "mcp_user",
    topic: Optional[str] = None,
    persist_to_record: bool = True,
) -> Dict[str, Any]:
    """quiz_id로 지정된 한 문제의 논리·근거·선지·정답 타당성을 비평합니다."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    msg = critique_angle or "이 문제의 지문, 문항, 선택지/정답, 해설, 채점 기준에 논리적 오류나 비약이 없는지 엄격하게 비평해 주세요."
    critique_res = review_quiz_rebuttal(
        quiz_record=rec,
        user_message=msg,
        user_id=user_id,
        llm_call_fn=_default_llm_call,
        dbms=dbms if persist_to_record else None,
    )
    return {
        "ok": True,
        "quiz_id": str(quiz_id).strip(),
        "critique": critique_res,
    }


@core_mcp.tool()
def record_submitted_quiz_message(
    quiz_id: str,
    user_id: str,
    user_answer: str = "",
    selected_indices: Optional[List[int]] = None,
    message_text: Optional[str] = None,
    channel_id: Optional[str] = None,
    thread_ts: Optional[str] = None,
    submission_id: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """quiz_id 문제에 대해 제출된 답안지 및 원문 메시지를 레코드에 저장합니다."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    sub_id = str(submission_id or f"sub_{uuid.uuid4().hex[:8]}").strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    submission_entry = {
        "submission_id": sub_id,
        "quiz_id": str(quiz_id).strip(),
        "user_id": str(user_id or "anonymous").strip(),
        "user_answer": str(user_answer or "").strip(),
        "selected_indices": list(selected_indices or []),
        "message_text": str(message_text if message_text is not None else user_answer or "").strip(),
        "channel_id": channel_id or "",
        "thread_ts": thread_ts or "",
        "submitted_at": now_iso,
    }

    submissions = list(rec.get("submissions") or [])
    existing_idx = next(
        (i for i, item in enumerate(submissions) if isinstance(item, dict) and item.get("submission_id") == sub_id),
        None,
    )
    if existing_idx is not None:
        submissions[existing_idx] = submission_entry
    else:
        submissions.append(submission_entry)

    rec["submissions"] = submissions
    saved_path = _save_updated_quiz_record(dbms, rec, fallback_topic=topic or rec.get("topic"))

    return {
        "ok": True,
        "quiz_id": str(quiz_id).strip(),
        "submission_id": sub_id,
        "total_submissions": len(submissions),
        "submission": submission_entry,
        "saved_path": saved_path,
    }


@core_mcp.tool()
def evaluate_submitted_answer_by_id(
    quiz_id: str,
    user_id: str = "learner",
    user_answer: Optional[str] = None,
    selected_indices: Optional[List[int]] = None,
    submission_id: Optional[str] = None,
    topic: Optional[str] = None,
    persist_evaluation: bool = True,
) -> Dict[str, Any]:
    """quiz_id 문제에 제출된 답안지 1건을 평가합니다(직접 답안 입력 또는 저장된 제출 건 조회)."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    submissions = [s for s in (rec.get("submissions") or []) if isinstance(s, dict)]
    target_sub: Optional[Dict[str, Any]] = None
    if submission_id:
        target_sub = next((s for s in submissions if s.get("submission_id") == submission_id), None)
    elif user_answer is None and selected_indices is None and submissions:
        matched_by_user = [s for s in submissions if s.get("user_id") == user_id]
        target_sub = matched_by_user[-1] if matched_by_user else submissions[-1]

    ans_text = str(
        user_answer
        if user_answer is not None
        else ((target_sub or {}).get("user_answer") or (target_sub or {}).get("message_text") or "")
    ).strip()
    sel_idx = (
        list(selected_indices)
        if selected_indices is not None
        else list((target_sub or {}).get("selected_indices") or [])
    )
    effective_user_id = str((target_sub or {}).get("user_id") or user_id or "learner").strip()

    if not ans_text and not sel_idx:
        return {"ok": False, "error": f"quiz_id='{quiz_id}'에 평가할 제출 답안이 없습니다."}

    grading_policy = rec.get("grading_policy") or {}
    q_list = rec.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    choices = first_q.get("choices") or []
    is_mc = bool(choices) and not bool(rec.get("is_essay"))

    if is_mc:
        eval_result = grade_quiz_submission(
            quiz_record=rec,
            user_answer=ans_text,
            user_id=effective_user_id,
            llm_call_fn=_default_llm_call,
            selected_indices=sel_idx or None,
            dbms=dbms if persist_evaluation else None,
        )
    else:
        graded = grade_essay_submission(
            quiz_record=rec,
            user_answer=ans_text,
            llm_call_fn=_default_llm_call,
        )
        if grading_policy:
            graded["applied_grading_policy"] = grading_policy
        eval_result = {
            "status": "ok",
            "mode": "essay",
            "user_id": effective_user_id,
            "evaluation": graded,
        }

    if persist_evaluation:
        eval_log = {
            "eval_id": f"eval_{uuid.uuid4().hex[:8]}",
            "submission_id": (target_sub or {}).get("submission_id"),
            "user_id": effective_user_id,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "result": eval_result,
        }
        evals = list(rec.get("evaluations") or [])
        evals.append(eval_log)
        rec["evaluations"] = evals[-50:]
        _save_updated_quiz_record(dbms, rec, fallback_topic=topic or rec.get("topic"))

    return {
        "ok": True,
        "quiz_id": str(quiz_id).strip(),
        "user_id": effective_user_id,
        "result": eval_result,
    }


@core_mcp.tool()
def evaluate_all_submissions_by_id(
    quiz_id: str,
    topic: Optional[str] = None,
    persist_evaluations: bool = True,
) -> Dict[str, Any]:
    """quiz_id 문제에 한꺼번에 누적된 제출 답안지들을 일괄 평가합니다."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    submissions = [s for s in (rec.get("submissions") or []) if isinstance(s, dict)]
    if not submissions:
        return {
            "ok": True,
            "quiz_id": str(quiz_id).strip(),
            "count": 0,
            "results": [],
            "message": "평가할 제출 답안지가 없습니다.",
        }

    batch_results: List[Dict[str, Any]] = []
    numeric_scores: List[float] = []

    for sub in submissions:
        sub_id = sub.get("submission_id")
        single = evaluate_submitted_answer_by_id(
            quiz_id=str(quiz_id).strip(),
            user_id=str(sub.get("user_id") or "learner"),
            user_answer=str(sub.get("user_answer") or sub.get("message_text") or ""),
            selected_indices=list(sub.get("selected_indices") or []) or None,
            submission_id=sub_id,
            topic=topic or rec.get("topic"),
            persist_evaluation=persist_evaluations,
        )
        batch_results.append({
            "submission_id": sub_id,
            "user_id": sub.get("user_id"),
            "evaluation": single.get("result"),
        })
        ev = ((single.get("result") or {}).get("evaluation") or {})
        if isinstance(ev, dict) and isinstance(ev.get("score"), (int, float)):
            numeric_scores.append(float(ev["score"]))

    avg_score = round(sum(numeric_scores) / len(numeric_scores), 2) if numeric_scores else None
    return {
        "ok": True,
        "quiz_id": str(quiz_id).strip(),
        "count": len(batch_results),
        "average_score": avg_score,
        "results": batch_results,
    }


@core_mcp.tool()
def update_essay_grading_mode_by_id(
    quiz_id: str,
    grading_mode: str,
    rubric: Optional[List[str]] = None,
    grading_instruction: Optional[str] = None,
    max_score: int = 100,
    strictness: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """quiz_id 서술형 문제의 채점·평가 방식(루브릭/평가기준/채점지침/배점)을 요청대로 변경합니다."""
    dbms, rec, err = _load_quiz_or_error(quiz_id=quiz_id, topic=topic)
    if err or rec is None or dbms is None:
        return err or {"ok": False, "error": "퀴즈를 불러올 수 없습니다."}

    updated_rubric = list(rubric) if rubric is not None else list(rec.get("rubric") or [])
    policy = {
        "grading_mode": str(grading_mode or "rubric").strip(),
        "grading_instruction": str(grading_instruction or "").strip(),
        "max_score": int(max_score),
        "strictness": str(strictness or "standard").strip(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    rec["is_essay"] = True
    rec["grading_policy"] = policy
    if updated_rubric:
        rec["rubric"] = updated_rubric
    if grading_instruction:
        rec["llm_rule"] = grading_instruction

    saved_path = _save_updated_quiz_record(dbms, rec, fallback_topic=topic or rec.get("topic"))
    return {
        "ok": True,
        "quiz_id": str(quiz_id).strip(),
        "grading_policy": policy,
        "rubric": rec.get("rubric") or [],
        "saved_path": saved_path,
    }


if __name__ == "__main__":
    core_mcp.run()