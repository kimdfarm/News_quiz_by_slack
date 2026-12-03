from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from slack_bolt import App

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
from QUIZ.router.quiz_tool_router import (
    QUIZ_TOOL_REGISTRY,
    QUIZ_TYPE_META_BY_QTYPE,
    QUIZ_TYPE_META_BY_TOOL,
    QUIZ_TYPE_TOOLS,
    VALID_QUIZ_TOOLS,
    _QUIZ_TYPE_DEFINITIONS,
)
from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from QUIZ.types import load_all_quiz_types
from slack.quiz_mcp.slack_quiz_ui_kit import (
    build_quiz_slack_blocks,
    extract_quiz_record,
)
from slack.quiz_mcp.delete_ui import (
    build_delete_confirm_blocks,
    expire_active_delete_ui,
    open_delete_confirm_message,
    register_delete_quiz_handlers,
)

from slack.quiz_mcp.Quiz_list import (
    build_quiz_list_select_blocks,
    register_quiz_list_handlers,
)



import re
core_mcp = MCPServer("slack-quiz-mcp")


# (user_id, scope_key) -> 최근 제출 내역 저장
_RECENT_SUBMISSIONS: Dict[tuple[str, str], Dict[str, Any]] = {}

def _resolve_type_badge(qtype: str, is_essay: bool, num_choices: int, num_correct: int) -> str:
    labels = {
        "ox_quiz": "OX 진위 판별형",
        "multi_perspective": "다각도 관점 비교 서술형",
        "fill_in_the_blank": "빈칸 추론형",
        "short_answer": "단답형 주관식",
        "essay": "서술형",
        "multiple_choice": "객관식",
        "csat_passage_set": "수능 지문형 객관식",
    }
    base = labels.get(qtype, qtype)
    if not is_essay and num_choices > 0:
        if num_correct > 1:
            return f"{base} ({num_choices}지선 {num_correct}다형)"
        return f"{base} ({num_choices}지선다)"
    return base

def _submission_scope_key(body: Dict[str, Any]) -> str:
    msg = body.get("message") or {}
    thread_ts = str(msg.get("thread_ts") or msg.get("ts") or "").strip()
    channel_id = str(((body.get("channel") or {}).get("id")) or "").strip()
    return f"{channel_id}:{thread_ts}" if thread_ts else channel_id


def record_quiz_submission(
    *,
    user_id: str,
    scope_key: str,
    quiz_record: Dict[str, Any],
    submission_type: str,
    selected_choices: Optional[List[str]] = None,
    essay_answer: Optional[str] = None,
) -> None:
    if not user_id:
        return
    entry = {
        "user_id": user_id,
        "scope_key": scope_key,
        "quiz_id": quiz_record.get("quiz_id"),
        "topic": quiz_record.get("topic"),
        "title": quiz_record.get("title"),
        "submission_type": submission_type,
        "selected_choices": selected_choices or [],
        "essay_answer": essay_answer or "",
        "quiz_record": quiz_record,
    }
    _RECENT_SUBMISSIONS[(user_id, scope_key)] = entry
    _RECENT_SUBMISSIONS[(user_id, "*")] = entry


def evaluate_recent_submission(
    *,
    user_id: str,
    channel_id: str = "",
    thread_ts: Optional[str] = None,
) -> str:
    candidate_keys = []
    if thread_ts and channel_id:
        candidate_keys.append((user_id, f"{channel_id}:{thread_ts}"))
    if channel_id:
        candidate_keys.append((user_id, channel_id))
    candidate_keys.append((user_id, "*"))

    sub = None
    for k in candidate_keys:
        if k in _RECENT_SUBMISSIONS:
            sub = _RECENT_SUBMISSIONS[k]
            break

    if not sub:
        return "아직 제출하신 퀴즈 답안 기록이 없어요. 먼저 객관식 선지를 선택해 제출하거나 서술형 답안을 제출해 주세요!"

    rec = sub.get("quiz_record") or {}
    questions = rec.get("questions") or []
    first_q = questions[0] if questions and isinstance(questions[0], dict) else {}
    title = rec.get("title") or rec.get("topic") or "퀴즈"
    explanation = str(first_q.get("explanation") or "").strip()

    if sub.get("submission_type") == "essay":
        from QUIZ.engine.engine_essay import grade_essay_submission

        ans_text = str(sub.get("essay_answer") or "").strip()
        graded = grade_essay_submission(
            quiz_record=rec,
            user_answer=ans_text,
            llm_call_fn=_default_llm_call,
        )
        lines = [
            f"📊 *서술형 제출 평가 — {title}*",
            f"• 점수: *{graded.get('score', 0)} / {graded.get('max_score', 100)}점*",
            f"• 총평: {graded.get('summary_feedback', '')}",
        ]
        if graded.get("strengths"):
            lines.append("• 잘한 점: " + " / ".join(str(x) for x in graded["strengths"]))
        if graded.get("improvements"):
            lines.append("• 보완할 점: " + " / ".join(str(x) for x in graded["improvements"]))
        if graded.get("model_answer"):
            lines.append(f"• 모범 답안 요지: {graded['model_answer']}")
        return "\n".join(lines)

    # 객관식 평가
    selected = list(sub.get("selected_choices") or [])
    correct_indices = first_q.get("answer_indices") or []
    correct_answer_text = str(first_q.get("answer") or "").strip()
    choices = list(first_q.get("choices") or [])

    picked_nums: List[int] = []
    for item in selected:
        m = re.search(r"([1-9]|10)", str(item))
        if m:
            picked_nums.append(int(m.group(1)))

    target_nums = [int(x) for x in correct_indices if str(x).isdigit()]
    is_correct = bool(picked_nums) and (sorted(set(picked_nums)) == sorted(set(target_nums)))

    verdict = "✅ 정답입니다!" if is_correct else "❌ 오답입니다."
    lines = [
        f"📊 *객관식 제출 평가 — {title}*",
        f"• 판정: *{verdict}*",
        f"• 제출한 선택: {', '.join(selected) if selected else '(선택 정보 없음)'}",
        f"• 정답: {correct_answer_text or ', '.join(f'{n}번' for n in target_nums)}",
    ]
    if explanation:
        lines.append(f"• 해설: {explanation}")
    elif choices:
        lines.append("• 선지 참고:\n" + "\n".join(str(c) for c in choices))
    return "\n".join(lines)

def _log_stderr(msg: str) -> None:
    """MCP stdio 통신을 방해하지 않도록 stderr로만 로그를 출력합니다."""
    print(msg, file=sys.stderr)


def _create_slack_app() -> Optional[App]:
    """SLACK_BOT_TOKEN이 설정된 경우 Slack Bolt App 인스턴스를 생성합니다."""
    token = (os.getenv("SLACK_BOT_TOKEN") or "").strip()
    if not token:
        return None
    return App(token=token)


slack_app: Optional[App] = _create_slack_app()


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
        timeout=4800,
    )
    resp.raise_for_status()
    return resp.json().get("response")


def get_core_dbms() -> QuizProjectDBMS:
    """퀴즈 저장소 DBMS 인스턴스를 반환합니다."""
    return QuizProjectDBMS()

import math


def _embed_texts_for_quiz_match(texts: List[str]) -> Optional[List[List[float]]]:
    """임베딩 벡터를 생성합니다 (Ollama / SentenceTransformer 순서로 시도)."""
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


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _quiz_record_to_search_text(rec: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in ("title", "topic", "question_type", "passage", "summary"):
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


def find_closest_quiz_by_embedding(
    dbms: QuizProjectDBMS,
    query: str,
    *,
    topic: Optional[str] = None,
    min_similarity: float = 0.25,
) -> Optional[Dict[str, Any]]:
    """질의와 가장 임베딩 유사도가 높은 퀴즈 1개를 반환합니다. 없거나 기준 미달이면 None."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return None

    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    candidates = [r for r in (records or []) if isinstance(r, dict)]
    if not candidates:
        return None

    doc_texts = [_quiz_record_to_search_text(r) for r in candidates]
    vectors = _embed_texts_for_quiz_match([cleaned_query] + doc_texts)

    if vectors and len(vectors) == len(candidates) + 1:
        q_vec = vectors[0]
        doc_vecs = vectors[1:]
        best_score = -1.0
        best_rec: Optional[Dict[str, Any]] = None
        for rec, d_vec in zip(candidates, doc_vecs):
            score = _cosine_similarity(q_vec, d_vec)
            if score > best_score:
                best_score = score
                best_rec = rec
        if best_rec is not None and best_score >= min_similarity:
            return best_rec
        return None

    # 임베딩 모델 호출 불가 시 토큰 매칭 폴백 (일치 토큰 없으면 None)
    tokens = [t.lower() for t in re.findall(r"[가-힣A-Za-z0-9_]+", cleaned_query) if len(t) >= 2]
    if not tokens:
        tokens = [cleaned_query.lower()]
    best_hits = 0
    best_rec = None
    for rec, text in zip(candidates, doc_texts):
        low = text.lower()
        hits = sum(1 for tok in tokens if tok in low)
        if hits > best_hits:
            best_hits = hits
            best_rec = rec
    return best_rec if best_hits > 0 else None

def _find_quiz_record(dbms: QuizProjectDBMS, quiz_id: str, topic: Optional[str] = None) -> Optional[Dict[str, Any]]:
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    for rec in records:
        if isinstance(rec, dict) and str(rec.get("quiz_id")) == str(quiz_id):
            return rec
    return None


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

def find_similar_quizzes_for_delete(
    dbms: QuizProjectDBMS,
    query: str,
    *,
    topic: Optional[str] = None,
    top_k: int = 5,
    min_similarity: float = 0.22,
) -> List[Dict[str, Any]]:
    """질의와 임베딩 유사도가 높은 상위 N개 퀴즈를 반환합니다."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    candidates = [r for r in (records or []) if isinstance(r, dict)]
    if not candidates:
        return []

    doc_texts = [_quiz_record_to_search_text(r) for r in candidates]
    vectors = _embed_texts_for_quiz_match([cleaned_query] + doc_texts)

    if vectors and len(vectors) == len(candidates) + 1:
        q_vec = vectors[0]
        doc_vecs = vectors[1:]
        scored: List[tuple[float, Dict[str, Any]]] = []
        for rec, d_vec in zip(candidates, doc_vecs):
            score = _cosine_similarity(q_vec, d_vec)
            if score >= min_similarity:
                copied = dict(rec)
                copied["_similarity"] = score
                scored.append((score, copied))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[: max(1, int(top_k))]]

    # 임베딩 모델 호출 불가 시 키워드/토큰 매칭 폴백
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


# --- _QUIZ_TYPE_DEFINITIONS 기반 유형별 생성 MCP 도구 ---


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
    q_meta = QUIZ_TYPE_META_BY_QTYPE.get(question_type or "") or {}
    return _run_quiz_generation(
        user_text=user_text,
        question_type=question_type,
        default_limit=int(q_meta.get("default_limit") or 4),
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
    source_quiz = _find_quiz_record(dbms, quiz_id=quiz_id, topic=topic)
    if not source_quiz:
        return {"aborted": True, "error": f"quiz_id='{quiz_id}' 를 찾을 수 없습니다."}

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


# --- RAG & 조회/관리 MCP 도구 ---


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
    limit: Optional[int] = 10,
) -> Dict[str, Any]:
    """저장된 퀴즈 목록을 조회합니다."""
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
    """quiz_id로 조회하거나, 검색어(~~ 찾아줘)로 임베딩 가장 유사한 퀴즈 1개를 조회합니다."""
    dbms = get_core_dbms()
    raw_id = str(quiz_id or "").strip()
    search_q = str(query or "").strip()

    # quiz_id 자리에 '반도체 퀴즈 찾아줘' 같은 자연어 검색 문장이 들어온 경우 분리
    if raw_id and not search_q and ("찾아줘" in raw_id or "검색" in raw_id or " " in raw_id):
        if _find_quiz_record(dbms, quiz_id=raw_id, topic=topic) is None:
            search_q = raw_id
            raw_id = ""

    if raw_id:
        rec = _find_quiz_record(dbms, quiz_id=raw_id, topic=topic)
        if not rec:
            return {"found": False, "query": raw_id, "message": "해당 퀴즈를 찾을 수 없습니다."}
        return {"found": True, "quiz_record": rec}

    target_query = search_q or str(topic or "").strip()
    if not target_query:
        return {"found": False, "query": "", "message": "찾으려는 퀴즈 주제나 키워드를 입력해 주세요."}

    matched = find_closest_quiz_by_embedding(dbms, target_query, topic=topic)
    if not matched:
        return {
            "found": False,
            "query": target_query,
            "message": f"'{target_query}'와 관련된 저장된 퀴즈가 없습니다.",
        }
    return {"found": True, "matched_by": "embedding", "query": target_query, "quiz_record": matched}

@core_mcp.tool()
def list_quiz_types() -> Dict[str, Any]:
    """등록된 퀴즈 유형 정의 및 플러그인 목록을 반환합니다."""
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


# --- MCP Tool Registry 매핑 (slack_llm_bot에서 tool별 추출/호출용) ---
def get_mcp_quiz_tool(tool_name: str) -> Optional[Any]:
    """tool 이름으로 등록된 MCP 퀴즈 함수를 추출합니다."""
    fn = MCP_QUIZ_TOOL_FUNCS.get(tool_name)
    if fn is None:
        return None
    return getattr(fn, "fn", fn)


def invoke_mcp_quiz_tool(tool_name: str, args: Dict[str, Any], user_text: str = "") -> Dict[str, Any]:
    fn = get_mcp_quiz_tool(tool_name)
    if fn is None:
        return {"ok": False, "error": f"지원하지 않는 퀴즈 도구입니다: {tool_name}"}

    call_args = dict(args or {})
    call_args.pop("tool", None)  # 'tool' 키 제거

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

    # 함수 시그니처에 없는 예상치 못한 인자 자동 필터링
    sig = inspect.signature(fn)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not accepts_kwargs:
        allowed_keys = set(sig.parameters.keys())
        call_args = {k: v for k, v in call_args.items() if k in allowed_keys}

    try:
        result = fn(**call_args)
        if isinstance(result, dict):
            return {"ok": True, "tool": tool_name, "result": result}
        return {"ok": True, "tool": tool_name, "result": {"data": result}}
    except Exception as exc:
        _log_stderr(f"[SLACK_QUIZ_MCP_ERR] tool={tool_name}: {exc}")
        return {"ok": False, "tool": tool_name, "error": str(exc)}


def format_quiz_mcp_response_for_slack(
    tool_name: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """MCP 도구 실행 결과를 Slack 메시지(text + blocks)로 변환합니다."""
    if not payload.get("ok"):
        txt = f"⚠️ 퀴즈 도구(`{tool_name}`) 실행 중 오류가 발생했습니다: {payload.get('error')}"
        return {"text": txt, "blocks": None}

    res = payload.get("result") or {}
    if isinstance(res, dict) and res.get("aborted"):
        txt = f"⚠️ 퀴즈 처리가 중단되었습니다: {res.get('error') or '조건 불충족'}"
        return {"text": txt, "blocks": None}

    if tool_name == "list_quizzes":
        quizzes = res.get("quizzes") or []
        return build_quiz_list_select_blocks(
            quizzes,
            page=0,
            topic_filter=res.get("topic"),
        )

    if tool_name == "query_quizzes":
        quizzes = res.get("quizzes") or []
        return {"text": f"🔎 *퀴즈 검색 결과*: {len(quizzes)}건 조회됨", "blocks": None}

    if tool_name == "get_quiz_detail":
        if not res.get("found"):
            q_label = res.get("query") or "요청하신 조건"
            return {
                "text": f"❌ `{q_label}`에 해당하는 퀴즈가 없습니다.",
                "blocks": None,
            }
        rec = res.get("quiz_record") or {}
        return build_quiz_slack_blocks(rec, tool_name=tool_name)

    if tool_name == "delete_quiz":
        if isinstance(res, dict) and res.get("needs_confirmation"):
            return build_delete_confirm_blocks(
                res.get("candidates") or [],
                query_text=res.get("query"),
            )
        return {
            "text": f"🗑️ 퀴즈 삭제 결과: `{json.dumps(res, ensure_ascii=False)}`",
            "blocks": None,
        }

    if tool_name == "export_quiz_bundle":
        return {"text": f"📦 문제집 번들 내보내기 완료: `{res.get('path')}` ({res.get('count', 0)}건)", "blocks": None}

    if tool_name in ("search_rag", "sync_rag_index", "index_external_documents"):
        return {"text": f"🧠 RAG 작업(`{tool_name}`) 완료: `{json.dumps(res, ensure_ascii=False)[:800]}`", "blocks": None}

    

    quiz_rec = extract_quiz_record(payload)
    saved_path = res.get("saved_path") if isinstance(res, dict) else None
    ls_project = res.get("ls_project") if isinstance(res, dict) else None
    return build_quiz_slack_blocks(
        quiz_rec,
        tool_name=tool_name,
        saved_path=saved_path,
        ls_project=ls_project,
    )


# --- Slack Bolt 핸들러 등록 ---


def _load_quiz_from_action_value(raw_value: Optional[str]) -> Dict[str, Any]:
    if not raw_value:
        return {}
    try:
        meta = json.loads(raw_value)
    except Exception:
        return {}
    if not isinstance(meta, dict):
        return {}

    saved_path = str(meta.get("saved_path") or "").strip()
    quiz_id = str(meta.get("quiz_id") or "").strip()
    topic = str(meta.get("topic") or "").strip()

    if saved_path:
        p = Path(saved_path)
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for rec in reversed(data.get("records") or []):
                    if isinstance(rec, dict) and str(rec.get("quiz_id")) == quiz_id:
                        return rec
            except Exception:
                pass

    dbms = get_core_dbms()
    return _find_quiz_record(dbms, quiz_id=quiz_id, topic=topic or None) or {}


def register_slack_quiz_handlers(bolt_app: App) -> None:
    register_quiz_list_handlers(
        bolt_app,
        get_dbms_fn=get_core_dbms,
        invoke_tool_fn=invoke_mcp_quiz_tool,
        format_response_fn=format_quiz_mcp_response_for_slack,
    )
    register_delete_quiz_handlers(
        bolt_app,
        get_dbms_fn=get_core_dbms,
        invoke_tool_fn=lambda t_name, t_args: invoke_mcp_quiz_tool(
            t_name,
            {**dict(t_args or {}), "confirmed": True},
        ),
    )

    @bolt_app.action("quiz_choice_select")
    def _on_choice_select(ack, body):
        ack()
        user_id = ((body.get("user") or {}).get("id")) or ""
        scope_key = _submission_scope_key(body)
        action = (body.get("actions") or [{}])[0]
        selected_val = (
            ((action.get("selected_option") or {}).get("value"))
            or ((action.get("selected_option") or {}).get("text") or {}).get("text")
            or action.get("value")
            or ""
        )
        raw_meta = action.get("value")
        rec = _load_quiz_from_action_value(raw_meta)
        prev = _RECENT_SUBMISSIONS.get((user_id, scope_key)) or {}
        choices_list = list(prev.get("selected_choices") or [])
        if selected_val and selected_val not in choices_list:
            choices_list.append(str(selected_val))
        record_quiz_submission(
            user_id=user_id,
            scope_key=scope_key,
            quiz_record=rec or prev.get("quiz_record") or {},
            submission_type="choice",
            selected_choices=choices_list,
        )

    @bolt_app.action("quiz_choice_submit")
    def _on_choice_submit(ack, body, client):
        ack()
        user_id = ((body.get("user") or {}).get("id")) or ""
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        scope_key = _submission_scope_key(body)
        action = (body.get("actions") or [{}])[0]
        rec = _load_quiz_from_action_value(action.get("value"))
        prev = _RECENT_SUBMISSIONS.get((user_id, scope_key)) or _RECENT_SUBMISSIONS.get((user_id, "*")) or {}
        selected_choices = list(prev.get("selected_choices") or [])
        if not selected_choices and action.get("value"):
            try:
                meta = json.loads(action["value"])
                if isinstance(meta, dict) and meta.get("selected_choice"):
                    selected_choices = [str(meta["selected_choice"])]
            except Exception:
                pass
        record_quiz_submission(
            user_id=user_id,
            scope_key=scope_key,
            quiz_record=rec or prev.get("quiz_record") or {},
            submission_type="choice",
            selected_choices=selected_choices,
        )
        if channel_id:
            msg = ((body.get("message") or {}).get("ts"))
            client.chat_postMessage(
                channel=channel_id,
                thread_ts=msg,
                text="✅ 객관식 답안이 제출되었습니다. `@봇 제출한거 평가해줘`로 채점을 요청해 보세요!",
            )

    @bolt_app.action("quiz_essay_modal_open")
    def _on_essay_modal_open(ack, body, client):
        ack()
        trigger_id = body.get("trigger_id")
        if not trigger_id:
            return
        client.views_open(
            trigger_id=trigger_id,
            view={
                "type": "modal",
                "callback_id": "quiz_essay_modal_submit",
                "title": {"type": "plain_text", "text": "서술형 답안 제출"},
                "submit": {"type": "plain_text", "text": "제출"},
                "close": {"type": "plain_text", "text": "취소"},
                "blocks": [
                    {
                        "type": "input",
                        "block_id": "essay_answer_block",
                        "label": {"type": "plain_text", "text": "답안을 작성해 주세요"},
                        "element": {
                            "type": "plain_text_input",
                            "action_id": "essay_answer_input",
                            "multiline": True,
                        },
                    }
                ],
            },
        )

    @bolt_app.view("quiz_essay_modal_submit")
    def _on_essay_modal_submit(ack, body, client):
        ack()
        values = ((body.get("view") or {}).get("state") or {}).get("values") or {}
        answer = (
            ((values.get("essay_answer_block") or {}).get("essay_answer_input") or {}).get("value")
            or ""
        ).strip()
        user_id = ((body.get("user") or {}).get("id")) or ""
        if user_id:
            try:
                client.chat_postMessage(
                    channel=user_id,
                    text=f"📝 서술형 답안이 접수되었습니다.\n> {answer[:500] or '(빈 답안)'}",
                )
            except Exception as exc:
                _log_stderr(f"[QUIZ_ESSAY_SUBMIT_ERR]: {exc}")


@core_mcp.tool()
def evaluate_submitted_quiz(
    user_id: Optional[str] = None,
    channel_id: Optional[str] = None,
    thread_ts: Optional[str] = None,
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """사용자가 제출한 퀴즈 답안(객관식 선택 또는 서술형 모달 답안)을 채점하고 피드백을 반환합니다.

    '제출한 거 평가해줘', '제출한 답안 채점해줘', '내 답안 피드백 줘'처럼
    이미 제출된 퀴즈 답안의 정오 판정, 점수, 해설, 루브릭 평가를 요청할 때 사용하세요.
    """
    feedback_text = evaluate_recent_submission(
        user_id=user_id or "",
        channel_id=channel_id or "",
        thread_ts=thread_ts,
        quiz_id=quiz_id,
        topic=topic,
    )
    return {
        "evaluated": True,
        "feedback_text": feedback_text,
    }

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
    """조회 선택 UI(최대 4개) 또는 dict로 고른 데이터만 사용해 커스텀 퀴즈를 생성합니다."""
    from slack.quiz_mcp.search_making_quiz import run_custom_selected_quiz

    return run_custom_selected_quiz(
        channel_id=channel_id,
        user_text=user_text,
        llm_call_fn=_default_llm_call,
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


# --- MCP Tool Registry 매핑 (slack_llm_bot에서 tool별 추출/호출용) ---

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
}


if slack_app is not None:
    register_slack_quiz_handlers(slack_app)


if __name__ == "__main__":
    # MCP 서버 모드로 실행합니다 (stdio / streamable-http 등 MCPServer 기본 실행).
    core_mcp.run()