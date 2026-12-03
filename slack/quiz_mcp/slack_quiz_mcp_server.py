from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from slack_bolt import App
from QUIZ.storage.quiz_grader import grade_quiz_submission, review_quiz_rebuttal ,_extract_json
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


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_project_data_dir() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "PROJECT",
        here.parents[1] / "PROJECT",
        here.parents[0] / "PROJECT",
        Path.cwd() / "PROJECT",
    ]
    for cand in candidates:
        if (cand / "_index.json").is_file() or (cand / "quizzes").is_dir():
            return cand
    return candidates[0]


def get_core_dbms() -> QuizProjectDBMS:
    """퀴즈 저장소 DBMS 인스턴스를 실제 PROJECT 디렉터리 기준으로 반환합니다."""
    return QuizProjectDBMS(base_dir=str(_resolve_project_data_dir()))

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

from datetime import datetime, timezone
import uuid
from QUIZ.engine.engine_essay import grade_essay_submission
from QUIZ.storage.quiz_grader import grade_quiz_submission, review_quiz_rebuttal
from QUIZ.storage.quiz_postprocess import extract_urls_from_record


_QUIZ_ID_PATTERN = re.compile(r"\b(quiz_[A-Za-z0-9_-]+)\b")


def _extract_quiz_id_from_text(text: Optional[str]) -> str:
    m = _QUIZ_ID_PATTERN.search(str(text or ""))
    return m.group(1) if m else ""


def _resolve_thread_quiz_context(
    *,
    thread_ts: Optional[str] = None,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """
    'quiz_id가 있는 스레드 답변' 문맥인지 검증합니다.
    thread_ts가 없거나 quiz_id를 확정할 수 없으면 allowed=False를 반환합니다.
    """
    ts = str(thread_ts or "").strip()
    if not ts:
        return {
            "allowed": False,
            "error": "스레드(thread_ts)가 없는 메인 답변에서는 스레드 전용 quiz_id 도구를 실행할 수 없습니다.",
        }

    dbms = get_core_dbms()
    qid = str(quiz_id or "").strip()

    # 1) 스레드 인덱스(dbms.get_by_thread)에서 quiz_id 조회
    if not qid:
        existing_ts = []
        try:
            if os.path.exists(dbms.index_path):
                existing_ts = list((dbms._read_json(dbms.index_path).get("threads") or {}).keys())[-5:]
        except Exception:
            pass
        _log_stderr(
            f"[THREAD_CTX_MISS] ts={ts} channel={channel_id} "
            f"base_dir={dbms.base_dir} recent_thread_keys={existing_ts}"
        )
        return {
            "allowed": False,
            "thread_ts": ts,
            "error": f"스레드('{ts}')에 연결된 quiz_id가 없어 스레드 전용 도구를 실행하지 않습니다.",
        }

    # 2) _index.json의 threads 매핑 직접 확인
    if not qid and os.path.exists(dbms.index_path):
        try:
            idx_data = dbms._read_json(dbms.index_path)
            t_meta = (idx_data.get("threads") or {}).get(ts)
            if isinstance(t_meta, dict):
                qid = str(t_meta.get("quiz_id") or "").strip()
        except Exception:
            pass

    # 3) 부모/스레드 메시지 텍스트에 명시된 quiz_id 추출
    if not qid:
        qid = _extract_quiz_id_from_text(parent_message_text)

    # 4) 부모 메시지 본문/제목으로 저장된 퀴즈 역매칭
    if not qid and parent_message_text and os.path.exists(dbms.index_path):
        try:
            idx_data = dbms._read_json(dbms.index_path)
            threads_map = idx_data.get("threads") or {}
            candidate_ts_list = [ts] + re.findall(r"\b(\d{10}\.\d{6})\b", str(parent_message_text))
            for cand_ts in candidate_ts_list:
                t_meta = threads_map.get(str(cand_ts).strip())
                if isinstance(t_meta, dict) and t_meta.get("quiz_id"):
                    qid = str(t_meta["quiz_id"]).strip()
                    break
        except Exception:
            pass

    if not qid:
        return {
            "allowed": False,
            "thread_ts": ts,
            "error": f"스레드('{ts}')에 연결된 quiz_id가 없어 스레드 전용 도구를 실행하지 않습니다.",
        }

    rec = _find_quiz_record(dbms, quiz_id=qid, topic=None) or _find_quiz_record(dbms, quiz_id=qid, topic=topic)
    if not rec:
        return {
            "allowed": False,
            "thread_ts": ts,
            "quiz_id": qid,
            "error": f"스레드 quiz_id='{qid}'에 해당하는 퀴즈 레코드를 찾을 수 없습니다.",
        }

    # 스레드와 quiz_id 매핑을 인덱스에 보장
    resolved_topic = str(rec.get("topic") or topic or "general")
    try:
        dbms.save_quiz(
            topic=resolved_topic,
            quiz_record=rec,
            thread_ts=ts,
            channel_id=channel_id,
        )
    except Exception:
        pass

    return {
        "allowed": True,
        "dbms": dbms,
        "quiz_id": qid,
        "thread_ts": ts,
        "channel_id": str(channel_id or "").strip(),
        "quiz_record": dict(rec),
    }

def _thread_submission_file_path(dbms: QuizProjectDBMS, quiz_id: str) -> str:
    safe_qid = re.sub(r'[\\/*?:"<>|]+', "_", str(quiz_id or "").strip()) or "unknown_quiz"
    sub_dir = os.path.join(dbms.base_dir, "submissions")
    os.makedirs(sub_dir, exist_ok=True)
    return os.path.join(sub_dir, f"{safe_qid}.json")


def _read_thread_submissions_doc(dbms: QuizProjectDBMS, quiz_id: str) -> Dict[str, Any]:
    fp = _thread_submission_file_path(dbms, quiz_id)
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


def _write_thread_submissions_doc(dbms: QuizProjectDBMS, quiz_id: str, doc: Dict[str, Any]) -> str:
    fp = _thread_submission_file_path(dbms, quiz_id)
    doc["quiz_id"] = str(quiz_id).strip()
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    dbms._atomic_write(fp, doc)
    return fp


def _grade_thread_single_answer(
    *,
    dbms: QuizProjectDBMS,
    rec: Dict[str, Any],
    user_id: str,
    user_answer: str,
    selected_indices: Optional[List[int]] = None,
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
            dbms=dbms,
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


def post_thread_quiz_id_reply(
    *,
    client: Any,
    channel_id: str,
    thread_ts: str,
    text: str,
    blocks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """반드시 스레드(thread_ts) 답변으로만 Slack 메시지를 전송합니다."""
    if not channel_id or not thread_ts:
        return {"ok": False, "error": "thread_ts가 없어 스레드 답변을 전송할 수 없습니다."}
    kwargs: Dict[str, Any] = {
        "channel": channel_id,
        "thread_ts": thread_ts,
        "text": text,
    }
    if blocks:
        kwargs["blocks"] = blocks
    resp = client.chat_postMessage(**kwargs)
    if isinstance(resp, dict):
        slack_payload: Any = resp
    elif hasattr(resp, "data") and isinstance(resp.data, dict):
        slack_payload = resp.data
    elif hasattr(resp, "data"):
        slack_payload = resp.data
    else:
        slack_payload = str(resp)
    return {"ok": True, "slack_response": slack_payload}

@core_mcp.tool()
def thread_rewrite_quiz(
    thread_ts: str,
    instruction: str,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    target_format: Optional[str] = None,
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """[스레드 전용] quiz_id가 있는 스레드 답변에서만 해당 문제를 재작성합니다."""
    ctx = _resolve_thread_quiz_context(
        thread_ts=thread_ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
        topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    source_quiz: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]
    mode = normalize_storage_mode(source_quiz.get("storage_mode") or "sqlite")

    regen = regenerate_quiz_from_record(
        source_quiz=source_quiz,
        user_text=instruction,
        llm_call_fn=_default_llm_call,
        dbms=dbms,
        target_format=target_format or question_type,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
    )
    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "result": regen,
    }


@core_mcp.tool()
def thread_feedback_quiz(
    thread_ts: str,
    rebuttal_text: Optional[str] = None,
    focus: Optional[str] = None,
    user_id: str = "learner",
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """[스레드 전용] quiz_id가 있는 스레드 답변에서 피드백을 제공하고 반박 시 논리적으로 반박합니다."""
    ctx = _resolve_thread_quiz_context(
        thread_ts=thread_ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
        topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]
    argument = str(rebuttal_text or focus or "").strip()

    rebuttal_res = None
    if argument:
        rebuttal_res = review_quiz_rebuttal(
            quiz_record=rec,
            user_message=argument,
            user_id=user_id,
            llm_call_fn=_default_llm_call,
            dbms=dbms,
        )

    evidence = {
        "quiz_id": qid,
        "title": rec.get("title"),
        "passage": rec.get("passage") or "",
        "questions": rec.get("questions") or [],
        "rubric": rec.get("rubric") or [],
        "source_urls": extract_urls_from_record(rec),
    }
    prompt = (
        "당신은 논증 검증관이자 출제 피드백 전문가입니다. 반드시 한국어 JSON만 출력하세요.\n"
        "사용자 반박/의견이 있으면 문제 근거와 대조하여 근거 대조 → 논리적 반박 → 결론 순으로 논리적으로 반박하세요.\n\n"
        f"[반박/요청]\n{argument or '문항 피드백'}\n\n"
        f"[문제 근거]\n{json.dumps(evidence, ensure_ascii=False, default=str)[:3400]}\n\n"
        '출력 형식: {"rebuttal_verdict": "...", "logical_rebuttal": "...", "summary": "...", "feedback_points": []}'
    )
    raw = _default_llm_call(prompt, 1600) or ""
    parsed = _extract_json(raw) if "_extract_json" in globals() else None
    if not parsed:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {"logical_rebuttal": (rebuttal_res or {}).get("raw_reply") or raw.strip()}

    fb_list = list(rec.get("item_feedbacks") or [])
    fb_list.append({
        "feedback_id": f"fb_{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thread_ts": thread_ts,
        "user_id": user_id,
        "rebuttal_text": argument,
        "feedback": parsed,
    })
    rec["item_feedbacks"] = fb_list[-30:]
    dbms.save_quiz(topic=str(rec.get("topic") or "general"), quiz_record=rec, thread_ts=thread_ts, channel_id=channel_id)

    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "rebuttal_review": rebuttal_res,
        "feedback": parsed,
    }


@core_mcp.tool()
def thread_critique_quiz(
    thread_ts: str,
    critique_angle: Optional[str] = None,
    user_id: str = "learner",
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """[스레드 전용] quiz_id가 있는 스레드 답변에서 해당 문제를 비평합니다."""
    ctx = _resolve_thread_quiz_context(
        thread_ts=thread_ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
        topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]
    msg = critique_angle or "이 문제의 논리 구조, 지문 정합성, 선택지/정답, 해설의 허점을 비평해 주세요."
    crit = review_quiz_rebuttal(
        quiz_record=rec,
        user_message=msg,
        user_id=user_id,
        llm_call_fn=_default_llm_call,
        dbms=dbms,
    )
    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "critique": crit,
    }


@core_mcp.tool()
def thread_set_grading_mode(
    thread_ts: str,
    grading_mode: str = "auto",
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """[스레드 전용] quiz_id 스레드의 채점 모드를 'auto'(즉시 채점) 또는 'batch'(한꺼번에 채점)로 설정합니다."""
    mode = str(grading_mode or "auto").strip().lower()
    if mode not in ("auto", "batch"):
        return {"ok": False, "thread_only": True, "error": "grading_mode는 'auto' 또는 'batch'여야 합니다."}

    ctx = _resolve_thread_quiz_context(
        thread_ts=thread_ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
        topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    sub_doc = _read_thread_submissions_doc(dbms, qid)
    sub_doc["grading_mode"] = mode
    sub_file = _write_thread_submissions_doc(dbms, qid, sub_doc)

    rec["submission_grading_mode"] = mode
    dbms.save_quiz(topic=str(rec.get("topic") or "general"), quiz_record=rec, thread_ts=thread_ts, channel_id=channel_id)

    pending_cnt = sum(1 for m in (sub_doc.get("messages") or []) if not m.get("graded"))
    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "grading_mode": mode,
        "pending_ungraded_count": pending_cnt,
        "submissions_file": sub_file,
    }


@core_mcp.tool()
def thread_submit_answer_message(
    thread_ts: str,
    user_id: str,
    user_answer: str = "",
    selected_indices: Optional[List[int]] = None,
    message_text: Optional[str] = None,
    grading_mode: Optional[str] = None,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """[스레드 전용] quiz_id 전용 JSON 파일에 스레드 답안 메시지를 저장하고, 'auto'면 즉시 채점하며 'batch'면 누적합니다."""
    ctx = _resolve_thread_quiz_context(
        thread_ts=thread_ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
        topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    sub_doc = _read_thread_submissions_doc(dbms, qid)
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
        "thread_ts": thread_ts,
        "channel_id": str(channel_id or "").strip(),
        "user_id": str(user_id or "anonymous").strip(),
        "user_answer": ans_clean,
        "selected_indices": sel_clean,
        "message_text": msg_clean,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "graded": False,
        "evaluation": None,
    }

    immediate_eval = None
    if effective_mode == "auto" and (ans_clean or sel_clean):
        immediate_eval = _grade_thread_single_answer(
            dbms=dbms,
            rec=rec,
            user_id=msg_entry["user_id"],
            user_answer=ans_clean or msg_clean,
            selected_indices=sel_clean or None,
        )
        msg_entry["graded"] = True
        msg_entry["graded_at"] = datetime.now(timezone.utc).isoformat()
        msg_entry["evaluation"] = immediate_eval

    messages = list(sub_doc.get("messages") or [])
    messages.append(msg_entry)
    sub_doc["messages"] = messages
    sub_file = _write_thread_submissions_doc(dbms, qid, sub_doc)

    pending_cnt = sum(1 for m in messages if not m.get("graded"))
    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "grading_mode": effective_mode,
        "graded_immediately": bool(immediate_eval),
        "pending_ungraded_count": pending_cnt,
        "message_entry": msg_entry,
        "evaluation": immediate_eval,
        "submissions_file": sub_file,
    }


@core_mcp.tool()
def thread_grade_pending_submissions(
    thread_ts: str,
    include_already_graded: bool = False,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """[스레드 전용] 채점 요청 시 해당 quiz_id 스레드의 채점 이전 답안들을 한꺼번에 모두 채점합니다."""
    ctx = _resolve_thread_quiz_context(
        thread_ts=thread_ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
        topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    sub_doc = _read_thread_submissions_doc(dbms, qid)
    messages = list(sub_doc.get("messages") or [])
    targets = [
        m for m in messages
        if isinstance(m, dict) and (include_already_graded or not bool(m.get("graded")))
    ]
    if not targets:
        return {
            "ok": True,
            "thread_only": True,
            "quiz_id": qid,
            "thread_ts": thread_ts,
            "graded_count": 0,
            "results": [],
            "message": "채점할 미채점 스레드 답안이 없습니다.",
            "submissions_file": _thread_submission_file_path(dbms, qid),
        }

    now_iso = datetime.now(timezone.utc).isoformat()
    graded_results: List[Dict[str, Any]] = []
    for m in targets:
        ans_text = str(m.get("user_answer") or m.get("message_text") or "").strip()
        sel_idx = list(m.get("selected_indices") or [])
        uid = str(m.get("user_id") or "learner")
        ev = _grade_thread_single_answer(
            dbms=dbms,
            rec=rec,
            user_id=uid,
            user_answer=ans_text,
            selected_indices=sel_idx or None,
        )
        m["graded"] = True
        m["graded_at"] = now_iso
        m["evaluation"] = ev
        graded_results.append({
            "message_id": m.get("message_id"),
            "user_id": uid,
            "user_answer": ans_text,
            "evaluation": ev,
        })

    sub_doc["messages"] = messages
    sub_file = _write_thread_submissions_doc(dbms, qid, sub_doc)
    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "graded_count": len(graded_results),
        "results": graded_results,
        "submissions_file": sub_file,
    }


@core_mcp.tool()
def thread_update_essay_grading_mode(
    thread_ts: str,
    grading_mode: str,
    rubric: Optional[List[str]] = None,
    grading_instruction: Optional[str] = None,
    max_score: int = 100,
    strictness: Optional[str] = None,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    """[스레드 전용] quiz_id가 있는 스레드 답변에서 서술형 채점·평가 방식을 요청대로 변경합니다."""
    ctx = _resolve_thread_quiz_context(
        thread_ts=thread_ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
        topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    policy = {
        "grading_mode": str(grading_mode or "rubric").strip(),
        "grading_instruction": str(grading_instruction or "").strip(),
        "max_score": int(max_score),
        "strictness": str(strictness or "standard").strip(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    rec["is_essay"] = True
    rec["grading_policy"] = policy
    if rubric is not None:
        rec["rubric"] = list(rubric)
    if grading_instruction:
        rec["llm_rule"] = grading_instruction

    saved_path = dbms.save_quiz(
        topic=str(rec.get("topic") or "general"),
        quiz_record=rec,
        thread_ts=thread_ts,
        channel_id=channel_id,
    )
    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "grading_policy": policy,
        "rubric": rec.get("rubric") or [],
        "saved_path": saved_path,
    }


@core_mcp.tool()
def grade_pending_submissions_by_id(
    quiz_id: Optional[str] = None,
    user_id: Optional[str] = None,
    channel_id: Optional[str] = None,
    thread_ts: Optional[str] = None,
    include_already_graded: bool = False,
    user_text: Optional[str] = None,
) -> Dict[str, Any]:
    """미채점 답안들을 채점하고 결과를 반환합니다."""
    dbms = get_core_dbms()
    qid = str(quiz_id or _extract_quiz_id_from_text(user_text) or "").strip()

    # 스레드에 연결된 quiz_id가 있으면 우선 활용
    if not qid and thread_ts:
        thread_rec = dbms.get_by_thread(str(thread_ts).strip())
        if isinstance(thread_rec, dict):
            qid = str(thread_rec.get("quiz_id") or "").strip()

    if qid:
        rec = _find_quiz_record(dbms, quiz_id=qid)
        if not rec:
            return {"ok": False, "error": f"quiz_id='{qid}'에 해당하는 퀴즈를 찾을 수 없습니다."}

        sub_doc = _read_thread_submissions_doc(dbms, qid)
        messages = list(sub_doc.get("messages") or [])
        targets = [
            m for m in messages
            if isinstance(m, dict) and (include_already_graded or not bool(m.get("graded")))
        ]

        if not targets:
            # JSON messages에 아직 없지만 _RECENT_SUBMISSIONS에 해당 quiz_id 답안이 있는 경우 보완
            recent = _RECENT_SUBMISSIONS.get((user_id or "", "*"))
            if recent and str(recent.get("quiz_id") or "") == qid:
                ans_text = str(recent.get("essay_answer") or ", ".join(recent.get("selected_choices") or [])).strip()
                if ans_text:
                    ev = _grade_thread_single_answer(
                        dbms=dbms,
                        rec=rec,
                        user_id=str(user_id or recent.get("user_id") or "learner"),
                        user_answer=ans_text,
                    )
                    msg_entry = {
                        "message_id": f"msg_{uuid.uuid4().hex[:8]}",
                        "quiz_id": qid,
                        "thread_ts": str(thread_ts or ""),
                        "channel_id": str(channel_id or ""),
                        "user_id": str(user_id or recent.get("user_id") or "learner"),
                        "user_answer": ans_text,
                        "submitted_at": datetime.now(timezone.utc).isoformat(),
                        "graded": True,
                        "graded_at": datetime.now(timezone.utc).isoformat(),
                        "evaluation": ev,
                    }
                    messages.append(msg_entry)
                    sub_doc["messages"] = messages
                    _write_thread_submissions_doc(dbms, qid, sub_doc)
                    return {
                        "ok": True,
                        "quiz_id": qid,
                        "graded_count": 1,
                        "results": [{"user_id": msg_entry["user_id"], "user_answer": ans_text, "evaluation": ev}],
                    }

            return {
                "ok": True,
                "quiz_id": qid,
                "graded_count": 0,
                "results": [],
                "message": f"`{qid}`에 채점할 미제출/미채점 답안이 없습니다.",
            }

        now_iso = datetime.now(timezone.utc).isoformat()
        graded_results: List[Dict[str, Any]] = []
        for m in targets:
            ans_text = str(m.get("user_answer") or m.get("message_text") or "").strip()
            sel_idx = list(m.get("selected_indices") or [])
            uid = str(m.get("user_id") or "learner")
            ev = _grade_thread_single_answer(
                dbms=dbms,
                rec=rec,
                user_id=uid,
                user_answer=ans_text,
                selected_indices=sel_idx or None,
            )
            m["graded"] = True
            m["graded_at"] = now_iso
            m["evaluation"] = ev
            graded_results.append({
                "message_id": m.get("message_id"),
                "user_id": uid,
                "user_answer": ans_text,
                "evaluation": ev,
            })

        sub_doc["messages"] = messages
        _write_thread_submissions_doc(dbms, qid, sub_doc)
        return {
            "ok": True,
            "quiz_id": qid,
            "graded_count": len(graded_results),
            "results": graded_results,
        }

    # quiz_id 없이 호출된 경우 최근 제출 기록 채점
    feedback_text = evaluate_recent_submission(
        user_id=user_id or "",
        channel_id=channel_id or "",
        thread_ts=thread_ts,
    )
    return {
        "ok": True,
        "graded_count": 1,
        "feedback_text": feedback_text,
    }










# 스레드 전용 도구 레지스트리 (메인 MCP_QUIZ_TOOL_FUNCS와 독립 분리)
THREAD_QUIZ_ID_TOOL_FUNCS: Dict[str, Any] = {
    "thread_rewrite_quiz": thread_rewrite_quiz,
    "thread_feedback_quiz": thread_feedback_quiz,
    "thread_critique_quiz": thread_critique_quiz,
    "thread_set_grading_mode": thread_set_grading_mode,
    "thread_submit_answer_message": thread_submit_answer_message,
    "thread_grade_pending_submissions": thread_grade_pending_submissions,
    "thread_update_essay_grading_mode": thread_update_essay_grading_mode,
    "evaluate_submitted_quiz": evaluate_submitted_quiz,
    "grade_pending_submissions_by_id": grade_pending_submissions_by_id,
}


def invoke_thread_quiz_id_tool(
    tool_name: str,
    args: Dict[str, Any],
    *,
    thread_ts: Optional[str] = None,
    channel_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
) -> Dict[str, Any]:
    """quiz_id가 있는 스레드 답변 문맥에서만 THREAD_QUIZ_ID_TOOL_FUNCS를 실행합니다."""
    if not str(thread_ts or "").strip():
        return {
            "ok": False,
            "thread_only": True,
            "error": "thread_ts가 없어 메인 답변에서는 실행되지 않습니다.",
        }
    wrapped = THREAD_QUIZ_ID_TOOL_FUNCS.get(tool_name)
    if wrapped is None:
        return {
            "ok": False,
            "thread_only": True,
            "error": f"스레드 전용 도구가 아닙니다: {tool_name}",
        }

    fn = getattr(wrapped, "fn", wrapped)
    call_args = dict(args or {})
    call_args.setdefault("thread_ts", thread_ts)
    if channel_id:
        call_args.setdefault("channel_id", channel_id)
    if parent_message_text:
        call_args.setdefault("parent_message_text", parent_message_text)

    sig = inspect.signature(fn)
    allowed = set(sig.parameters.keys())
    filtered = {k: v for k, v in call_args.items() if k in allowed}
    try:
        res = fn(**filtered)
        return {"ok": True, "tool": tool_name, "result": res} if isinstance(res, dict) else {"ok": True, "tool": tool_name, "result": {"data": res}}
    except Exception as exc:
        _log_stderr(f"[THREAD_QUIZ_MCP_ERR] tool={tool_name}: {exc}")
        return {"ok": False, "tool": tool_name, "error": str(exc)}


# quiz_id 연결 스레드 전용 도구 레지스트리 (일반 도구와 완전 분리)
THREAD_QUIZ_ID_TOOL_FUNCS: Dict[str, Any] = {
    "thread_rewrite_quiz": thread_rewrite_quiz,
    "thread_feedback_quiz": thread_feedback_quiz,
    "thread_critique_quiz": thread_critique_quiz,
    "thread_set_grading_mode": thread_set_grading_mode,
    "thread_submit_answer_message": thread_submit_answer_message,
    "thread_grade_pending_submissions": thread_grade_pending_submissions,
    "thread_update_essay_grading_mode": thread_update_essay_grading_mode,
}

_THREAD_INTENT_KEYWORDS: Dict[str, List[str]] = {
    "thread_set_grading_mode": ["채점 모드", "모드 변경", "자동 채점", "일괄 채점", "batch", "auto"],
    "thread_update_essay_grading_mode": ["채점 기준", "평가 기준", "루브릭", "서술형 채점", "채점 방식", "만점"],
    "thread_grade_pending_submissions": ["채점", "평가", "점수", "모두 채점", "제출한 거", "제출한 답안"],
    "thread_rewrite_quiz": ["다시 만들어", "재작성", "바꿔줘", "수정해줘", "형식 변경", "선지", "보기"],
    "thread_critique_quiz": ["비평", "문제점", "허점", "결함", "검토"],
    "thread_feedback_quiz": ["반박", "피드백", "근거", "왜 답", "이해가 안"],
}


def _pick_thread_quiz_id_tool(user_text: str) -> str:
    low = str(user_text or "").strip().lower()
    for t_name, kws in _THREAD_INTENT_KEYWORDS.items():
        if any(k.lower() in low for k in kws):
            return t_name
    if low:
        return "thread_submit_answer_message"
    return "thread_feedback_quiz"


def _format_thread_quiz_id_reply(quiz_id: str, tool_name: str, exec_res: Dict[str, Any]) -> str:
    if not exec_res.get("ok"):
        return f"⚠️ [`{quiz_id}` / `{tool_name}`] 처리 실패: {exec_res.get('error')}"
    res = exec_res.get("result") or {}

    if tool_name == "thread_set_grading_mode":
        return (
            f"⚙️ **[`{quiz_id}`] 채점 모드 변경 완료**\n"
            f"• 모드: `{res.get('grading_mode')}` (미채점 대기: {res.get('pending_ungraded_count', 0)}건)"
        )
    if tool_name == "thread_update_essay_grading_mode":
        policy = res.get("grading_policy") or {}
        return (
            f"📝 **[`{quiz_id}`] 서술형 채점 기준 변경 완료**\n"
            f"• 방식: `{policy.get('grading_mode')}` / 만점: `{policy.get('max_score', 100)}점`\n"
            f"• 기준: {policy.get('grading_instruction') or '(루브릭 반영)'}"
        )
    if tool_name == "thread_submit_answer_message":
        entry = res.get("message_entry") or {}
        if res.get("graded_immediately") and res.get("evaluation"):
            ev = res["evaluation"]
            verdict = ev.get("verdict") or ev.get("status") or "채점 완료"
            score = ev.get("score")
            score_txt = f" ({score}점)" if score is not None else ""
            fb = ev.get("feedback") or ev.get("summary_feedback") or ev.get("explanation") or ""
            return (
                f"✅ **[`{quiz_id}`] 답안 저장 및 즉시 채점 완료**\n"
                f"• 답안: `{entry.get('user_answer', '')}`\n"
                f"• 결과: *{verdict}*{score_txt}" + (f"\n• 피드백: {fb}" if fb else "")
            )
        return (
            f"📥 **[`{quiz_id}`] 스레드 답안 저장 완료 (`{res.get('grading_mode', 'batch')}` 모드)**\n"
            f"• 답안: `{entry.get('user_answer', '')}`\n"
            f"• 채점 대기: *{res.get('pending_ungraded_count', 0)}건*"
        )
    if tool_name == "thread_grade_pending_submissions":
        results = res.get("results") or []
        if not results:
            return f"ℹ️ **[`{quiz_id}`]** {res.get('message') or '채점할 미채점 답안이 없습니다.'}"
        lines = [f"📊 **[`{quiz_id}`] 스레드 답안 채점 완료 ({len(results)}건)**"]
        for item in results:
            ev = item.get("evaluation") or {}
            verdict = ev.get("verdict") or ev.get("status") or "완료"
            score = ev.get("score")
            score_txt = f" ({score}점)" if score is not None else ""
            lines.append(f"• <@{item.get('user_id', 'learner')}>: *{verdict}*{score_txt} — `{item.get('user_answer', '')}`")
            fb = ev.get("feedback") or ev.get("summary_feedback") or ev.get("explanation")
            if fb:
                lines.append(f"  └ {fb}")
        return "\n".join(lines)
    if tool_name == "thread_feedback_quiz":
        fb = res.get("feedback") or {}
        body_txt = fb.get("logical_rebuttal") or fb.get("summary") or json.dumps(fb, ensure_ascii=False)
        return f"💬 **[`{quiz_id}`] 스레드 피드백**\n{body_txt}"
    if tool_name == "thread_critique_quiz":
        crit = res.get("critique") or {}
        body_txt = crit.get("raw_reply") or crit.get("critique") or json.dumps(crit, ensure_ascii=False)
        return f"🧐 **[`{quiz_id}`] 스레드 비평**\n{body_txt}"
    if tool_name == "thread_rewrite_quiz":
        regen = res.get("result") or {}
        new_qid = regen.get("quiz_id") or quiz_id
        return f"♻️ **[`{quiz_id}` → `{new_qid}`] 스레드 문항 재작성 완료**"
    return f"✅ **[`{quiz_id}` / `{tool_name}`]** 완료"


def handle_thread_quiz_id_only_request(
    *,
    client: Any,
    user_id: str,
    channel_id: str,
    thread_ts: Optional[str],
    user_text: str,
    parent_message_text: Optional[str] = None,
    quiz_id: Optional[str] = None,
) -> bool:
    """
    thread_ts가 있는 스레드 문맥 전용 진입점입니다.
    기존 일반 도구는 일절 실행하지 않고, quiz_id 스레드 전용 도구만 실행해
    반드시 해당 스레드(thread_ts)에만 답변을 남깁니다.
    """
    ts = str(thread_ts or "").strip()
    if not ts:
        return False

    ctx = _resolve_thread_quiz_context(
        thread_ts=ts,
        channel_id=channel_id,
        quiz_id=quiz_id,
        parent_message_text=parent_message_text,
    )
    if not ctx.get("allowed"):
        post_thread_quiz_id_reply(
            client=client,
            channel_id=channel_id,
            thread_ts=ts,
            text="⚠️ 이 스레드에는 `quiz_id`가 연결되어 있지 않아 스레드 전용 퀴즈 도구를 실행하지 않습니다.",
        )
        return True

    qid = ctx["quiz_id"]
    clean_text = re.sub(r"<@[A-Z0-9_]+>", "", str(user_text or "")).strip()
    tool_name = _pick_thread_quiz_id_tool(clean_text)

    call_args: Dict[str, Any] = {
        "thread_ts": ts,
        "channel_id": channel_id,
        "quiz_id": qid,
        "parent_message_text": parent_message_text or "",
        "user_id": user_id or "learner",
    }
    if tool_name == "thread_submit_answer_message":
        call_args["user_answer"] = clean_text
        call_args["message_text"] = clean_text
    elif tool_name == "thread_rewrite_quiz":
        call_args["instruction"] = clean_text or "문제를 재작성해 주세요."
    elif tool_name == "thread_feedback_quiz":
        call_args["rebuttal_text"] = clean_text
    elif tool_name == "thread_critique_quiz":
        call_args["critique_angle"] = clean_text
    elif tool_name == "thread_set_grading_mode":
        low = clean_text.lower()
        call_args["grading_mode"] = "batch" if ("batch" in low or "일괄" in low or "모두" in low or "한꺼번에" in low) else "auto"
    elif tool_name == "thread_update_essay_grading_mode":
        call_args["grading_mode"] = "rubric"
        call_args["grading_instruction"] = clean_text

    exec_res = invoke_thread_quiz_id_tool(
        tool_name,
        call_args,
        thread_ts=ts,
        channel_id=channel_id,
        parent_message_text=parent_message_text,
    )
    reply_text = _format_thread_quiz_id_reply(qid, tool_name, exec_res)
    post_thread_quiz_id_reply(
        client=client,
        channel_id=channel_id,
        thread_ts=ts,
        text=reply_text,
    )
    return True

if __name__ == "__main__":
    # MCP 서버 모드로 실행합니다 (stdio / streamable-http 등 MCPServer 기본 실행).
    core_mcp.run()