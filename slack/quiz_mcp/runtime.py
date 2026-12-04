from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS


def log_stderr(msg: str) -> None:
    """MCP stdio 통신을 방해하지 않도록 stderr로만 로그를 출력합니다."""
    print(msg, file=sys.stderr)


def default_llm_call(prompt: str, max_tokens: int = 3200) -> Optional[str]:
    """환경변수 기반 기본 LLM 호출기 (Ollama / Groq)."""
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


def resolve_project_data_dir() -> Path:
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
    return QuizProjectDBMS(base_dir=str(resolve_project_data_dir()))


def find_quiz_record(
    dbms: QuizProjectDBMS,
    quiz_id: str,
    topic: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    for rec in records:
        if isinstance(rec, dict) and str(rec.get("quiz_id")) == str(quiz_id):
            return rec
    return None


def embed_texts_for_quiz_match(texts: List[str]) -> Optional[List[List[float]]]:
    """임베딩 벡터를 생성합니다 (Ollama / SentenceTransformer 순서로 시도)."""
    if not texts:
        return None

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

    try:
        from sentence_transformers import SentenceTransformer

        model_name = os.getenv("QUIZ_ST_MODEL") or "paraphrase-multilingual-MiniLM-L12-v2"
        model = SentenceTransformer(model_name)
        encoded = model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in encoded]
    except Exception:
        return None


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def quiz_record_to_search_text(rec: Dict[str, Any]) -> str:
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
    """질의와 가장 임베딩 유사도가 높은 퀴즈 1개를 반환합니다."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return None

    records = dbms.select_quizzes(topic=topic) if topic else dbms.select_quizzes()
    candidates = [r for r in (records or []) if isinstance(r, dict)]
    if not candidates:
        return None

    doc_texts = [quiz_record_to_search_text(r) for r in candidates]
    vectors = embed_texts_for_quiz_match([cleaned_query] + doc_texts)

    if vectors and len(vectors) == len(candidates) + 1:
        q_vec = vectors[0]
        doc_vecs = vectors[1:]
        best_score = -1.0
        best_rec: Optional[Dict[str, Any]] = None
        for rec, d_vec in zip(candidates, doc_vecs):
            score = cosine_similarity(q_vec, d_vec)
            if score > best_score:
                best_score = score
                best_rec = rec
        if best_rec is not None and best_score >= min_similarity:
            return best_rec
        return None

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

    doc_texts = [quiz_record_to_search_text(r) for r in candidates]
    vectors = embed_texts_for_quiz_match([cleaned_query] + doc_texts)

    if vectors and len(vectors) == len(candidates) + 1:
        q_vec = vectors[0]
        doc_vecs = vectors[1:]
        scored: List[tuple[float, Dict[str, Any]]] = []
        for rec, d_vec in zip(candidates, doc_vecs):
            score = cosine_similarity(q_vec, d_vec)
            if score >= min_similarity:
                copied = dict(rec)
                copied["_similarity"] = score
                scored.append((score, copied))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[: max(1, int(top_k))]]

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