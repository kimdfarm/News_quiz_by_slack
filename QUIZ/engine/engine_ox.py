from __future__ import annotations

import uuid
from typing import Any, Dict, List

from QUIZ.engine.engine_common import QuizGenState, collect_article_urls

OX_CHOICES = ["① O (참)", "② X (거짓)"]


def normalize_ox_record(parsed: Dict[str, Any], topic: str = "") -> Dict[str, Any]:
    questions = parsed.get("questions") or []
    first_q = dict(questions[0]) if questions and isinstance(questions[0], dict) else {}

    raw_indices = first_q.get("answer_indices") or parsed.get("answer_indices") or [1]
    ans_idx = 1
    for idx in raw_indices:
        try:
            v = int(idx)
            if v in (1, 2):
                ans_idx = v
                break
        except (TypeError, ValueError):
            continue

    answer_raw = str(first_q.get("answer") or parsed.get("answer") or "").strip().upper()
    if answer_raw.startswith("X"):
        ans_idx = 2
    elif answer_raw.startswith("O"):
        ans_idx = 1

    stem = str(first_q.get("stem") or parsed.get("stem") or "").strip()
    if not stem or stem.startswith("{"):
        stem = f"제시된 지문과 자료에 비추어 다음 진술이 참(O)인지 거짓(X)인지 판별하세요."

    first_q.update({
        "number": 1,
        "stem": stem,
        "box_example": parsed.get("box_example"),
        "choices": list(OX_CHOICES),
        "num_choices": 2,
        "num_correct": 1,
        "answer_indices": [ans_idx],
        "answer_index": ans_idx,
        "answer": "O (참)" if ans_idx == 1 else "X (거짓)",
        "explanation": str(
            first_q.get("explanation")
            or parsed.get("explanation")
            or "제시된 지문과 자료의 사실 관계에 근거해 O/X를 판별했습니다."
        ),
    })
    parsed["questions"] = [first_q]
    parsed["question_type"] = "ox_quiz"
    parsed["is_essay"] = False
    return parsed


def build_ox_and_finalize(
    state: QuizGenState,
    draft: Dict[str, Any],
    active_mode: str,
    default_rubric: List[str],
) -> Dict[str, Any]:
    articles = state.get("articles") or []
    disp_limit = int(state.get("source_display_limit") or len(articles) or 1)
    preserved_urls = list(
        dict.fromkeys(
            list(draft.get("source_urls") or [])
            + collect_article_urls(articles[:disp_limit])
        )
    )
    rec = normalize_ox_record(draft, topic=str(state.get("keyword") or ""))
    if not rec.get("rubric"):
        rec["rubric"] = state.get("custom_rubric") or default_rubric

    rec.update({
        "quiz_id": draft.get("quiz_id") or f"quiz_{uuid.uuid4().hex[:10]}",
        "topic": state["keyword"],
        "question_type": "ox_quiz",
        "is_essay": False,
        "storage_mode": active_mode,
        "source_urls": preserved_urls,
        "source_display_limit": disp_limit,
        "design_plan": state.get("design_plan") or {},
        "llm_rule": state.get("llm_rule") or "",
        "source_count": len(articles),
        "rag_relevance_ok": bool(state.get("relevance_ok")),
    })
    return rec