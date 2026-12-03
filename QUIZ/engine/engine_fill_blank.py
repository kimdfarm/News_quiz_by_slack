from __future__ import annotations

import uuid
from typing import Any, Dict, List

from QUIZ.engine.engine_common import QuizGenState, collect_article_urls

DEFAULT_BLANK_RUBRIC: List[str] = [
    "빈칸의 문맥과 논리 흐름에 맞는 핵심 개념·표현을 정확히 추론했는가",
    "지문 및 자료의 근거와 모순되지 않는가",
]


def build_fill_blank_and_finalize(
    state: QuizGenState,
    draft: Dict[str, Any],
    active_mode: str,
) -> Dict[str, Any]:
    articles = state.get("articles") or []
    disp_limit = int(state.get("source_display_limit") or len(articles) or 1)
    preserved_urls = list(
        dict.fromkeys(
            list(draft.get("source_urls") or [])
            + collect_article_urls(articles[:disp_limit])
        )
    )
    questions = list(draft.get("questions") or [])
    first_q = dict(questions[0]) if questions and isinstance(questions[0], dict) else {}
    topic = str(state.get("keyword") or "제시 주제")

    stem = str(first_q.get("stem") or "").strip()
    if not stem or stem.startswith("{"):
        stem = f"제시된 지문과 자료를 바탕으로 {topic} 관련 문장의 빈칸 (    )에 들어갈 알맞은 내용을 추론하여 적으세요."
    elif "빈칸" not in stem and "____" not in stem and "괄호" not in stem:
        stem = f"{stem} (빈칸에 들어갈 내용을 추론해 서술하세요.)"

    first_q.update({
        "number": 1,
        "stem": stem,
        "box_example": first_q.get("box_example"),
        "choices": [],
        "num_choices": 0,
        "num_correct": 0,
        "answer_indices": [],
        "answer_index": None,
    })

    rec = dict(draft)
    rec["questions"] = [first_q]
    rec["rubric"] = state.get("custom_rubric") or draft.get("rubric") or list(DEFAULT_BLANK_RUBRIC)
    rec.update({
        "quiz_id": draft.get("quiz_id") or f"quiz_{uuid.uuid4().hex[:10]}",
        "topic": state["keyword"],
        "question_type": "fill_in_the_blank",
        "is_essay": True,
        "storage_mode": active_mode,
        "source_urls": preserved_urls,
        "source_display_limit": disp_limit,
        "design_plan": state.get("design_plan") or {},
        "llm_rule": state.get("llm_rule") or "",
        "source_count": len(articles),
        "rag_relevance_ok": bool(state.get("relevance_ok")),
    })
    return rec