from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from QUIZ.engine.engine_common import QuizGenState, collect_article_urls
from QUIZ.types import get_quiz_type_spec


def wants_essay(user_text: str) -> bool:
    t = (user_text or "").strip()
    essay_kw = ("서술형", "주관식", "논술형")
    mc_kw = ("객관식", "선지", "지선다", "선택지", "사지선다", "오지선다", "육지선다")
    if any(k in t for k in essay_kw) and not any(k in t for k in mc_kw):
        return True
    return False


def pick_essay_type_name(
    available: Dict[str, Dict[str, Any]], preferred: Optional[str] = None
) -> str:
    if (
        preferred
        and preferred in available
        and not bool(available[preferred].get("allow_choices"))
    ):
        return preferred
    for cand in ("multi_perspective", "custom_rubric_essay", "essay"):
        if cand in available and not bool(available[cand].get("allow_choices")):
            return cand
    return preferred or "custom_rubric_essay"


def clean_essay_stem(raw_stem: str, topic: str = "") -> str:
    stem = str(raw_stem or "").strip()
    if not stem:
        return f"{topic or '제시된 주제'}의 핵심 쟁점과 한계를 논리적으로 서술하세요."
    return stem


def normalize_essay_record(
    parsed: Dict[str, Any],
    spec: Dict[str, Any],
    topic: str = "",
) -> Dict[str, Any]:
    if callable(spec.get("normalize_record")):
        norm = spec["normalize_record"](
            parsed, num_choices=0, num_correct=0, topic=topic
        )
        norm["is_essay"] = True
        return norm

    questions = parsed.get("questions") or []
    first_q = (
        dict(questions[0])
        if questions and isinstance(questions[0], dict)
        else {
            "number": 1,
            "stem": "제시된 내용을 바탕으로 알맞은 것을 서술하세요.",
            "box_example": None,
            "choices": [],
            "answer_indices": [],
            "answer": "",
            "explanation": "",
        }
    )
    stem_raw = str(first_q.get("stem") or "").strip()
    if stem_raw.startswith("{"):
        first_q["stem"] = (
            f"{topic or '제시된 주제'}의 핵심 쟁점과 한계점을 논리적으로 서술하세요."
        )
    first_q["number"] = 1
    first_q["choices"] = []
    first_q["num_choices"] = 0
    first_q["num_correct"] = 0
    first_q["answer_indices"] = []
    first_q["answer_index"] = None

    parsed["questions"] = [first_q]
    parsed["is_essay"] = True
    return parsed


def build_essay_and_finalize(
    state: QuizGenState,
    draft: Dict[str, Any],
    q_type: str,
    spec: Dict[str, Any],
    active_mode: str,
    default_rubric: List[str],
) -> Dict[str, Any]:
    plan = state.get("design_plan") or {}
    articles = state.get("articles") or []
    disp_limit = int(state.get("source_display_limit") or len(articles) or 1)
    preserved_urls = list(
        dict.fromkeys(
            list(draft.get("source_urls") or [])
            + collect_article_urls(articles[:disp_limit])
        )
    )

    questions = list(draft.get("questions") or [])
    first_q = (
        dict(questions[0])
        if questions and isinstance(questions[0], dict)
        else {"number": 1}
    )

    normalized_essay = normalize_essay_record(
        {**draft, "questions": [first_q]},
        spec=spec,
        topic=str(state.get("keyword") or ""),
    )
    if not normalized_essay.get("rubric"):
        normalized_essay["rubric"] = state.get("custom_rubric") or default_rubric

    normalized_essay.update({
        "quiz_id": draft.get("quiz_id") or f"quiz_{uuid.uuid4().hex[:10]}",
        "topic": state["keyword"],
        "question_type": q_type,
        "is_essay": True,
        "storage_mode": active_mode,
        "source_urls": preserved_urls,
        "source_display_limit": disp_limit,
        "design_plan": plan,
        "llm_rule": state.get("llm_rule") or "",
        "source_count": len(articles),
        "rag_relevance_ok": bool(state.get("relevance_ok")),
    })
    if state.get("rag_feedback"):
        normalized_essay["rag_warning"] = state["rag_feedback"]
    return normalized_essay