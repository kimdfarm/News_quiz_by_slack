from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Callable, Optional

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
    for cand in (
        "multi_perspective",
        "cause_effect_essay",
        "critique_limitation_essay",
        "custom_rubric_essay",
        "essay",
    ):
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


def _extract_json(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", str(raw), flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def grade_essay_submission(
    *,
    quiz_record: Dict[str, Any],
    user_answer: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
) -> Dict[str, Any]:
    """서술형 사용자 답안을 지문·모범답안·루브릭 기준으로 채점하고 피드백을 생성합니다."""
    questions = quiz_record.get("questions") or []
    first_q = questions[0] if questions and isinstance(questions[0], dict) else {}

    stem = str(first_q.get("stem") or quiz_record.get("title") or "")
    passage = str(quiz_record.get("passage") or "")
    model_answer = str(first_q.get("answer") or "")
    explanation = str(first_q.get("explanation") or "")
    rubric: List[str] = list(quiz_record.get("rubric") or [
        "핵심 쟁점과 근거의 정확성",
        "지문 사실 기반의 논리적 전개",
        "누락된 관점이나 한계 보완 여부",
    ])

    clean_ans = (user_answer or "").strip()
    if not clean_ans:
        return {
            "score": 0,
            "max_score": 100,
            "summary_feedback": "답안이 비어 있습니다. 지문의 핵심 근거와 본인의 논지를 작성해 제출해 주세요.",
            "strengths": [],
            "improvements": ["문항에서 요구하는 핵심 쟁점과 근거를 최소 2~3문장 이상으로 작성하세요."],
            "rubric_breakdown": [],
            "model_answer": model_answer,
            "explanation": explanation,
        }

    prompt = (
        "당신은 엄격하고 건설적인 서술형 평가 채점관입니다. 반드시 한국어 JSON만 출력하세요.\n"
        "제시된 지문, 문항, 채점 기준(rubric), 모범 답안 요지를 바탕으로 응시자 답안을 채점하세요.\n"
        "지문에 없는 내용을 사실처럼 지어낸 경우 감점 사유에 명시하세요.\n\n"
        f"[문항]\n{stem}\n\n"
        f"[지문]\n{passage[:2500]}\n\n"
        f"[모범 답안 요지]\n{model_answer}\n\n"
        f"[해설]\n{explanation}\n\n"
        f"[채점 기준]\n" + "\n".join(f"- {r}" for r in rubric) + "\n\n"
        f"[응시자 답안]\n{clean_ans}\n\n"
        "출력 JSON 형식:\n"
        "{\n"
        '  "score": 0,\n'
        '  "max_score": 100,\n'
        '  "summary_feedback": "전체 총평",\n'
        '  "strengths": ["잘한 점 1"],\n'
        '  "improvements": ["보완할 점 1"],\n'
        '  "rubric_breakdown": [\n'
        '    {"criterion": "기준명", "earned": 0, "possible": 30, "comment": "평가 코멘트"}\n'
        "  ]\n"
        "}"
    )

    parsed = _extract_json(llm_call_fn(prompt, 2000)) or {}
    try:
        score = max(0, min(100, int(parsed.get("score", 0))))
    except (TypeError, ValueError):
        score = 0

    return {
        "score": score,
        "max_score": 100,
        "summary_feedback": str(parsed.get("summary_feedback") or "채점이 완료되었습니다."),
        "strengths": list(parsed.get("strengths") or []),
        "improvements": list(parsed.get("improvements") or []),
        "rubric_breakdown": list(parsed.get("rubric_breakdown") or []),
        "model_answer": model_answer,
        "explanation": explanation,
    }