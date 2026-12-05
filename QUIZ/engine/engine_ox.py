from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Dict, List, Optional

from QUIZ.engine.engine_common import (
    KOREAN_ONLY_RULE,
    QuizGenState,
    articles_to_context,
    collect_article_urls,
    extract_json_obj,
)

OX_CHOICES = ["① O (참)", "② X (거짓)"]


def _extract_seed_from_data_dict(data_dict: Any) -> Optional[Dict[str, str]]:
    if not isinstance(data_dict, dict):
        return None
    qs = data_dict.get("questions")
    if isinstance(qs, list) and qs:
        first = qs[0] if isinstance(qs[0], dict) else {}
        q_text = str(first.get("question") or first.get("stem") or "").strip()
        ans_raw = str(first.get("answer") or "").strip().upper()
        if q_text:
            ans_ox = "X" if ans_raw.startswith("X") else "O"
            return {"question": q_text, "answer": ans_ox}
    return None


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
    if answer_raw.startswith(("X", "거짓", "FALSE", "F", "2")):
        ans_idx = 2
    elif answer_raw.startswith(("O", "참", "TRUE", "T", "1")):
        ans_idx = 1

    stem = str(first_q.get("stem") or parsed.get("stem") or "").strip()
    if not stem or stem.startswith("{"):
        stem = (
            f"제시된 지문과 자료에 비추어 {topic or '해당 주제'} 관련 "
            "다음 진술이 참(O)인지 거짓(X)인지 판별하세요."
        )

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
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
) -> Dict[str, Any]:
    articles = state.get("articles") or []
    disp_limit = int(state.get("source_display_limit") or len(articles) or 1)
    preserved_urls = list(
        dict.fromkeys(
            list(draft.get("source_urls") or [])
            + collect_article_urls(articles[:disp_limit])
        )
    )

    data_dict = state.get("data_dict")
    seed = _extract_seed_from_data_dict(data_dict)
    passage = str(draft.get("passage") or "").strip()
    rag_ctx = articles_to_context(articles[:disp_limit], max_items=disp_limit)

    work = dict(draft)
    if callable(llm_call_fn) and (seed or passage or articles):
        seed_block = (
            f"[입력 data_dict 참고 문항]\n{json.dumps(seed, ensure_ascii=False)}\n\n"
            if seed
            else ""
        )
        prompt = (
            f"{KOREAN_ONLY_RULE}\n"
            f"주제: {state.get('keyword') or '일반'}\n"
            f"사용자 요청: {state.get('user_text') or ''}\n"
            f"{seed_block}"
            f"[RAG 지문]\n{passage[:1800]}\n\n"
            f"[RAG 자료 요약]\n{rag_ctx[:1800]}\n\n"
            "제공된 RAG 자료와 지문(및 data_dict가 있다면 그 내용)에 근거해 "
            "OX 퀴즈 1문항을 한국어로 작성하세요.\n"
            "- 자료에 없는 허위 사실을 임의로 지어내지 마세요.\n"
            "- data_dict가 있으면 해당 주제/진술 스타일을 참고하되, "
            "RAG 자료의 근거와 모순되지 않게 구성하세요.\n"
            "반드시 JSON만 출력하세요:\n"
            "{\n"
            '  "stem": "참(O) 또는 거짓(X)을 판별할 명확한 진술문",\n'
            '  "answer": "O",\n'
            '  "answer_indices": [1],\n'
            '  "explanation": "자료/지문 근거 기반 상세 해설"\n'
            "}"
        )
        gen = extract_json_obj(llm_call_fn(prompt, 2000)) or {}
        q_list = list(work.get("questions") or [{}])
        first_q = dict(q_list[0]) if q_list and isinstance(q_list[0], dict) else {}
        if gen.get("stem"):
            first_q["stem"] = str(gen["stem"]).strip()
        if gen.get("answer"):
            first_q["answer"] = str(gen["answer"]).strip()
        if isinstance(gen.get("answer_indices"), list) and gen["answer_indices"]:
            first_q["answer_indices"] = gen["answer_indices"]
        if gen.get("explanation"):
            first_q["explanation"] = str(gen["explanation"]).strip()
        work["questions"] = [first_q]

    rec = normalize_ox_record(work, topic=str(state.get("keyword") or ""))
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