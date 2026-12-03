from __future__ import annotations

import json
import random
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from QUIZ.engine.engine_common import (
    KOREAN_ONLY_RULE,
    MC_KEYWORDS,
    QuizGenState,
    collect_article_urls,
    ensure_korean_question_and_choices,
    extract_json_obj,
)
from QUIZ.types import get_quiz_type_spec

MAX_MULTI_CHOICES = 10
CIRCLE_NUMS_10 = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩"]

ESSAY_EXCLUDE_KEYWORDS = ("서술형", "주관식", "논술형")
INVALID_CHOICE_MARKERS = (
    "지문 내용과 다른 오답 선택지",
    "오답 선택지",
    "선택지 1",
    "선택지 2",
    "플레이스홀더",
    "placeholder",
)


# --- 1. 유형 판별 & M지선 N답형(최대 10) 산출 ---

def wants_multiple_choice(user_text: str) -> bool:
    t = (user_text or "").strip()
    if any(k in t for k in MC_KEYWORDS) and not any(k in t for k in ESSAY_EXCLUDE_KEYWORDS):
        return True
    if re.search(r"(?:[2-9]|10)\s*지선다", t):
        return True
    return False


def pick_mc_type_name(
    available: Dict[str, Dict[str, Any]], preferred: Optional[str] = None
) -> str:
    if (
        preferred
        and preferred in available
        and bool(available[preferred].get("allow_choices"))
    ):
        return preferred
    for cand in ("csat_passage_set", "multiple_choice", "objective"):
        if cand in available and bool(available[cand].get("allow_choices")):
            return cand
    for name, spec in available.items():
        if bool(spec.get("allow_choices")):
            return name
    return preferred or "csat_passage_set"


def clamp_choice_counts(
    raw_choices: Optional[int],
    raw_correct: Optional[int],
    default_n: int = 5,
    default_m: int = 1,
    max_choices: int = MAX_MULTI_CHOICES,
) -> Tuple[int, int]:
    max_n = max(3, min(int(max_choices or MAX_MULTI_CHOICES), MAX_MULTI_CHOICES))
    try:
        n_val = int(raw_choices) if raw_choices is not None else default_n
    except (TypeError, ValueError):
        n_val = default_n
    n_cnt = max(2, min(n_val, max_n))

    try:
        m_val = int(raw_correct) if raw_correct is not None else default_m
    except (TypeError, ValueError):
        m_val = default_m
    m_cnt = max(1, min(m_val, n_cnt - 1))
    return n_cnt, m_cnt


def infer_m_n_with_llm(
    user_text: str,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
    default_m: int = 5,
    default_n: int = 1,
    max_choices: int = MAX_MULTI_CHOICES,
) -> Tuple[int, int]:
    """기본 5지선 1답형을 기준으로 M지선 N답형(최대 10) 여부를 LLM이 판단합니다."""
    text = (user_text or "").strip()
    if not text or not callable(llm_call_fn):
        return clamp_choice_counts(default_m, default_n, default_m, default_n, max_choices)

    prompt = (
        "당신은 객관식 문제의 선지 수(M)와 정답 개수(N)를 해석하는 판단기입니다.\n"
        "반드시 JSON 객체 1개만 출력하세요.\n"
        "- 기본값은 선지 5개(num_choices=5), 정답 1개(num_correct=1)입니다.\n"
        "- 사용자가 다지선다('7지선', '8지선다', '10지선다', '선지 6개' 등)나 "
        "다답형('3다형', '정답 2개', '복수정답' 등)을 요청한 경우 해당 숫자를 반영하세요.\n"
        "- 언급이 없으면 num_choices=5, num_correct=1로 반환하세요.\n"
        f"- num_choices는 2 이상 {max_choices} 이하의 정수여야 합니다.\n"
        "- num_correct는 1 이상 (num_choices - 1) 이하의 정수여야 합니다.\n\n"
        f"사용자 요청: {text}\n\n"
        '출력 형식: {"num_choices": 5, "num_correct": 1}'
    )
    parsed = extract_json_obj(llm_call_fn(prompt, 400)) or {}
    return clamp_choice_counts(
        raw_choices=parsed.get("num_choices"),
        raw_correct=parsed.get("num_correct"),
        default_n=default_m,
        default_m=default_n,
        max_choices=max_choices,
    )


def parse_n_m_via_plugin(
    user_text: str,
    spec: Optional[Dict[str, Any]] = None,
    default_n: int = 5,
    default_m: int = 1,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
) -> Tuple[int, int]:
    csat_spec = get_quiz_type_spec("csat_passage_set")
    max_n = min(
        MAX_MULTI_CHOICES,
        int((spec or {}).get("max_choices") or csat_spec.get("max_choices") or MAX_MULTI_CHOICES),
    )
    if callable(llm_call_fn):
        return infer_m_n_with_llm(
            user_text=user_text,
            llm_call_fn=llm_call_fn,
            default_m=default_n,
            default_n=default_m,
            max_choices=max_n,
        )

    active_spec = spec if (spec and callable(spec.get("parse_n_m"))) else csat_spec
    parser = active_spec.get("parse_n_m")
    if callable(parser):
        parsed_n, parsed_m = parser(user_text, default_n=default_n, default_m=default_m)
        return clamp_choice_counts(parsed_n, parsed_m, default_n, default_m, max_n)
    return clamp_choice_counts(default_n, default_m, default_n, default_m, max_n)


# --- 2. 정답 인덱스 & 선지 검증 ---

def pick_random_answer_indices(num_choices: int, num_correct: int) -> List[int]:
    n_cnt, m_cnt = clamp_choice_counts(num_choices, num_correct, 5, 1, MAX_MULTI_CHOICES)
    return sorted(random.sample(range(1, n_cnt + 1), m_cnt))


def build_truth_mask(num_choices: int, answer_indices: List[int]) -> List[bool]:
    ans_set = set()
    for x in answer_indices or []:
        try:
            ans_set.add(int(x))
        except (TypeError, ValueError):
            continue
    return [(idx in ans_set) for idx in range(1, num_choices + 1)]


def has_truncated_or_invalid_choice_text(text: str) -> bool:
    s = re.sub(r"^[①-⑩]\s*", "", str(text or "").strip()).strip()
    if len(s) < 8:
        return True
    if any(m.lower() in s.lower() for m in INVALID_CHOICE_MARKERS):
        return True
    if re.search(
        r"(?:이|가|을|를|은|는|의|에|에서|으로|로|과|와|도|만|개|때문이|벗어날)$",
        s,
    ):
        return True
    return False


def has_invalid_or_placeholder_choices(choices: Any, expected_n: int) -> bool:
    if not isinstance(choices, list) or len(choices) != expected_n:
        return True
    return any(has_truncated_or_invalid_choice_text(str(ch or "")) for ch in choices)


# --- 3. 문항·레코드 정규화 및 최종 빌드 ---

def clean_mc_stem(
    spec: Dict[str, Any], raw_stem: str, passage: str = "", topic: str = ""
) -> str:
    stem = str(raw_stem or "").strip()
    if callable(spec.get("clean_stem")):
        return spec["clean_stem"](stem, passage=passage, topic=topic)
    if not stem:
        return f"{topic or '제시된 주제'} 관련 설명으로 가장 적절한 것은?"
    return re.split(r"\n\s*(?:[①-⑩]|(?:[1-9]|10)\.\s)", stem)[0].strip()


def normalize_mc_record(
    parsed: Dict[str, Any],
    spec: Dict[str, Any],
    num_choices: int = 5,
    num_correct: int = 1,
    topic: str = "",
) -> Dict[str, Any]:
    n_cnt, m_cnt = clamp_choice_counts(num_choices, num_correct, 5, 1, MAX_MULTI_CHOICES)
    if callable(spec.get("normalize_record")):
        norm = spec["normalize_record"](parsed, num_choices=n_cnt, num_correct=m_cnt)
    else:
        csat_norm = get_quiz_type_spec("csat_passage_set").get("normalize_record")
        norm = (
            csat_norm(parsed, num_choices=n_cnt, num_correct=m_cnt)
            if callable(csat_norm)
            else dict(parsed)
        )

    qs = norm.get("questions") or []
    first_q = dict(qs[0]) if qs and isinstance(qs[0], dict) else {}
    choices = first_q.get("choices") or []
    stem_str = str(first_q.get("stem") or "").strip()

    if not choices or stem_str.startswith("{"):
        circle_nums = (
            spec.get("circle_nums")
            or get_quiz_type_spec("csat_passage_set").get("circle_nums")
            or CIRCLE_NUMS_10
        )
        fallback_choices = [
            f"{circle_nums[i]} {topic or '제시 지문'} 핵심 내용에 부합하는 설명({i + 1})이다."
            for i in range(n_cnt)
        ]
        ans_idx_list = pick_random_answer_indices(n_cnt, m_cnt)
        first_q.update({
            "number": 1,
            "stem": (
                f"제시된 지문과 참고 자료 내용을 바탕으로 {topic or '해당 주제'}"
                "에 대해 가장 적절한 것은?"
            ),
            "box_example": None,
            "choices": fallback_choices,
            "num_choices": n_cnt,
            "num_correct": len(ans_idx_list),
            "answer_indices": ans_idx_list,
            "answer_index": ans_idx_list[0],
            "answer": ", ".join(fallback_choices[k - 1] for k in ans_idx_list),
            "explanation": (
                "제시된 지문과 자료의 사실 관계를 바탕으로 정답 선택지를 도출했습니다."
            ),
        })
        norm["questions"] = [first_q]

    norm["is_essay"] = False
    return norm


def build_mc_choices_and_finalize(
    state: QuizGenState,
    draft: Dict[str, Any],
    q_type: str,
    spec: Dict[str, Any],
    active_mode: str,
    default_n: int = 5,
    default_m: int = 1,
    max_n: int = MAX_MULTI_CHOICES,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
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

    llm_n, llm_m = infer_m_n_with_llm(
        user_text=str(state.get("user_text") or ""),
        llm_call_fn=llm_call_fn,
        default_m=default_n,
        default_n=default_m,
        max_choices=max_n,
    )
    st_n, st_m = clamp_choice_counts(
        state.get("num_choices") if state.get("num_choices") is not None else llm_n,
        state.get("num_correct") if state.get("num_correct") is not None else llm_m,
        default_n,
        default_m,
        max_n,
    )
    target_indices = plan.get("target_answer_indices") or pick_random_answer_indices(st_n, st_m)

    questions = list(draft.get("questions") or [])
    first_q = (
        dict(questions[0])
        if questions and isinstance(questions[0], dict)
        else {"number": 1}
    )

    active_ans_indices = first_q.get("answer_indices") or list(target_indices)
    truth_mask = build_truth_mask(st_n, active_ans_indices)
    choice_slots = [
        {
            "no": i + 1,
            "is_correct": truth_mask[i],
            "expected_role": (
                "정답(지문 근거와 일치하는 완결된 문장/명사구)"
                if truth_mask[i]
                else "오답(지문 사실·인과·범위를 변형하되 문장이 끝까지 완결된 그럴듯한 오답)"
            ),
        }
        for i in range(st_n)
    ]
    prev_feedback = (state.get("quality_report") or {}).get("feedback") or ""

    prompt = (
        f"{KOREAN_ONLY_RULE}\n"
        f"주제: {state.get('keyword')}\n"
        f"출제 축: {plan.get('axis', '')}\n"
        f"배경 지문:\n{draft.get('passage') or ''}\n\n"
        f"문항: {first_q.get('stem') or ''}\n"
        f"정답 번호(answer_indices): {active_ans_indices}\n"
        f"정답 요약: {first_q.get('answer') or ''}\n"
        f"해설: {first_q.get('explanation') or ''}\n\n"
        f"아래 슬롯 명세(choice_slots)에 맞춰 정확히 {st_n}개의 객관식 선택지를"
        " 한국어로 작성하세요.\n"
        "- choice_slots의 각 항목 no(1~N) 순서대로 choices 배열을 구성하세요.\n"
        "- is_correct가 true인 번호는 지문에 근거한 맞는 진술로 작성하세요.\n"
        "- is_correct가 false인 번호는 지문의 사실·조건·인과관계를 비튼"
        " 구체적 오답으로 작성하세요.\n"
        "- 각 선택지는 중간에 어절이나 단어가 잘리지 않고 완결된 문장 또는"
        " 명사구로 끝맺으세요.\n"
        "- 선택지끼리 표현이나 의미가 겹치지 않게 서로 다른 논점·근거를"
        " 담으세요.\n"
        "- '오답 선택지 1', '선택지 2', '플레이스홀더' 같은 임시/예시 문구는"
        " 절대 금지합니다.\n"
        f"슬롯 명세: {json.dumps(choice_slots, ensure_ascii=False)}\n"
        + (f"- 이전 검증 피드백(반드시 반영): {prev_feedback}\n" if prev_feedback else "")
        + "\n반드시 아래 JSON 형식으로만 출력하세요:\n"
        "{\n"
        '  "choices": ["① 완결된 선택지 내용.", "② 완결된 선택지 내용."],\n'
        f'  "answer_indices": {active_ans_indices},\n'
        '  "explanation": "각 선택지의 정오 근거를 포함한 상세 해설"\n'
        "}"
    )

    raw = (llm_call_fn(prompt, 3600) if callable(llm_call_fn) else "") or ""
    parsed = extract_json_obj(raw) or {}
    candidate_choices = parsed.get("choices")

    if has_invalid_or_placeholder_choices(candidate_choices, st_n) and callable(llm_call_fn):
        repair_prompt = (
            f"{KOREAN_ONLY_RULE}\n"
            f"배경 지문:\n{str(draft.get('passage') or '')[:1800]}\n\n"
            f"문항: {first_q.get('stem') or ''}\n"
            f"정답 번호: {active_ans_indices}\n"
            f"해설: {first_q.get('explanation') or ''}\n\n"
            f"반드시 아래 슬롯 명세대로 정확히 {st_n}개 선택지를 완성하세요.\n"
            "문장 중간이 잘리지 않도록 완결된 한국어 선택지 문장으로 작성하세요.\n"
            f"슬롯 명세: {json.dumps(choice_slots, ensure_ascii=False)}\n\n"
            'JSON만 출력: {"choices": ["① ...", "② ..."], "explanation": "해설"}'
        )
        repair_parsed = extract_json_obj(llm_call_fn(repair_prompt, 3600) or "") or {}
        if isinstance(repair_parsed.get("choices"), list) and repair_parsed["choices"]:
            candidate_choices = repair_parsed["choices"]
        if repair_parsed.get("explanation"):
            parsed["explanation"] = repair_parsed["explanation"]

    if isinstance(candidate_choices, list) and candidate_choices:
        first_q["choices"] = candidate_choices
    if isinstance(parsed.get("answer_indices"), list) and parsed["answer_indices"]:
        first_q["answer_indices"] = parsed["answer_indices"]
    else:
        first_q["answer_indices"] = active_ans_indices
    if parsed.get("explanation"):
        first_q["explanation"] = str(parsed["explanation"])

    if callable(llm_call_fn):
        first_q = ensure_korean_question_and_choices(
            first_q=first_q,
            passage=str(draft.get("passage") or ""),
            topic=str(state.get("keyword") or ""),
            allow_choices=True,
            llm_call_fn=llm_call_fn,
        )

    draft["questions"] = [first_q]
    draft["is_essay"] = False

    normalized = normalize_mc_record(
        draft,
        spec=spec,
        num_choices=st_n,
        num_correct=st_m,
        topic=str(state.get("keyword") or ""),
    )
    normalized.update({
        "quiz_id": draft.get("quiz_id") or f"quiz_{uuid.uuid4().hex[:10]}",
        "topic": state["keyword"],
        "question_type": q_type,
        "is_essay": False,
        "storage_mode": active_mode,
        "source_urls": preserved_urls,
        "source_display_limit": disp_limit,
        "design_plan": plan,
        "llm_rule": state.get("llm_rule") or "",
        "source_count": len(articles),
        "rag_relevance_ok": bool(state.get("relevance_ok")),
    })
    if state.get("rag_feedback"):
        normalized["rag_warning"] = state["rag_feedback"]
    return normalized

def build_multi_perspective_and_finalize(
    state: Dict[str, Any],
    draft: Dict[str, Any],
    active_mode: str = "sqlite",
) -> Dict[str, Any]:
    """quiz_engine_main에서 호출하는 다각도 관점 비교 퀴즈 최종화 진입점."""
    rec = dict(draft or {})
    topic = str(rec.get("topic") or state.get("keyword") or "관점 비교")
    q_list = list(rec.get("questions") or [])
    first_q = dict(q_list[0]) if q_list and isinstance(q_list[0], dict) else {}

    first_q.setdefault("number", 1)
    first_q.setdefault(
        "stem",
        f"{topic}에 대한 주요 관점과 입장의 차이를 비교 기준에 따라 논술하세요.",
    )
    first_q["choices"] = []
    first_q.setdefault("answer", "각 관점의 핵심 근거와 비교 기준에 따른 차이점 정리")
    first_q.setdefault("explanation", "제시된 자료의 관점별 입장과 한계를 대조해 도출했습니다.")

    rec["questions"] = [first_q]
    rec["quiz_id"] = rec.get("quiz_id") or f"quiz_{uuid.uuid4().hex[:10]}"
    rec["question_type"] = "multi_perspective"
    rec["is_essay"] = True
    rec["storage_mode"] = active_mode
    rec.setdefault("topic", topic)
    return rec