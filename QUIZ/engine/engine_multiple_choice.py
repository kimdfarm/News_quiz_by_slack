from __future__ import annotations

import json
import random
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from QUIZ.engine.engine_common import (
    KOREAN_ONLY_RULE,
    QuizGenState,
    collect_article_urls,
    ensure_korean_question_and_choices,
    extract_json_obj,
)
from QUIZ.rag.quiz_semantic_classifier import _embed_normalized
from QUIZ.types import get_quiz_type_spec

MAX_MULTI_CHOICES = 10
CIRCLE_NUMS_10 = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩"]

VALID_QUIZ_TYPES = (
    "ox_quiz",
    "fill_in_the_blank",
    "short_answer",
    "multi_perspective",
    "essay",
    "multiple_choice",
)

TEMPLATE_ANCHORS: Dict[str, List[str]] = {
    "ox_quiz": [
        "OX 문제 만들어줘",
        "참과 거짓을 판별하는 O/X 퀴즈 출제해줘",
        "진위 여부를 가리는 OX 진위형 문제",
    ],
    "fill_in_the_blank": [
        "빈칸 추론 문제 만들어줘",
        "문장의 빈칸에 들어갈 알맞은 말을 찾는 퀴즈",
        "괄호 넣기 빈칸 채우기 문제",
    ],
    "short_answer": [
        "단답형 문제 만들어줘",
        "핵심 용어나 개념을 짧게 답하는 주관식 퀴즈",
        "단답으로 적는 문제 출제해줘",
    ],
    "multi_perspective": [
        "관점 비교 문제 만들어줘",
        "여러 입장과 시각 차이를 비교하는 서술형 퀴즈",
        "찬반 및 다각도 관점을 대조하는 문제",
    ],
    "essay": [
        "서술형 문제 만들어줘",
        "원인과 과정을 논리적으로 길게 서술하는 퀴즈",
        "논술형 주관식 문제 출제해줘",
    ],
    "multiple_choice": [
        "객관식 문제 만들어줘",
        "보기 선지 중에서 정답을 고르는 퀴즈",
        "다지선다 및 복수 정답 객관식 문제",
    ],
}

_ANCHOR_CACHE: Optional[Tuple[List[str], np.ndarray]] = None


def _get_anchor_embeddings() -> Tuple[List[str], np.ndarray]:
    global _ANCHOR_CACHE
    if _ANCHOR_CACHE is not None:
        return _ANCHOR_CACHE

    labels: List[str] = []
    phrases: List[str] = []
    for tpl_name, examples in TEMPLATE_ANCHORS.items():
        for ex in examples:
            labels.append(tpl_name)
            phrases.append(ex)

    vecs = _embed_normalized(phrases)
    _ANCHOR_CACHE = (labels, vecs)
    return _ANCHOR_CACHE


def classify_template_by_embedding(user_text: str) -> Tuple[str, float]:
    """임베딩 코사인 유사도로 가장 가까운 퀴즈 템플릿과 점수를 반환합니다."""
    text = (user_text or "").strip()
    if not text:
        return "multiple_choice", 0.0

    labels, anchor_vecs = _get_anchor_embeddings()
    query_vec = _embed_normalized([text])[0]
    scores = anchor_vecs @ query_vec

    best_by_type: Dict[str, float] = {}
    for label, score in zip(labels, scores.tolist()):
        if score > best_by_type.get(label, -1.0):
            best_by_type[label] = float(score)

    best_type = max(best_by_type, key=best_by_type.get)
    return best_type, best_by_type[best_type]


def detect_quiz_template_type(
    user_text: str,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
    embedding_threshold: float = 0.42,
) -> str:
    """사용자 요청에서 퀴즈 템플릿 유형을 판별합니다."""
    raw = (user_text or "").strip()
    if not raw:
        return "multiple_choice"

    low = raw.lower()
    if re.search(r"\b(?:ox|o\s*/\s*x)\b", low) or any(
        k in low for k in ("참/거짓", "참 거짓", "진위")
    ):
        return "ox_quiz"
    if any(k in low for k in ("빈칸", "괄호 넣기", "빈칸 추론")):
        return "fill_in_the_blank"
    if any(k in low for k in ("단답형", "단답식", "단답")):
        return "short_answer"
    if any(k in low for k in ("관점 비교", "다각도", "입장 비교")):
        return "multi_perspective"
    if re.search(r"(?:객관식|선지|선택지|다지선다|다답형|사지선다|오지선다|육지선다)", low) or re.search(
        r"(?:\d{1,2})\s*지\s*선", low
    ):
        return "multiple_choice"
    if any(k in raw for k in ("서술형", "논술형", "주관식")):
        return "essay"

    emb_type, emb_score = classify_template_by_embedding(raw)
    if emb_type in VALID_QUIZ_TYPES and emb_score >= embedding_threshold:
        return emb_type

    if callable(llm_call_fn):
        prompt = (
            "사용자 요청에 가장 알맞은 문제 템플릿 1개만 고르세요. JSON만 출력하세요.\n"
            '- "ox_quiz", "fill_in_the_blank", "short_answer", '
            '"multi_perspective", "essay", "multiple_choice"\n\n'
            f"사용자 요청: {raw}\n\n"
            '출력 형식: {"template": "multiple_choice"}'
        )
        try:
            parsed = extract_json_obj(llm_call_fn(prompt, 250) or "") or {}
            tpl = str(parsed.get("template") or "").strip()
            if tpl in VALID_QUIZ_TYPES:
                return tpl
        except Exception:
            pass

    return "multiple_choice"


def extract_m_n_hybrid(
    user_text: str,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
    default_n: int = 5,
    default_m: int = 1,
    max_choices: int = MAX_MULTI_CHOICES,
) -> Tuple[int, int]:
    """규칙/숫자 추출과 LLM 해석을 결합해 (선지 수 N, 정답 수 M)을 반환합니다."""
    text = (user_text or "").strip()
    n_val: Optional[int] = None
    m_val: Optional[int] = None

    if text:
        m_choice = re.search(r"(\d{1,2})\s*지\s*선(?:\s*다)?", text)
        m_ans = re.search(
            r"(\d{1,2})\s*(?:다\s*형|답\s*형|개\s*정답|정답\s*\d*\s*개?)", text
        )
        if m_choice:
            n_val = int(m_choice.group(1))
        if m_ans:
            m_val = int(m_ans.group(1))

        if n_val is None:
            m_opt = re.search(r"(?:선지|보기|선택지)\s*(\d{1,2})\s*개", text)
            if m_opt:
                n_val = int(m_opt.group(1))

        needs_llm = (
            (n_val is None or m_val is None)
            and any(
                k in text
                for k in ("지선", "다형", "다답", "복수", "선지", "보기", "정답")
            )
            and callable(llm_call_fn)
        )
        if needs_llm:
            prompt = (
                "사용자 요청에서 객관식 선지 개수(num_choices)와 정답 개수(num_correct)를 추출하세요.\n"
                "JSON 객체 1개만 출력하세요.\n"
                f"- 기본값: num_choices={default_n}, num_correct={default_m}\n"
                f"- num_choices는 2~{max_choices}, num_correct는 1~(num_choices-1) 범위입니다.\n\n"
                f"사용자 요청: {text}\n\n"
                f'출력 형식: {{"num_choices": {n_val or default_n}, "num_correct": {m_val or default_m}}}'
            )
            try:
                parsed = extract_json_obj(llm_call_fn(prompt, 250) or "") or {}
                if n_val is None and parsed.get("num_choices") is not None:
                    n_val = int(parsed["num_choices"])
                if m_val is None and parsed.get("num_correct") is not None:
                    m_val = int(parsed["num_correct"])
            except Exception:
                pass

    final_n = n_val if n_val is not None else default_n
    final_m = m_val if m_val is not None else default_m
    return clamp_choice_counts(
        raw_choices=final_n,
        raw_correct=final_m,
        default_n=default_n,
        default_m=default_m,
        max_choices=max_choices,
    )


def wants_multiple_choice_hybrid(
    user_text: str,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
    embedding_threshold: float = 0.42,
) -> bool:
    """키워드/정규식 + 임베딩 유사도 + LLM을 결합해 객관식 여부를 판별합니다."""
    text = (user_text or "").strip()
    if not text:
        return False

    low = text.lower()
    non_mc_strong = bool(
        re.search(r"\b(?:ox|o\s*/\s*x)\b", low)
    ) or any(
        k in low
        for k in (
            "참/거짓",
            "참 거짓",
            "진위",
            "빈칸",
            "괄호 넣기",
            "단답",
            "관점 비교",
            "서술형",
            "논술형",
            "주관식",
        )
    )
    explicit_mc = bool(
        re.search(
            r"(?:객관식|선지|선택지|다지선다|다답형|사지선다|오지선다|육지선다)",
            low,
        )
    ) or bool(re.search(r"(?:\d{1,2})\s*지\s*선", low))

    if explicit_mc:
        return True
    if non_mc_strong:
        return False

    emb_type, emb_score = classify_template_by_embedding(text)
    if emb_type == "multiple_choice" and emb_score >= embedding_threshold:
        return True
    if (
        emb_type
        in (
            "ox_quiz",
            "fill_in_the_blank",
            "short_answer",
            "multi_perspective",
            "essay",
        )
        and emb_score >= embedding_threshold
    ):
        return False

    if callable(llm_call_fn):
        prompt = (
            "사용자 요청이 선지 선택형 객관식 문제를 원하는지 판단해 JSON 1개만 출력하세요.\n"
            f"사용자 요청: {text}\n"
            '출력 형식: {"is_multiple_choice": false}'
        )
        try:
            parsed = extract_json_obj(llm_call_fn(prompt, 200) or "") or {}
            val = parsed.get("is_multiple_choice")
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.strip().lower() in ("true", "yes", "1", "o")
        except Exception:
            pass

    return False


def wants_multiple_choice(
    user_text: str,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
) -> bool:
    return wants_multiple_choice_hybrid(user_text=user_text, llm_call_fn=llm_call_fn)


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
    default_n: int,
    default_m: int,
    max_choices: int,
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


def parse_n_m_via_plugin(
    user_text: str,
    spec: Optional[Dict[str, Any]] = None,
    default_n: int = 5,
    default_m: int = 1,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
) -> Tuple[int, int]:
    csat_spec = get_quiz_type_spec("csat_passage_set")
    max_n = int(
        (spec or {}).get("max_choices")
        or csat_spec.get("max_choices")
        or MAX_MULTI_CHOICES
    )
    return extract_m_n_hybrid(
        user_text=user_text,
        llm_call_fn=llm_call_fn,
        default_n=default_n,
        default_m=default_m,
        max_choices=max_n,
    )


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
    bad_markers = (
        "지문 내용과 다른 오답 선택지",
        "오답 선택지",
        "선택지 1",
        "선택지 2",
        "플레이스홀더",
        "placeholder",
    )
    if any(m.lower() in s.lower() for m in bad_markers):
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
        norm = spec["normalize_record"](
            parsed, num_choices=n_cnt, num_correct=m_cnt
        )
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
    default_n: int,
    default_m: int,
    max_n: int,
    llm_call_fn: Callable[[str, int], Optional[str]],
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

    st_n, st_m = clamp_choice_counts(
        state.get("num_choices"),
        state.get("num_correct"),
        default_n,
        default_m,
        max_n,
    )
    target_indices = plan.get(
        "target_answer_indices"
    ) or pick_random_answer_indices(st_n, st_m)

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
        + (
            f"- 이전 검증 피드백(반드시 반영): {prev_feedback}\n"
            if prev_feedback
            else ""
        )
        + "\n반드시 아래 JSON 형식으로만 출력하세요:\n"
        "{\n"
        '  "choices": ["① 완결된 선택지 내용.", "② 완결된 선택지 내용."],\n'
        f'  "answer_indices": {active_ans_indices},\n'
        '  "explanation": "각 선택지의 정오 근거를 포함한 상세 해설"\n'
        "}"
    )

    raw = llm_call_fn(prompt, 3600) or ""
    parsed = extract_json_obj(raw) or {}
    candidate_choices = parsed.get("choices")

    if has_invalid_or_placeholder_choices(candidate_choices, st_n):
        repair_prompt = (
            f"{KOREAN_ONLY_RULE}\n"
            f"배경 지문:\n{str(draft.get('passage') or '')[:1800]}\n\n"
            f"문항: {first_q.get('stem') or ''}\n"
            f"정답 번호: {active_ans_indices}\n"
            f"해설: {first_q.get('explanation') or ''}\n\n"
            f"반드시 아래 슬롯 명세대로 정확히 {st_n}개 선택지를 완성하세요.\n"
            "문장 중간이 잘리지 않도록 완결된 한국어 선택지 문장으로 작성하세요.\n"
            f"슬롯 명세: {json.dumps(choice_slots, ensure_ascii=False)}\n\n"
            'JSON만 출력: {"choices": ["① ...", "② ..."],'
            ' "explanation": "해설"}'
        )
        repair_raw = llm_call_fn(repair_prompt, 3600) or ""
        repair_parsed = extract_json_obj(repair_raw) or {}
        if (
            isinstance(repair_parsed.get("choices"), list)
            and repair_parsed["choices"]
        ):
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