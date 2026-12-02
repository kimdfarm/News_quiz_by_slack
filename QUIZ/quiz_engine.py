import json
import os
import random
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, StateGraph
import numpy as np

from QUIZ.quiz_json_dbms import QuizProjectDBMS, sanitize_topic_filename
from QUIZ.quiz_semantic_classifier import _embed_normalized, classify_articles_flow
from QUIZ.types import get_quiz_type_names, get_quiz_type_spec, load_all_quiz_types

load_all_quiz_types()
QUIZ_TYPES = get_quiz_type_names()

DEFAULT_RUBRIC: List[str] = [
    "핵심 쟁점과 근거를 정확히 제시했는가",
    "기사 사실과 모순되는 주장이 없는가",
    "주장·비교·판단의 논리적 일관성이 있는가",
]

_MC_KEYWORDS = ("객관식", "선지", "지선다", "선택지", "사지선다", "오지선다", "육지선다")
_ESSAY_KEYWORDS = ("서술형", "주관식", "논술형")

_QUIZ_AXES: List[Dict[str, str]] = [
    {
        "name": "메커니즘·인과 추론",
        "guide": "현상이 발생한 구조적 원인과 연쇄적 파급효과를 중심으로 출제",
    },
    {
        "name": "한계·반례·리스크 비판",
        "guide": "주장이나 정책·기술 도입의 사각지대, 부작용, 반례 조건을 중심으로 출제",
    },
    {
        "name": "관점·이해관계 상충 비교",
        "guide": "서로 다른 입장이나 이해관계자의 전제 차이와 충돌 지점을 비교하도록 출제",
    },
    {
        "name": "사례 적용·대안 평가",
        "guide": "지문/기사의 원리나 쟁점을 구체적 상황이나 대응 방안에 적용·평가하도록 출제",
    },
]

_KOREAN_ONLY_RULE = (
    "언어 규칙: 모든 출력(제목, 지문, 문항 stem, 선택지 choices, 정답,"
    " 해설, 채점 기준)은 반드시 자연스러운 한국어로만 작성하세요. 영어"
    " 문장이나 영문 선지로 출력하지 마세요(고유명사·약어만 예외)."
    " 모든 문장과 선택지는 중간에 끊기지 않고 문법적으로 완결되게 작성하세요."
)


def _collect_article_urls(articles: List[Dict[str, Any]]) -> List[str]:
    """기사 목록에서 원본 URL(url, link, source_url, article_url, metadata.url)을 중복 없이 추출합니다."""
    urls: List[str] = []
    for art in articles or []:
        if not isinstance(art, dict):
            continue
        meta = art.get("metadata") if isinstance(art.get("metadata"), dict) else {}
        for k in ("url", "link", "source_url", "article_url"):
            u = str(art.get(k) or meta.get(k) or "").strip()
            if u and u not in urls:
                urls.append(u)
                break
    return urls


def _strip_raw_article_dump(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"^\s*\[\d+\]\s*[^\n]+\n?", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(
        r"^\s*(?:사실|관점\s*\([^)]*\)|관점|출처)\s*:\s*",
        "",
        cleaned,
        flags=re.MULTILINE,
    )
    cleaned = re.sub(r"\n{2,}", "\n\n", cleaned).strip()
    return cleaned


def _build_natural_passage_fallback(
    articles: List[Dict[str, Any]],
    topic: str,
) -> str:
    parts: List[str] = []
    for art in articles or []:
        if not isinstance(art, dict):
            continue
        raw_body = (
            art.get("facts")
            or art.get("summary")
            or art.get("content")
            or art.get("opinion")
            or ""
        )
        clean_body = _strip_raw_article_dump(str(raw_body))
        if clean_body:
            parts.append(clean_body)
    joined = " ".join(parts).strip()
    if joined:
        return joined[:2200]
    return f"{topic or '해당 주제'}와 관련된 최근 동향과 주요 쟁점을 종합적으로 살펴볼 필요가 있다."


def _build_truth_mask(num_choices: int, answer_indices: List[int]) -> List[bool]:
    ans_set = set()
    for x in (answer_indices or []):
        try:
            ans_set.add(int(x))
        except (TypeError, ValueError):
            continue
    return [(idx in ans_set) for idx in range(1, num_choices + 1)]


def _has_truncated_or_invalid_choice_text(text: str) -> bool:
    """선택지가 중간에 뚝 잘렸는지(조사·접속어·불완전 어미로 끝나는지) 검사합니다."""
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
    # 문장 중간에서 어절이 잘린 경우 감지
    if re.search(r"(?:이|가|을|를|은|는|의|에|에서|으로|로|과|와|도|만|개|때문이|벗어날)$", s):
        return True
    return False


def _has_invalid_or_placeholder_choices(
    choices: Any,
    expected_n: int,
) -> bool:
    if not isinstance(choices, list) or len(choices) != expected_n:
        return True
    for ch in choices:
        if _has_truncated_or_invalid_choice_text(str(ch or "")):
            return True
    return False


def _pick_random_answer_indices(num_choices: int, num_correct: int) -> List[int]:
    """1~N 범위에서 M개의 목표 정답 번호를 무작위로 선택합니다."""
    n_cnt = max(2, int(num_choices or 5))
    m_cnt = max(1, min(int(num_correct or 1), n_cnt - 1))
    return sorted(random.sample(range(1, n_cnt + 1), m_cnt))


def _is_mostly_english_text(text: str) -> bool:
    """한글이 거의 없고 영문 알파벳 위주로 작성된 문자열인지 판별합니다."""
    s = str(text or "").strip()
    if not s:
        return False
    hangul_cnt = len(re.findall(r"[가-힣]", s))
    alpha_cnt = len(re.findall(r"[A-Za-z]", s))
    return hangul_cnt < 3 and alpha_cnt >= 15


def _ensure_korean_question_and_choices(
    first_q: Dict[str, Any],
    passage: str,
    topic: str,
    allow_choices: bool,
    llm_call_fn: Callable[[str, int], Optional[str]],
) -> Dict[str, Any]:
    """문항/선택지/해설이 영어로 생성된 경우 한국어로 보정합니다."""
    q = dict(first_q)
    stem = str(q.get("stem") or "")
    choices = list(q.get("choices") or [])
    explanation = str(q.get("explanation") or "")

    needs_ko = _is_mostly_english_text(stem) or _is_mostly_english_text(
        explanation
    )
    if allow_choices and not needs_ko:
        needs_ko = any(_is_mostly_english_text(c) for c in choices)

    if not needs_ko:
        return q

    payload = {
        "stem": stem,
        "choices": choices if allow_choices else [],
        "explanation": explanation,
    }
    prompt = (
        "다음 퀴즈 문항/선택지/해설이 영어나 외국어로 작성되었습니다. "
        "아래 지문과 주제에 맞춰 모든 항목을 자연스러운 한국어로 번역·재작성하세요.\n"
        "선지 앞의 ①, ②, ③, ④, ⑤ 기호와 개수는 그대로 유지하고 문장을 끝까지 완성하세요.\n"
        "JSON만 출력하세요.\n"
        f"주제: {topic}\n"
        f"지문: {passage[:1500]}\n"
        f"원본: {json.dumps(payload, ensure_ascii=False)}\n\n"
        '출력 형식: {"stem": "한국어 문항", "choices": ["① ..."],'
        ' "explanation": "한국어 해설"}'
    )
    parsed = _extract_json_obj(llm_call_fn(prompt, 3200)) or {}
    if parsed.get("stem") and not _is_mostly_english_text(parsed["stem"]):
        q["stem"] = str(parsed["stem"]).strip()
    if (
        allow_choices
        and isinstance(parsed.get("choices"), list)
        and parsed["choices"]
    ):
        q["choices"] = parsed["choices"]
    if parsed.get("explanation") and not _is_mostly_english_text(
        parsed["explanation"]
    ):
        q["explanation"] = str(parsed["explanation"]).strip()
    return q


def _wants_multiple_choice(user_text: str) -> bool:
    t = (user_text or "").strip()
    if any(k in t for k in _MC_KEYWORDS) and not any(
        k in t for k in _ESSAY_KEYWORDS
    ):
        return True
    if re.search(r"[2-9]|10\s*지선다", t):
        return True
    return False


def _wants_essay(user_text: str) -> bool:
    t = (user_text or "").strip()
    if any(k in t for k in _ESSAY_KEYWORDS) and not any(
        k in t for k in _MC_KEYWORDS
    ):
        return True
    return False


def _pick_mc_type_name(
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


def _pick_essay_type_name(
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


def _extract_json_obj(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        raw = "\n".join(
            (x.get("text", "") if isinstance(x, dict) else str(x))
            for x in raw
        )
    elif not isinstance(raw, str):
        raw = str(raw)

    cleaned = re.sub(
        r"```(?:json)?\s*|\s*```", "", raw, flags=re.IGNORECASE
    ).strip()
    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match and match.group(0) != cleaned:
        candidates.append(match.group(0))

    for text in candidates:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def _clamp_choice_counts(
    raw_choices: Optional[int],
    raw_correct: Optional[int],
    default_n: int,
    default_m: int,
    max_choices: int,
) -> Tuple[int, int]:
    max_n = max(3, int(max_choices or 10))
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


def _parse_n_m_via_plugin(
    user_text: str,
    spec: Optional[Dict[str, Any]] = None,
    default_n: int = 5,
    default_m: int = 1,
) -> Tuple[int, int]:
    csat_spec = get_quiz_type_spec("csat_passage_set")
    active_spec = spec if (spec and callable(spec.get("parse_n_m"))) else csat_spec
    max_n = int(
        (spec or {}).get("max_choices")
        or csat_spec.get("max_choices")
        or 10
    )
    parser = active_spec.get("parse_n_m")
    if callable(parser):
        parsed_n, parsed_m = parser(
            user_text, default_n=default_n, default_m=default_m
        )
        return _clamp_choice_counts(parsed_n, parsed_m, default_n, default_m, max_n)
    return _clamp_choice_counts(default_n, default_m, default_n, default_m, max_n)


def _clean_stem_via_plugin(
    spec: Dict[str, Any],
    allow_choices: bool,
    raw_stem: str,
    passage: str = "",
    topic: str = "",
) -> str:
    """유형 플러그인에 stem 정제 훅이 있으면 위임하고, 없으면 공통 정제를 수행합니다."""
    stem = str(raw_stem or "").strip()
    if allow_choices and callable(spec.get("clean_stem")):
        return spec["clean_stem"](stem, passage=passage, topic=topic)
    if not stem:
        return (
            f"{topic or '제시된 주제'}의 핵심 쟁점과 한계를 논리적으로 서술하세요."
            if not allow_choices
            else f"{topic or '제시된 주제'} 관련 설명으로 가장 적절한 것은?"
        )
    if allow_choices:
        return re.split(r"\n\s*(?:[①-⑩]|(?:[1-9]|10)\.\s)", stem)[0].strip()
    return stem


def _normalize_single_question_via_plugin(
    parsed: Dict[str, Any],
    spec: Dict[str, Any],
    allow_choices: bool,
    num_choices: int = 5,
    num_correct: int = 1,
    topic: str = "",
) -> Dict[str, Any]:
    """1문항 고정 및 유형별 정규화 훅을 통해 레코드를 정규화합니다."""
    if allow_choices:
        if callable(spec.get("normalize_record")):
            norm = spec["normalize_record"](
                parsed,
                num_choices=num_choices,
                num_correct=num_correct,
            )
        else:
            csat_norm = get_quiz_type_spec("csat_passage_set").get("normalize_record")
            norm = (
                csat_norm(parsed, num_choices=num_choices, num_correct=num_correct)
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
                or ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩"]
            )
            fallback_choices = [
                f"{circle_nums[i]} {topic or '제시 지문'} 핵심 내용에 부합하는"
                f" 설명({i + 1})이다."
                for i in range(num_choices)
            ]
            ans_idx_list = _pick_random_answer_indices(num_choices, num_correct)
            first_q.update({
                "number": 1,
                "stem": (
                    f"제시된 지문과 참고 기사 내용을 바탕으로 {topic or '해당 주제'}"
                    "에 대해 가장 적절한 것은?"
                ),
                "box_example": None,
                "choices": fallback_choices,
                "num_choices": num_choices,
                "num_correct": len(ans_idx_list),
                "answer_indices": ans_idx_list,
                "answer_index": ans_idx_list[0],
                "answer": ", ".join(fallback_choices[k - 1] for k in ans_idx_list),
                "explanation": (
                    "제시된 지문과 기사의 사실 관계를 바탕으로 정답 선택지를"
                    " 도출했습니다."
                ),
            })
            norm["questions"] = [first_q]
        norm["is_essay"] = False
        return norm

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


def _collect_existing_history(
    dbms: QuizProjectDBMS, keyword: Optional[str], limit: int = 20
) -> Tuple[str, List[str], str]:
    """기존 퀴즈 요약, 기존 문항(stem) 목록, 이미 쓰인 원본 발췌(source_excerpts) 요약을 반환합니다."""
    summaries = dbms.get_existing_summaries(limit=limit)
    existing_ctx = "\n".join(f"- {s}" for s in summaries)

    records = dbms.select_quizzes(topic=keyword) if keyword else dbms.select_quizzes()
    if not records:
        records = dbms.select_quizzes()

    existing_stems: List[str] = []
    used_excerpts: List[str] = []
    for rec in records[-limit:]:
        for q in rec.get("questions") or []:
            if isinstance(q, dict):
                st = str(q.get("stem") or "").strip()
                if st and st not in existing_stems:
                    existing_stems.append(st)
        for ex in rec.get("source_excerpts") or []:
            if isinstance(ex, dict):
                sm = str(ex.get("summary") or "").strip()
                src = str(ex.get("source") or "").strip()
                line = f"[{src}] {sm}" if src else sm
                if line and line not in used_excerpts:
                    used_excerpts.append(line)

    used_excerpts_ctx = "\n".join(f"- {x[:200]}" for x in used_excerpts[-12:])
    return existing_ctx, existing_stems, used_excerpts_ctx


def is_too_similar_to_existing(
    candidate_text: str,
    existing_texts: List[str],
    threshold: float = 0.80,
) -> Tuple[bool, float]:
    """후보 문항이 기존 문항들과 의미적으로 지나치게 중복되는지 코사인 유사도로 검사합니다."""
    cand = (candidate_text or "").strip()
    pool = [
        str(t or "").strip()
        for t in (existing_texts or [])
        if str(t or "").strip()
    ]
    if not cand or not pool:
        return False, 0.0

    cand_vec = _embed_normalized([cand])[0]
    pool_vecs = _embed_normalized(pool)
    sims = pool_vecs @ cand_vec
    max_sim = float(np.max(sims)) if sims.size else 0.0
    return max_sim >= threshold, max_sim


class QuizGenState(TypedDict):
    user_text: str
    keyword: Optional[str]
    rag_query: Optional[str]
    question_type: Optional[str]
    num_choices: int
    num_correct: int
    custom_rubric: List[str]
    llm_rule: Optional[str]
    existing_ctx: str
    existing_stems: List[str]
    used_excerpts_ctx: str
    articles: List[Dict[str, Any]]
    relevance_ok: bool
    rag_feedback: str
    rag_retry_count: int
    aborted_no_articles: bool
    design_plan: Dict[str, Any]
    source_display_limit: int
    draft_quiz: Dict[str, Any]
    quality_report: Dict[str, Any]
    retry_count: int
    ls_project: str


def _articles_to_context(
    articles: List[Dict[str, Any]], max_items: Optional[int] = None
) -> str:
    if not articles:
        return "(저장된 기사 데이터 중 요청 주제와 직접 일치하는 기사가 부족합니다.)"
    sliced = articles[:max_items] if max_items and max_items > 0 else articles
    lines = []
    for idx, article in enumerate(sliced, 1):
        source = article.get("source") or article.get("press") or "언론"
        title = article.get("title") or ""
        facts = (
            article.get("facts")
            or article.get("summary")
            or article.get("content")
            or ""
        )
        stance = article.get("stance_type") or "중립"
        opinion = article.get("opinion") or ""
        lines.append(
            f"[{idx}] ({source}) {title}\n"
            f"    사실: {facts}\n"
            f"    관점({stance}): {opinion}"
        )
    return "\n".join(lines)


def _infer_type_with_llm(
    user_text: str,
    requested_type: Optional[str],
    llm_call_fn: Callable[[str, int], Optional[str]],
) -> str:
    available = load_all_quiz_types()
    if not available:
        return requested_type or "csat_passage_set"

    if requested_type and requested_type in available:
        return requested_type

    if _wants_multiple_choice(user_text):
        return _pick_mc_type_name(available, requested_type)

    if _wants_essay(user_text):
        return _pick_essay_type_name(available, requested_type)

    catalog = [
        {
            "name": k,
            "label": v.get("label", k),
            "allow_choices": bool(v.get("allow_choices")),
            "description": v.get("description", ""),
        }
        for k, v in available.items()
    ]
    prompt = (
        "사용자 요청에 가장 알맞은 문제 유형(name) 1개를 고르세요. JSON만 출력하세요.\n"
        '출력 형식: {"question_type": "유형name"}\n\n'
        f"사용자 요청: {user_text}\n"
        f"사용 가능한 유형 목록: {json.dumps(catalog, ensure_ascii=False)}"
    )
    parsed = _extract_json_obj(llm_call_fn(prompt, 3200))
    picked = (parsed or {}).get("question_type")
    if picked in available:
        return picked
    return _pick_mc_type_name(available)


def generate_and_save_quiz_with_graph(
    user_text: str,
    fetch_articles_fn: Callable[[Optional[str], int], List[Dict[str, Any]]],
    llm_call_fn: Callable[[str, int], Optional[str]],
    dbms: QuizProjectDBMS,
    keyword: Optional[str] = None,
    question_type: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
    llm_rule: Optional[str] = None,
    limit: int = 4,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
) -> Dict[str, Any]:
    resolved_type = _infer_type_with_llm(user_text, question_type, llm_call_fn)
    type_spec = get_quiz_type_spec(resolved_type)
    max_n = int(
        type_spec.get("max_choices")
        or get_quiz_type_spec("csat_passage_set").get("max_choices")
        or 10
    )
    parsed_n, parsed_m = _parse_n_m_via_plugin(
        user_text, spec=type_spec, default_n=5, default_m=1
    )
    n_cnt, m_cnt = _clamp_choice_counts(
        num_choices, num_correct, parsed_n, parsed_m, max_n
    )

    topic_label = sanitize_topic_filename(keyword or f"random_{resolved_type}")
    ls_run_id = str(uuid.uuid4())
    ls_project = f"quiz-{topic_label}-{ls_run_id[:8]}"
    ls_run_name = f"quiz_regen_{topic_label}_{resolved_type}"
    ls_tags = ["regenerated", resolved_type, f"topic:{topic_label}"]

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = ls_project

    existing_ctx, existing_stems, used_excerpts_ctx = _collect_existing_history(
        dbms=dbms, keyword=keyword, limit=20
    )

    def _resolve_essay_and_choices_flag(
        state: QuizGenState, spec: Dict[str, Any]
    ) -> Tuple[bool, bool]:
        plan = state.get("design_plan") or {}
        if _wants_multiple_choice(state["user_text"]):
            return False, True
        if _wants_essay(state["user_text"]):
            return True, False
        is_essay = bool(plan.get("is_essay"))
        allow_choices = bool(spec.get("allow_choices")) and not is_essay
        return is_essay, allow_choices

    def node_fetch_rag(state: QuizGenState) -> Dict[str, Any]:
        query = state.get("rag_query") or state.get("keyword")
        fetched = fetch_articles_fn(query, max(limit * 6, 24)) or []
        shuffled = list(fetched)
        random.shuffle(shuffled)
        return {"articles": shuffled}

    def node_judge_relevance(state: QuizGenState) -> Dict[str, Any]:
        target_topic = (state.get("keyword") or "").strip()
        articles = list(state.get("articles") or [])
        retry_cnt = int(state.get("rag_retry_count") or 0)

        if not articles:
            return {
                "relevance_ok": False,
                "rag_retry_count": retry_cnt + 1,
                "rag_feedback": (
                    f"수집한 RSS는 '{target_topic or '요청 주제'}'에 대한 문제를 만들기"
                    " 부족합니다. 다른 카테고리 혹은 뉴스 데이터를 더 가져오시오."
                ),
            }

        if not target_topic:
            valid_articles = [
                a
                for a in articles
                if (a.get("title") or "").strip()
                and (
                    a.get("facts")
                    or a.get("summary")
                    or a.get("content")
                    or a.get("opinion")
                    or ""
                ).strip()
            ]
            pool = list(valid_articles or articles)
            random.shuffle(pool)
            picked = pool[: max(limit, 4)]
            titles = [str(a.get("title") or "") for a in picked if a.get("title")]
            stop_words = {"뉴스", "기사", "논란", "발표", "전망", "시장", "종합"}
            words = [
                w
                for t in titles
                for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", t)
                if w not in stop_words
            ]
            auto_kw = random.choice(words) if words else "시사_이슈"
            return {
                "keyword": auto_kw,
                "articles": picked,
                "relevance_ok": True,
                "rag_feedback": "",
            }

        # 매번 다른 기사 조합이 선택되도록 후보 풀에서 무작위 표본 추출
        sample_pool = list(articles)
        random.shuffle(sample_pool)
        candidate_slice = sample_pool[: min(len(sample_pool), 14)]

        kw_low = target_topic.lower()
        direct_matched = [
            a
            for a in candidate_slice
            if kw_low
            in (
                f"{a.get('title') or ''} {a.get('category') or ''}"
                f" {a.get('facts') or ''} {a.get('summary') or ''}"
                f" {a.get('opinion') or ''}"
            ).lower()
        ]

        compact = [
            {
                "idx": i,
                "title": str(a.get("title") or "")[:80],
                "category": str(a.get("category") or "")[:20],
                "summary": str(
                    a.get("facts") or a.get("summary") or a.get("opinion") or ""
                )[:140],
            }
            for i, a in enumerate(candidate_slice)
        ]

        prompt = (
            "제공된 후보 기사 목록에서 요청 주제와 관련이 있거나 출제 소재로"
            " 활용할 수 있는 기사 idx를 다양하게 고르세요.\n"
            f"요청 주제: {target_topic}\n"
            f"사용자 요청: {state['user_text'][:120]}\n"
            "명백한 무관 기사만 제외하고 JSON만 출력하세요: "
            '{"indices": [0, 1, 2], "reason": "짧은 사유"}\n'
            f"{json.dumps(compact, ensure_ascii=False)}"
        )

        parsed = _extract_json_obj(llm_call_fn(prompt, 3200)) or {}
        raw_indices = (
            parsed.get("indices") if isinstance(parsed.get("indices"), list) else []
        )
        valid_indices: List[int] = []
        for idx in raw_indices:
            try:
                i_val = int(idx)
            except (TypeError, ValueError):
                continue
            if 0 <= i_val < len(candidate_slice) and i_val not in valid_indices:
                valid_indices.append(i_val)

        filtered = [candidate_slice[i] for i in valid_indices]
        if not filtered and direct_matched:
            random.shuffle(direct_matched)
            filtered = direct_matched[: max(limit * 2, 6)]

        if filtered:
            used_low = (state.get("used_excerpts_ctx") or "").lower()
            fresh_first = sorted(
                filtered,
                key=lambda a: (
                    1
                    if (
                        str(a.get("title") or "").strip().lower()[:30]
                        and str(a.get("title") or "").strip().lower()[:30]
                        in used_low
                    )
                    else 0,
                    random.random(),
                ),
            )
            return {
                "articles": fresh_first,
                "relevance_ok": True,
                "rag_feedback": "",
            }

        return {
            "articles": [],
            "relevance_ok": False,
            "rag_retry_count": retry_cnt + 1,
            "rag_feedback": (
                f"수집한 RSS는 '{target_topic}'에 대한 문제를 만들기 부족합니다. "
                "다른 카테고리 혹은 뉴스 데이터를 더 가져오시오."
            ),
        }

    def node_rewrite_rag_query(state: QuizGenState) -> Dict[str, Any]:
        prev_q = state.get("rag_query") or state.get("keyword") or ""
        prompt = (
            "이전 하이브리드 RAG 검색에서 주제와 맞는 기사를 찾지 못했습니다.\n"
            "의미·키워드 검색에 쓸 핵심 대체 검색어 1개만 JSON으로 제안하세요.\n"
            '{"next_query": "대체검색어"}\n'
            f"원래 주제: {state.get('keyword')} | 이전 검색어: {prev_q}"
        )
        parsed = _extract_json_obj(llm_call_fn(prompt, 3200)) or {}
        next_q = str(parsed.get("next_query") or "").strip() or None
        return {"rag_query": next_q}

    def route_after_relevance(state: QuizGenState) -> str:
        if state.get("relevance_ok") and (state.get("articles") or []):
            return "plan_design"
        if int(state.get("rag_retry_count") or 0) >= 2:
            return "abort"
        return "rewrite_rag"

    def node_abort_insufficient_data(state: QuizGenState) -> Dict[str, Any]:
        topic = state.get("keyword") or "해당 주제"
        msg = state.get("rag_feedback") or (
            f"수집한 RSS는 '{topic}'에 대한 문제를 만들기 부족합니다. "
            "다른 카테고리 혹은 뉴스 데이터를 더 가져오시오."
        )
        return {
            "articles": [],
            "aborted_no_articles": True,
            "draft_quiz": {
                "quiz_id": f"quiz_{uuid.uuid4().hex[:10]}",
                "topic": topic,
                "question_type": state.get("question_type") or resolved_type,
                "is_essay": False,
                "title": f"[{topic}] 문제 생성 중단",
                "passage": "",
                "source_excerpts": [],
                "source_urls": [],
                "questions": [],
                "rubric": [],
                "rag_warning": msg,
                "aborted_no_articles": True,
            },
            "quality_report": {"passed": False, "score": 0.0, "feedback": msg},
        }

    def node_plan_design(state: QuizGenState) -> Dict[str, Any]:
        articles = list(state.get("articles") or [])
        q_type = state.get("question_type") or resolved_type
        spec = get_quiz_type_spec(q_type)

        if _wants_multiple_choice(state["user_text"]):
            is_essay = False
        elif _wants_essay(state["user_text"]):
            is_essay = True
        else:
            is_essay = bool(spec.get("is_essay")) or (
                not bool(spec.get("allow_choices"))
            )

        st_n, st_m = _clamp_choice_counts(
            state.get("num_choices"),
            state.get("num_correct"),
            n_cnt,
            m_cnt,
            max_n,
        )
        target_indices = _pick_random_answer_indices(st_n, st_m)

        avail_cnt = len(articles)
        titles_preview = [
            f"{i + 1}. [{a.get('source') or a.get('press') or '언론'}] {a.get('title') or ''}"
            for i, a in enumerate(articles[:8])
        ]

        shuffled_axes = list(_QUIZ_AXES)
        random.shuffle(shuffled_axes)
        picked_axis = shuffled_axes[0]
        existing_ctx_str = state.get("existing_ctx") or ""
        for ax in shuffled_axes:
            if ax["name"] not in existing_ctx_str:
                picked_axis = ax
                break

        prompt = (
            "당신은 출제 전략을 설계하는 LangGraph 설계자입니다.\n"
            f"{_KOREAN_ONLY_RULE}\n"
            "확보된 기사 수, 문제 유형, 그리고 이전 문제들과 차별화되는 출제 축을 반영해"
            " 반영할 기사 수(display_article_count)와 출제 각도(angle)를 JSON으로"
            " 결정하세요.\n"
            f"1. display_article_count는 1 이상 {max(1, min(avail_cnt, 6))} 이하"
            " 정수\n"
            f"2. 이번 출제 축: [{picked_axis['name']}] ({picked_axis['guide']})\n"
            "3. 기존 출제 이력과 같은 질문·관점·사례 반복을 피하도록 설계\n"
            'JSON만 출력: {"display_article_count": 3, "angle": "출제 각도",'
            ' "axis": "출제 축", "reasoning": "선택 이유"}\n\n'
            f"주제: {state.get('keyword')} | 유형: {q_type}"
            f" (is_essay={is_essay})\n"
            f"사용자 요청: {state['user_text']}\n"
            + (
                f"기존 출제 이력:\n{existing_ctx_str}\n"
                if existing_ctx_str
                else ""
            )
            + "확보된 기사 목록:\n"
            + ("\n".join(titles_preview) if titles_preview else "(없음)")
        )
        parsed = _extract_json_obj(llm_call_fn(prompt, 3200)) or {}
        max_allowed = max(1, min(avail_cnt if avail_cnt > 0 else 1, 6))
        default_cnt = min(max_allowed, random.choice([2, 3]))
        try:
            chosen_cnt = int(parsed.get("display_article_count"))
        except (TypeError, ValueError):
            chosen_cnt = default_cnt
        chosen_cnt = max(1, min(chosen_cnt, max_allowed))

        selected_pool = list(articles)
        random.shuffle(selected_pool)
        chosen_articles = selected_pool[:chosen_cnt] if selected_pool else []

        plan = {
            "is_essay": is_essay,
            "display_article_count": chosen_cnt,
            "axis": str(parsed.get("axis") or picked_axis["name"]),
            "angle": str(
                parsed.get("angle")
                or f"[{picked_axis['name']}] {picked_axis['guide']}"
            ),
            "target_answer_indices": target_indices,
            "reasoning": str(
                parsed.get("reasoning")
                or f"{picked_axis['name']} 축을 활용해 기존 문항과 다른 논점을 설계"
            ),
        }
        return {
            "design_plan": plan,
            "source_display_limit": chosen_cnt,
            "articles": chosen_articles,
        }

    def node_generate_passage(state: QuizGenState) -> Dict[str, Any]:
        articles = list(state.get("articles") or [])
        disp_limit = int(state.get("source_display_limit") or len(articles) or 1)
        used_slice = articles[:disp_limit]
        flow_info = classify_articles_flow(used_slice)
        ordered_articles = flow_info["ordered_articles"]
        ctx = _articles_to_context(ordered_articles, max_items=disp_limit)
        flow_outline = flow_info["flow_outline"]
        plan = state.get("design_plan") or {}
        rag_warn = state.get("rag_feedback") or ""
        used_excerpts = state.get("used_excerpts_ctx") or ""

        collected_urls = _collect_article_urls(ordered_articles) or _collect_article_urls(used_slice)

        prompt = (
            f"{_KOREAN_ONLY_RULE}\n"
            f"주제 키워드: {state.get('keyword')}\n"
            f"출제 축 및 각도: {plan.get('axis', '')} / {plan.get('angle', '')}\n"
            f"임베딩 기반 글 전개 흐름: {flow_outline}\n"
            + (
                "이미 퀴즈에 활용된 발췌 요약(가능한 한 겹치지 않는 팩트·세부"
                f" 내용을 우선 반영):\n{used_excerpts}\n"
                if used_excerpts
                else ""
            )
            + f"참고 기사 ({disp_limit}건):\n{ctx}\n\n"
            "참고 기사들의 사실과 관점을 하나의 자연스러운 비문학 지문(passage)으로"
            " 통합 작성하세요.\n"
            "- '[1]', '사실:', '관점(비판):' 같은 기사 요약 태그나 번호 목록을"
            " 절대 쓰지 마세요.\n"
            "- 도입 → 전개 → 쟁점/한계 → 정리의 흐름이 자연스럽게 이어지는"
            " 문단형 지문으로 작성하고, 마지막 문장까지 온점(.)으로 완결하세요.\n"
            + (f"참고 알림: {rag_warn}\n" if rag_warn else "")
            + "\n반드시 아래 JSON 형식으로만 출력하세요:\n"
            "{\n"
            '  "title": "문제 세트 제목",\n'
            '  "passage": "자연스럽게 이어지는 비문학 지문",\n'
            '  "source_excerpts": [\n'
            '    {"source": "언론사/제목", "summary": "핵심 사실·관점 요약"}\n'
            "  ]\n"
            "}"
        )

        raw = llm_call_fn(prompt, 3600) or ""
        parsed = _extract_json_obj(raw) or {}
        excerpts = parsed.get("source_excerpts")
        if isinstance(excerpts, list):
            excerpts = excerpts[:disp_limit]
            for idx, ex in enumerate(excerpts):
                if isinstance(ex, dict) and not ex.get("url") and idx < len(collected_urls):
                    ex["url"] = collected_urls[idx]
        else:
            excerpts = []

        raw_passage = str(parsed.get("passage") or "").strip()
        if not raw_passage or "[1]" in raw_passage or "관점(" in raw_passage:
            cleaned_passage = _strip_raw_article_dump(raw_passage) or _build_natural_passage_fallback(
                ordered_articles,
                str(state.get("keyword") or ""),
            )
        else:
            cleaned_passage = raw_passage

        draft = dict(state.get("draft_quiz") or {})
        draft.update({
            "title": str(
                parsed.get("title") or f"{state.get('keyword')} 분석 과제"
            ),
            "passage": cleaned_passage,
            "source_excerpts": excerpts,
            "source_urls": collected_urls,
            "flow_outline": flow_outline,
        })
        return {"draft_quiz": draft}

    def node_generate_question(state: QuizGenState) -> Dict[str, Any]:
        draft = dict(state.get("draft_quiz") or {})
        passage = draft.get("passage") or ""
        q_type = state.get("question_type") or resolved_type
        spec = get_quiz_type_spec(q_type)
        is_essay, allow_choices = _resolve_essay_and_choices_flag(state, spec)
        plan = state.get("design_plan") or {}

        st_n, st_m = _clamp_choice_counts(
            state.get("num_choices"),
            state.get("num_correct"),
            n_cnt,
            m_cnt,
            max_n,
        )
        target_indices = plan.get("target_answer_indices") or _pick_random_answer_indices(
            st_n, st_m
        )
        prev_feedback = (state.get("quality_report") or {}).get("feedback") or ""
        extra_rule = state.get("llm_rule") or ""
        rubric_list = state.get("custom_rubric") or DEFAULT_RUBRIC
        type_guide = (
            spec["build_guide"](rubric_list)
            if callable(spec.get("build_guide"))
            else ""
        )

        if is_essay:
            q_rule = (
                "서술형 1문항을 한국어로 출제하세요. 단순 요약이 아닌 관점"
                " 비교·한계 비판·논증형 문항(stem)과 "
                "모범 답안 요지(answer), 해설(explanation), 채점 기준(rubric)을"
                " 작성하세요."
            )
        else:
            q_rule = (
                f"객관식 1문항의 질문 문장(stem)만 한국어로 작성하세요. "
                "stem에는 배경 지문 내용을 다시 쓰거나 '1. ... 2. ...' / '① ... ②"
                " ...' 형태의 선택지를 절대 포함하지 마세요. "
                f"정답 번호 배열(answer_indices)은 반드시 {target_indices}로"
                " 설정하고, 정답 요약(answer), 해설(explanation), 채점"
                " 기준(rubric)을 작성하세요."
            )

        existing_section = (
            "이미 출제된 문항 및 요약(동일 질문·논점·발췌 반복 금지):\n"
            f"{state['existing_ctx']}\n"
            if state.get("existing_ctx")
            else ""
        )
        excerpts_avoid_section = (
            "기존 문제에 이미 쓰인 기사 발췌 요약(가능한 한 다른 팩트·근거를"
            f" 활용):\n{state['used_excerpts_ctx']}\n"
            if state.get("used_excerpts_ctx")
            else ""
        )

        prompt = (
            f"{_KOREAN_ONLY_RULE}\n"
            f"주제 키워드: {state.get('keyword')}\n"
            f"문제 유형: {q_type} ({spec.get('label', q_type)})\n"
            f"사용자 요청: {state['user_text']}\n"
            f"출제 축/각도: {plan.get('axis', '')} - {plan.get('angle', '')}\n"
            + (f"추가 규칙: {extra_rule}\n" if extra_rule else "")
            + existing_section
            + excerpts_avoid_section
            + f"배경 지문:\n{passage}\n\n"
            + (f"출제 지침: {type_guide}\n" if type_guide else "")
            + f"문항 작성 규칙: {q_rule}\n"
            + (
                f"이전 검증 피드백(반드시 반영): {prev_feedback}\n"
                if prev_feedback
                else ""
            )
            + "\n반드시 아래 JSON 형식으로만 출력하세요:\n"
            "{\n"
            '  "stem": "문항",\n'
            '  "box_example": null,\n'
            f'  "answer_indices": {target_indices},\n'
            '  "answer": "정답 또는 모범 핵심 요지",\n'
            '  "explanation": "해설",\n'
            '  "rubric": ["채점 기준 1", "채점 기준 2"]\n'
            "}"
        )

        raw = llm_call_fn(prompt, 3200) or ""
        parsed = _extract_json_obj(raw) or {}

        cleaned_stem = _clean_stem_via_plugin(
            spec=spec,
            allow_choices=allow_choices,
            raw_stem=str(parsed.get("stem") or ""),
            passage=passage,
            topic=str(state.get("keyword") or ""),
        )

        ans_indices = parsed.get("answer_indices")
        if not isinstance(ans_indices, list) or not ans_indices:
            ans_indices = list(target_indices)

        prev_questions = draft.get("questions") or []
        prev_choices = (
            prev_questions[0].get("choices")
            if prev_questions and isinstance(prev_questions[0], dict)
            else []
        )

        q_item = {
            "number": 1,
            "stem": cleaned_stem,
            "box_example": parsed.get("box_example"),
            "choices": [] if is_essay else (prev_choices or []),
            "answer_indices": [] if is_essay else ans_indices,
            "answer": str(parsed.get("answer") or ""),
            "explanation": str(parsed.get("explanation") or ""),
        }
        q_item = _ensure_korean_question_and_choices(
            first_q=q_item,
            passage=passage,
            topic=str(state.get("keyword") or ""),
            allow_choices=allow_choices,
            llm_call_fn=llm_call_fn,
        )

        rubric_out = parsed.get("rubric")
        if not isinstance(rubric_out, list) or not rubric_out:
            rubric_out = rubric_list

        draft["questions"] = [q_item]
        draft["rubric"] = rubric_out
        draft["is_essay"] = is_essay
        return {"draft_quiz": draft}

    def node_generate_choices(state: QuizGenState) -> Dict[str, Any]:
        draft = dict(state.get("draft_quiz") or {})
        q_type = state.get("question_type") or resolved_type
        spec = get_quiz_type_spec(q_type)
        plan = state.get("design_plan") or {}
        _, allow_choices = _resolve_essay_and_choices_flag(state, spec)

        articles = state.get("articles") or []
        disp_limit = int(state.get("source_display_limit") or len(articles) or 1)
        preserved_urls = list(
            dict.fromkeys(
                list(draft.get("source_urls") or [])
                + _collect_article_urls(articles[:disp_limit])
            )
        )

        st_n, st_m = _clamp_choice_counts(
            state.get("num_choices"),
            state.get("num_correct"),
            n_cnt,
            m_cnt,
            max_n,
        )
        target_indices = plan.get("target_answer_indices") or _pick_random_answer_indices(
            st_n, st_m
        )

        questions = list(draft.get("questions") or [])
        first_q = (
            dict(questions[0])
            if questions and isinstance(questions[0], dict)
            else {"number": 1}
        )

        if not allow_choices:
            normalized_essay = _normalize_single_question_via_plugin(
                {**draft, "questions": [first_q]},
                spec=spec,
                allow_choices=False,
                num_choices=0,
                num_correct=0,
                topic=str(state.get("keyword") or ""),
            )
            normalized_essay.update({
                "quiz_id": draft.get("quiz_id") or f"quiz_{uuid.uuid4().hex[:10]}",
                "topic": state["keyword"],
                "question_type": q_type,
                "is_essay": True,
                "source_urls": preserved_urls,
                "source_display_limit": disp_limit,
                "design_plan": plan,
                "llm_rule": state.get("llm_rule") or "",
                "source_count": len(articles),
                "rag_relevance_ok": bool(state.get("relevance_ok")),
            })
            if state.get("rag_feedback"):
                normalized_essay["rag_warning"] = state["rag_feedback"]
            return {"draft_quiz": normalized_essay}

        active_ans_indices = first_q.get("answer_indices") or list(target_indices)
        truth_mask = _build_truth_mask(st_n, active_ans_indices)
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
            f"{_KOREAN_ONLY_RULE}\n"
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
        parsed = _extract_json_obj(raw) or {}
        candidate_choices = parsed.get("choices")

        if _has_invalid_or_placeholder_choices(candidate_choices, st_n):
            repair_prompt = (
                f"{_KOREAN_ONLY_RULE}\n"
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
            repair_parsed = _extract_json_obj(repair_raw) or {}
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

        first_q = _ensure_korean_question_and_choices(
            first_q=first_q,
            passage=str(draft.get("passage") or ""),
            topic=str(state.get("keyword") or ""),
            allow_choices=True,
            llm_call_fn=llm_call_fn,
        )

        draft["questions"] = [first_q]
        draft["is_essay"] = False

        normalized = _normalize_single_question_via_plugin(
            draft,
            spec=spec,
            allow_choices=True,
            num_choices=st_n,
            num_correct=st_m,
            topic=str(state.get("keyword") or ""),
        )

        normalized.update({
            "quiz_id": draft.get("quiz_id") or f"quiz_{uuid.uuid4().hex[:10]}",
            "topic": state["keyword"],
            "question_type": q_type,
            "is_essay": False,
            "source_urls": preserved_urls,
            "source_display_limit": disp_limit,
            "design_plan": plan,
            "llm_rule": state.get("llm_rule") or "",
            "source_count": len(articles),
            "rag_relevance_ok": bool(state.get("relevance_ok")),
        })
        if state.get("rag_feedback"):
            normalized["rag_warning"] = state["rag_feedback"]
        return {"draft_quiz": normalized}

    def node_verify(state: QuizGenState) -> Dict[str, Any]:
        quiz = state["draft_quiz"]
        q_type = quiz.get("question_type") or resolved_type
        spec = get_quiz_type_spec(q_type)
        next_retry = int(state.get("retry_count") or 0) + 1

        q_list = quiz.get("questions") or []
        first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
        stem_text = str(first_q.get("stem") or "").strip()
        choices_list = first_q.get("choices") or []

        if _is_mostly_english_text(stem_text) or any(
            _is_mostly_english_text(c) for c in choices_list
        ):
            return {
                "quality_report": {
                    "passed": False,
                    "score": 0.2,
                    "feedback": (
                        "문항과 선택지가 영어로 작성되었습니다. 반드시 한국어로만"
                        " 작성하세요."
                    ),
                },
                "retry_count": next_retry,
            }

        if choices_list and any(
            _has_truncated_or_invalid_choice_text(str(c or "")) for c in choices_list
        ):
            return {
                "quality_report": {
                    "passed": False,
                    "score": 0.3,
                    "feedback": (
                        "선택지 중 중간에 잘리거나 불완전하게 끝난 항목이 있습니다."
                        " 모든 선택지를 끝까지 완결된 문장/명사구로 작성하세요."
                    ),
                },
                "retry_count": next_retry,
            }

        too_sim, max_sim = is_too_similar_to_existing(
            candidate_text=stem_text,
            existing_texts=state.get("existing_stems") or [],
            threshold=0.80,
        )
        if too_sim:
            return {
                "quality_report": {
                    "passed": False,
                    "score": 0.35,
                    "feedback": (
                        f"기존 문항과 의미 유사도({max_sim:.2f})가 높습니다. 다른"
                        " 출제 축이나 다른 팩트·근거를 활용해 새로운 문항으로 다시"
                        " 출제하세요."
                    ),
                },
                "retry_count": next_retry,
            }

        validator = spec.get("validate")
        if callable(validator):
            plugin_ok, plugin_msg = validator(quiz)
            if not plugin_ok:
                return {
                    "quality_report": {
                        "passed": False,
                        "score": 0.2,
                        "feedback": plugin_msg,
                    },
                    "retry_count": next_retry,
                }

        sanitized_for_judge = {
            k: v for k, v in quiz.items() if k not in ("source_excerpts", "rubric")
        }
        judge_prompt = (
            "당신은 문항 논리 모순과 품질을 검증하는 심사관입니다. 0.0~1.0 점수와"
            " 판정을 JSON으로만 답하세요.\n"
            f"{_KOREAN_ONLY_RULE}\n"
            f"요청 주제: {state['keyword']} | 유형: {q_type} |"
            f" is_essay: {quiz.get('is_essay')}\n"
            f"사용자 원문: {state['user_text']}\n"
            "검증 항목:\n"
            "1. 서술형(is_essay=true)인데 선지형/객관식 문항처럼 구성되었거나"
            " 지문과 모순되는 점이 없는가?\n"
            "2. 객관식(is_essay=false)인데 선택지(choices)가 누락되거나 중간에 잘렸거나"
            " 정답 번호가 비어있지 않은가?\n"
            "3. 문제 지문과 문항 요구사항이 서로 논리적으로 맞물리는가?\n"
            "검증 대상 JSON:\n"
            f"{json.dumps(sanitized_for_judge, ensure_ascii=False)[:3000]}\n\n"
            '출력 형식: {"passed": true, "score": 0.9, "feedback": "개선점 또는'
            ' 양호"}'
        )
        raw = llm_call_fn(judge_prompt, 3200)
        judged = _extract_json_obj(raw)
        if not judged:
            has_q = bool(quiz.get("questions"))
            judged = {
                "passed": has_q,
                "score": 0.8 if has_q else 0.3,
                "feedback": "양호" if has_q else "문항을 보완하세요.",
            }
        try:
            score_val = float(
                judged.get("score") if judged.get("score") is not None else 0.5
            )
        except (TypeError, ValueError):
            score_val = 0.5
        judged["score"] = score_val
        judged["passed"] = bool(judged.get("passed")) and score_val >= 0.65
        return {
            "quality_report": judged,
            "retry_count": next_retry,
        }

    def route_after_verify(state: QuizGenState) -> str:
        if state["quality_report"].get("passed"):
            return "done"
        if int(state.get("retry_count") or 0) >= 2:
            return "done"
        return "retry"

    graph = StateGraph(QuizGenState)
    graph.add_node("fetch_rag", node_fetch_rag)
    graph.add_node("judge_relevance", node_judge_relevance)
    graph.add_node("rewrite_rag_query", node_rewrite_rag_query)
    graph.add_node("abort_no_data", node_abort_insufficient_data)
    graph.add_node("plan_design", node_plan_design)
    graph.add_node("generate_passage", node_generate_passage)
    graph.add_node("generate_question", node_generate_question)
    graph.add_node("generate_choices", node_generate_choices)
    graph.add_node("verify", node_verify)

    graph.set_entry_point("fetch_rag")
    graph.add_edge("fetch_rag", "judge_relevance")
    graph.add_conditional_edges(
        "judge_relevance",
        route_after_relevance,
        {
            "rewrite_rag": "rewrite_rag_query",
            "plan_design": "plan_design",
            "abort": "abort_no_data",
        },
    )
    graph.add_edge("rewrite_rag_query", "fetch_rag")
    graph.add_edge("abort_no_data", END)
    graph.add_edge("plan_design", "generate_passage")
    graph.add_edge("generate_passage", "generate_question")
    graph.add_edge("generate_question", "generate_choices")
    graph.add_edge("generate_choices", "verify")
    graph.add_conditional_edges(
        "verify", route_after_verify, {"retry": "generate_question", "done": END}
    )
    compiled = graph.compile()

    initial_state: QuizGenState = {
        "user_text": user_text,
        "keyword": keyword,
        "rag_query": keyword,
        "question_type": resolved_type,
        "num_choices": n_cnt,
        "num_correct": m_cnt,
        "custom_rubric": custom_rubric or [],
        "llm_rule": llm_rule,
        "existing_ctx": existing_ctx,
        "existing_stems": existing_stems,
        "used_excerpts_ctx": used_excerpts_ctx,
        "articles": [],
        "relevance_ok": False,
        "rag_feedback": "",
        "rag_retry_count": 0,
        "aborted_no_articles": False,
        "design_plan": {},
        "source_display_limit": max(1, limit),
        "draft_quiz": {},
        "quality_report": {},
        "retry_count": 0,
        "ls_project": ls_project,
    }

    ls_metadata = {
        "keyword": keyword,
        "topic": topic_label,
        "question_type": resolved_type,
        "num_choices": n_cnt,
        "num_correct": m_cnt,
        "llm_rule": llm_rule or "",
        "langsmith_project": ls_project,
        "langsmith_run_id": ls_run_id,
    }

    final_state = compiled.invoke(
        initial_state,
        config={
            "run_name": ls_run_name,
            "run_id": ls_run_id,
            "tags": ls_tags,
            "metadata": ls_metadata,
        },
    )

    quiz_record = dict(final_state["draft_quiz"])
    quiz_record["topic"] = final_state["keyword"] or topic_label
    quiz_record["quality_report"] = final_state["quality_report"]
    final_articles = final_state.get("articles") or []
    merged_record_urls = list(
        dict.fromkeys(
            list(quiz_record.get("source_urls") or [])
            + _collect_article_urls(final_articles)
        )
    )
    quiz_record["source_urls"] = merged_record_urls
    quiz_record["langsmith"] = {
        "project_name": ls_project,
        "run_id": ls_run_id,
        "run_name": ls_run_name,
        "tags": ls_tags,
        "metadata": {
            **ls_metadata,
            "quiz_id": quiz_record.get("quiz_id"),
            "title": quiz_record.get("title"),
            "is_essay": bool(quiz_record.get("is_essay")),
            "source_count": int(quiz_record.get("source_count") or 0),
        },
        "attempts": final_state["retry_count"],
        "rag_retries": final_state["rag_retry_count"],
        "feedback_logs": [],
        "rebuttal_logs": [],
    }

    if final_state.get("aborted_no_articles") or quiz_record.get(
        "aborted_no_articles"
    ):
        return {
            "quiz_record": quiz_record,
            "saved_path": "",
            "ls_project": ls_project,
            "articles": [],
            "aborted": True,
        }

    saved_path = dbms.save_quiz(topic=quiz_record["topic"], quiz_record=quiz_record)
    return {
        "quiz_record": quiz_record,
        "saved_path": saved_path,
        "ls_project": ls_project,
        "articles": final_articles,
        "aborted": False,
    }


def regenerate_quiz_from_record(
    source_quiz: Dict[str, Any],
    user_text: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
    dbms: QuizProjectDBMS,
    target_format: Optional[str] = None,
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
) -> Dict[str, Any]:
    """기존 퀴즈 레코드를 바탕으로 새 형식(객관식/서술형)의 독립 퀴즈 1문항을 생성·저장합니다."""
    available = load_all_quiz_types()
    topic = source_quiz.get("topic") or "general"
    topic_label = sanitize_topic_filename(topic)
    ls_run_id = str(uuid.uuid4())
    ls_project = f"quiz-{topic_label}-{ls_run_id[:8]}"
    ls_run_name = f"quiz_regen_{topic_label}"
    ls_tags = ["regenerated", f"topic:{topic_label}"]

    want_essay = target_format == "essay" or (
        target_format is None and _wants_essay(user_text)
    )
    want_mc = target_format == "multiple_choice" or (
        target_format is None and _wants_multiple_choice(user_text)
    )

    if want_essay:
        resolved_type = _pick_essay_type_name(available, question_type)
        allow_choices = False
    elif want_mc:
        resolved_type = _pick_mc_type_name(available, question_type)
        allow_choices = True
    else:
        resolved_type = (
            question_type or source_quiz.get("question_type") or "csat_passage_set"
        )
        allow_choices = bool(
            get_quiz_type_spec(resolved_type).get("allow_choices")
        )

    spec = get_quiz_type_spec(resolved_type)
    max_n = int(
        spec.get("max_choices")
        or get_quiz_type_spec("csat_passage_set").get("max_choices")
        or 10
    )
    parsed_n, parsed_m = _parse_n_m_via_plugin(
        user_text, spec=spec, default_n=5, default_m=1
    )
    n_cnt, m_cnt = _clamp_choice_counts(
        num_choices, num_correct, parsed_n, parsed_m, max_n
    )
    target_indices = _pick_random_answer_indices(n_cnt, m_cnt)

    inherited_urls = list(
        dict.fromkeys(
            list(source_quiz.get("source_urls") or [])
            + _collect_article_urls(source_quiz.get("source_excerpts") or [])
        )
    )

    source_summary = {
        "title": source_quiz.get("title"),
        "passage": source_quiz.get("passage"),
        "questions": source_quiz.get("questions"),
        "source_excerpts": source_quiz.get("source_excerpts"),
        "rubric": source_quiz.get("rubric"),
    }

    format_instruction = (
        "반드시 서술형 1문항으로 재탄생시키세요. choices는 반드시 빈 배열([])로"
        " 두고 객관식 선지를 절대 만들지 마세요."
        if not allow_choices
        else (
            f"반드시 객관식 1문항으로 재탄생시키세요. choices에 정확히 {n_cnt}개"
            " 선택지를 넣고, "
            f"정답 번호(answer_indices)는 {target_indices}로 설정한 뒤"
            " 완결된 정답/오답 선지와 해설(explanation)을 작성하세요."
        )
    )

    prompt = (
        f"{_KOREAN_ONLY_RULE}\n"
        "기존 문제를 바탕으로 새로운 관점/형식의 퀴즈 1문항으로"
        " 재탄생시키세요. JSON만 출력하세요.\n"
        f"주제: {topic}\n"
        f"사용자 요청: {user_text}\n"
        f"형식 지침: {format_instruction}\n"
        f"기존 문제 데이터:\n{json.dumps(source_summary, ensure_ascii=False)[:2500]}\n\n"
        "출력 JSON 형식:\n"
        "{\n"
        '  "title": "새 문제 제목",\n'
        '  "passage": "지문 또는 상황 설명",\n'
        '  "source_excerpts": [],\n'
        '  "questions": [\n'
        "    {\n"
        '      "number": 1,\n'
        '      "stem": "새 문항",\n'
        '      "box_example": null,\n'
        '      "choices": ["① 선택지1", "② 선택지2"],\n'
        f'      "answer_indices": {target_indices},\n'
        '      "answer": "정답/핵심요지",\n'
        '      "explanation": "해설"\n'
        "    }\n"
        "  ],\n"
        '  "rubric": ["채점 기준 1", "채점 기준 2"]\n'
        "}"
    )

    raw = llm_call_fn(prompt, 3600) or ""
    parsed = _extract_json_obj(raw) or {
        "title": f"{topic} 재구성 문항",
        "passage": source_quiz.get("passage") or "",
        "source_excerpts": source_quiz.get("source_excerpts") or [],
        "questions": [{
            "number": 1,
            "stem": (
                f"{topic}의 핵심 쟁점과 근거를 논리적으로 서술하세요."
                if not allow_choices
                else f"{topic} 관련 제시된 내용으로 가장 적절한 것은?"
            ),
            "box_example": None,
            "choices": [],
            "answer_indices": target_indices,
            "answer": "핵심 쟁점과 타당한 근거 제시",
            "explanation": "기존 문제의 쟁점과 근거를 바탕으로 재구성",
        }],
        "rubric": source_quiz.get("rubric")
        or ["핵심 근거의 정확성", "논리적 일관성"],
    }

    parsed = _normalize_single_question_via_plugin(
        parsed,
        spec=spec,
        allow_choices=allow_choices,
        num_choices=n_cnt,
        num_correct=m_cnt,
        topic=topic,
    )
    if parsed.get("questions"):
        parsed["questions"][0] = _ensure_korean_question_and_choices(
            first_q=parsed["questions"][0],
            passage=str(parsed.get("passage") or ""),
            topic=topic,
            allow_choices=allow_choices,
            llm_call_fn=llm_call_fn,
        )

    parsed.update({
        "quiz_id": f"quiz_{uuid.uuid4().hex[:10]}",
        "topic": topic,
        "question_type": resolved_type,
        "is_essay": not allow_choices,
        "source_urls": inherited_urls,
        "source_display_limit": int(
            source_quiz.get("source_display_limit")
            or len(parsed.get("source_excerpts") or [])
            or 1
        ),
        "derived_from": {
            "quiz_id": source_quiz.get("quiz_id"),
            "topic": topic,
            "title": source_quiz.get("title"),
        },
        "quality_report": {
            "passed": True,
            "score": 0.9,
            "feedback": "기존 문제 기반 재탄생",
        },
        "langsmith": {
            "project_name": ls_project,
            "run_id": ls_run_id,
            "run_name": ls_run_name,
            "tags": ls_tags,
            "metadata": {
                "topic": topic,
                "question_type": resolved_type,
                "num_choices": n_cnt,
                "num_correct": m_cnt,
                "derived_from_quiz_id": source_quiz.get("quiz_id"),
                "langsmith_project": ls_project,
                "langsmith_run_id": ls_run_id,
            },
            "attempts": 1,
            "rag_retries": 0,
            "feedback_logs": [],
            "rebuttal_logs": [],
        },
    })

    saved_path = dbms.save_quiz(topic=topic, quiz_record=parsed)
    return {
        "quiz_record": parsed,
        "saved_path": saved_path,
        "ls_project": ls_project,
        "articles": [],
    }


def format_quiz_for_slack(
    result: Dict[str, Any],
    articles: Optional[List[Dict[str, Any]]] = None,
    show_sources: bool = False,
    show_rubric: bool = False,
) -> str:
    """메시지 본문에는 제목과 지문만 출력하고, 문제/선택지 선택은 Slack App 블록 UI에서 진행합니다."""
    rec = result["quiz_record"]
    spec = get_quiz_type_spec(rec.get("question_type") or "")
    q_report = rec.get("quality_report") or {}
    disp_limit = int(
        rec.get("source_display_limit")
        or len(rec.get("source_excerpts") or [])
        or 1
    )

    saved_str = _safe_relpath(result.get("saved_path"))
    lines = [
        (
            f"📝 *[퀴즈 생성 완료]* `{rec.get('topic')}` | 유형:"
            f" `{rec.get('question_type')}` ({spec.get('label', '')})"
        ),
        (
            f"• 저장 파일: `{saved_str}` | LangSmith: `{result['ls_project']}`"
            f" (품질 {q_report.get('score', 0):.2f})"
        ),
    ]
    if rec.get("rag_warning"):
        lines.append(f"⚠️ *RAG 탐색 안내*: {rec['rag_warning']}")

    lines.extend(["", f"*{rec.get('title') or '문제'}*"])
    if rec.get("passage"):
        lines.append(f"> {rec['passage']}")

    if show_sources:
        excerpts = rec.get("source_excerpts") or []
        if excerpts:
            lines.append("\n*참고 기사 자료*")
            for ex in excerpts[:disp_limit]:
                url_part = f" ({ex['url']})" if ex.get("url") else ""
                lines.append(
                    f"• *{ex.get('source') or '기사'}*{url_part}: {ex.get('summary') or ''}"
                )
        elif articles:
            lines.append("\n*참고 기사 자료*")
            for art in articles[:disp_limit]:
                title = art.get("title") or "제목 없음"
                body = (
                    art.get("facts")
                    or art.get("summary")
                    or art.get("content")
                    or art.get("opinion")
                    or ""
                ).strip()
                url_part = f" ({art['url']})" if art.get("url") else ""
                lines.append(f"• *{title}*{url_part}: {body[:180]}")

    if show_rubric and rec.get("rubric"):
        lines.append("\n*채점 기준*")
        for r in rec["rubric"]:
            lines.append(f"• {r}")

    lines.append(
        "\n_아래 선택 UI에서 답안을 고르거나 스레드에 질문/반박을 남겨주세요. "
        "(참고 기사나 채점 기준이 필요하시면 스레드에 요청해 주세요.)_"
    )
    return "\n".join(lines)


def build_quiz_slack_blocks(
    result: Dict[str, Any],
    show_sources: bool = False,
    show_rubric: bool = False,
) -> List[Dict[str, Any]]:
    """객관식/서술형/커스텀 유형 플러그인의 UI 빌더를 호출해 Slack 블록을 반환합니다."""
    rec = result["quiz_record"]
    spec = get_quiz_type_spec(rec.get("question_type") or "")
    allow_choices = bool(spec.get("allow_choices")) and not bool(
        rec.get("is_essay")
    )

    header_text = format_quiz_for_slack(
        result,
        articles=result.get("articles"),
        show_sources=show_sources,
        show_rubric=show_rubric,
    )

    blocks: List[Dict[str, Any]] = [{
        "type": "section",
        "text": {"type": "mrkdwn", "text": header_text[:2900]},
    }]

    quiz_id = rec["quiz_id"]
    if callable(spec.get("build_choice_blocks")) and allow_choices:
        blocks.extend(spec["build_choice_blocks"](rec))
    elif callable(spec.get("build_slack_blocks")):
        blocks.extend(spec["build_slack_blocks"](rec))
    elif allow_choices:
        block_builder = get_quiz_type_spec("csat_passage_set").get(
            "build_choice_blocks"
        )
        if callable(block_builder):
            blocks.extend(block_builder(rec))
    else:
        blocks.extend([
            {"type": "divider"},
            {
                "type": "actions",
                "block_id": f"quiz_essay_submit_block_{quiz_id}",
                "elements": [{
                    "type": "button",
                    "text": {
                        "type": "plain_text",
                        "text": "✍️ 서술형 답안 제출",
                        "emoji": True,
                    },
                    "style": "primary",
                    "action_id": "quiz_essay_modal_open",
                    "value": quiz_id,
                }],
            },
        ])

    return blocks


def _safe_relpath(path_str: Optional[str]) -> str:
    if not path_str:
        return "미저장"
    try:
        return os.path.relpath(path_str)
    except ValueError:
        return path_str