from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

import numpy as np

from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from QUIZ.rag.quiz_semantic_classifier import _embed_normalized

DEFAULT_RUBRIC: List[str] = [
    "핵심 쟁점과 근거를 정확히 제시했는가",
    "자료/기사 사실과 모순되는 주장이 없는가",
    "주장·비교·판단의 논리적 일관성이 있는가",
]

MC_KEYWORDS = ("객관식", "선지", "지선다", "선택지", "사지선다", "오지선다", "육지선다")
ESSAY_KEYWORDS = ("서술형", "주관식", "논술형")

QUIZ_AXES: List[Dict[str, str]] = [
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

KOREAN_ONLY_RULE = (
    "언어 규칙: 모든 출력(제목, 지문, 문항 stem, 선택지 choices, 정답,"
    " 해설, 채점 기준)은 반드시 자연스러운 한국어로만 작성하세요. 영어"
    " 문장이나 영문 선지로 출력하지 마세요(고유명사·약어만 예외)."
    " 모든 문장과 선택지는 중간에 끊기지 않고 문법적으로 완결되게 작성하세요."
)
QUIZ_TYPE_PROMPTS: Dict[str, Dict[str, Any]] = {
    "ox_quiz": {
        "label": "OX 진위 판별형",
        "is_essay": False,
        "default_choices": ["O (참)", "X (거짓)"],
        "rule": (
            "지문과 자료의 사실 관계에 근거해 참/거짓(O/X)을 판별하는 문항을 출제하세요. "
            "진술문은 명확한 사실·인과관계를 담아 작성하고, choices에는 ['O (참)', 'X (거짓)']를 넣으며, "
            "정답(O 또는 X)과 지문 근거 기반 해설을 포함하세요."
        ),
    },
    "multi_perspective": {
        "label": "관점 비교 서술형",
        "is_essay": True,
        "default_choices": [],
        "rule": (
            "서로 다른 입장·관점·이해관계자의 시각이나 장단점을 비교·대조하여 논술하는 서술형 문항을 출제하세요. "
            "단순 요약이 아니라 '비교 기준(비용, 리스크, 실현 가능성, 파급효과 등)'을 명시해 "
            "두 관점 이상의 차이와 한계를 함께 서술하도록 유도하세요. choices는 반드시 []로 두세요."
        ),
    },
    "fill_in_the_blank": {
        "label": "빈칸 추론형",
        "is_essay": True,
        "default_choices": [],
        "rule": (
            "핵심 개념·용어·원리·조건이 들어갈 자리(예: `( 괄호 )` 또는 `____`)를 빈칸으로 두고 "
            "문맥상 알맞은 내용을 추론해 적도록 출제하세요. 빈칸 위치가 문항이나 제시문에 명확히 드러나야 하며, "
            "정답과 추론 근거 해설을 작성하세요."
        ),
    },
    "short_answer": {
        "label": "단답형 주관식",
        "is_essay": True,
        "default_choices": [],
        "rule": (
            "핵심 용어, 개념명, 정책·기술명, 수치 등 명확한 단답으로 답할 수 있는 주관식 문항을 출제하세요. "
            "모호한 장문 대신 핵심 정답과 인정 가능한 표현, 근거 해설을 제시하세요."
        ),
    },
    "essay": {
        "label": "일반 서술형",
        "is_essay": True,
        "default_choices": [],
        "rule": (
            "핵심 쟁점의 원인, 구조적 맥락, 한계 및 대응 방안을 논리적으로 서술하는 문항을 출제하세요. "
            "choices는 반드시 []로 두세요."
        ),
    },
    "multiple_choice": {
        "label": "객관식 선지형",
        "is_essay": False,
        "default_choices": [],
        "rule": (
            "지문과 자료를 바탕으로 정오를 판별하는 객관식 문항을 출제하고, "
            "명시된 정답 번호와 개수에 맞춰 완결된 선택지들을 구성하세요."
        ),
    },
}


def get_quiz_type_prompt_spec(question_type: Optional[str]) -> Dict[str, Any]:
    key = str(question_type or "multiple_choice").strip()
    return QUIZ_TYPE_PROMPTS.get(key) or QUIZ_TYPE_PROMPTS["multiple_choice"]

class QuizGenState(TypedDict, total=False):
    user_text: str
    keyword: Optional[str]
    rag_query: Optional[str]
    storage_mode: str
    question_type: Optional[str]
    data_dict: Optional[Dict[str, Any]]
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


def extract_json_obj(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        raw = "\n".join(
            (x.get("text", "") if isinstance(x, dict) else str(x)) for x in raw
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


def collect_article_urls(articles: List[Dict[str, Any]]) -> List[str]:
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


def strip_raw_article_dump(text: str) -> str:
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


def build_natural_passage_fallback(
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
        clean_body = strip_raw_article_dump(str(raw_body))
        if clean_body:
            parts.append(clean_body)
    joined = " ".join(parts).strip()
    if joined:
        return joined[:2200]
    return f"{topic or '해당 주제'}와 관련된 최근 동향과 주요 쟁점을 종합적으로 살펴볼 필요가 있다."


def is_mostly_english_text(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return False
    hangul_cnt = len(re.findall(r"[가-힣]", s))
    alpha_cnt = len(re.findall(r"[A-Za-z]", s))
    return hangul_cnt < 3 and alpha_cnt >= 15


def ensure_korean_question_and_choices(
    first_q: Dict[str, Any],
    passage: str,
    topic: str,
    allow_choices: bool,
    llm_call_fn: Callable[[str, int], Optional[str]],
) -> Dict[str, Any]:
    q = dict(first_q)
    stem = str(q.get("stem") or "")
    choices = list(q.get("choices") or [])
    explanation = str(q.get("explanation") or "")

    needs_ko = is_mostly_english_text(stem) or is_mostly_english_text(explanation)
    if allow_choices and not needs_ko:
        needs_ko = any(is_mostly_english_text(c) for c in choices)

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
    parsed = extract_json_obj(llm_call_fn(prompt, 3200)) or {}
    if parsed.get("stem") and not is_mostly_english_text(parsed["stem"]):
        q["stem"] = str(parsed["stem"]).strip()
    if (
        allow_choices
        and isinstance(parsed.get("choices"), list)
        and parsed["choices"]
    ):
        q["choices"] = parsed["choices"]
    if parsed.get("explanation") and not is_mostly_english_text(
        parsed["explanation"]
    ):
        q["explanation"] = str(parsed["explanation"]).strip()
    return q


def collect_existing_history(
    dbms: QuizProjectDBMS, keyword: Optional[str], limit: int = 20
) -> Tuple[str, List[str], str]:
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


def articles_to_context(
    articles: List[Dict[str, Any]], max_items: Optional[int] = None
) -> str:
    if not articles:
        return "(저장된 자료 중 요청 주제와 직접 일치하는 항목이 부족합니다.)"
    sliced = articles[:max_items] if max_items and max_items > 0 else articles
    lines = []
    for idx, article in enumerate(sliced, 1):
        source = article.get("source") or article.get("press") or "자료"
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