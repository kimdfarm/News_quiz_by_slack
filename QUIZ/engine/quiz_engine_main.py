from __future__ import annotations

import json
import os
import random
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from langgraph.graph import END, StateGraph

from QUIZ.engine.engine_common import (
    DEFAULT_RUBRIC,
    KOREAN_ONLY_RULE,
    QUIZ_AXES,
    QuizGenState,
    articles_to_context,
    build_natural_passage_fallback,
    collect_article_urls,
    collect_existing_history,
    ensure_korean_question_and_choices,
    extract_json_obj,
    is_mostly_english_text,
    is_too_similar_to_existing,
    strip_raw_article_dump,
)
from QUIZ.engine.engine_essay import (
    build_essay_and_finalize,
    clean_essay_stem,
    pick_essay_type_name,
    wants_essay,
)
from QUIZ.engine.engine_multiple_choice import (
    build_mc_choices_and_finalize,
    clamp_choice_counts,
    clean_mc_stem,
    detect_quiz_template_type,
    has_truncated_or_invalid_choice_text,
    parse_n_m_via_plugin,
    pick_mc_type_name,
    pick_random_answer_indices,
    wants_multiple_choice,
)
from QUIZ.engine.engine_fill_blank import build_fill_blank_and_finalize
from QUIZ.engine.engine_multi_perspective import build_multi_perspective_and_finalize
from QUIZ.engine.engine_ox import build_ox_and_finalize
from QUIZ.engine.engine_short_answer import build_short_answer_and_finalize
from QUIZ.rag.hybrid_rag_store import get_rag_store, normalize_storage_mode
from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS, sanitize_topic_filename
from QUIZ.rag.quiz_semantic_classifier import classify_articles_flow
from QUIZ.sources.base import get_active_quiz_source, normalize_source_document
from QUIZ.types import get_quiz_type_names, get_quiz_type_spec, load_all_quiz_types

load_all_quiz_types()
QUIZ_TYPES = get_quiz_type_names()


def _build_title_project_name(
    *,
    title: Optional[str] = None,
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    fallback: Optional[str] = None,
) -> str:
    """퀴즈 title을 최우선으로 사용해 읽기 쉬운 LangSmith project_name을 생성합니다."""
    raw = (
        str(title or "").strip()
        or str(topic or "").strip()
        or str(quiz_id or "").strip()
        or str(fallback or "").strip()
        or "quiz-project"
    )
    cleaned = re.sub(r"\s+", "-", raw).strip("-")
    cleaned = re.sub(r"[^0-9A-Za-z가-힣._-]", "", cleaned)
    return cleaned[:100] or "quiz-project"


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

    if wants_multiple_choice(user_text, llm_call_fn=llm_call_fn):
        return pick_mc_type_name(available, requested_type)

    if wants_essay(user_text):
        return pick_essay_type_name(available, requested_type)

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
    parsed = extract_json_obj(llm_call_fn(prompt, 3200))
    picked = (parsed or {}).get("question_type")
    if picked in available:
        return picked
    return pick_mc_type_name(available)


def _prettify_topic_from_title(
    current_topic: Optional[str],
    title: Optional[str],
    fallback_type: str,
) -> str:
    clean_title = re.sub(r"\s+", " ", str(title or "")).strip()
    clean_topic = str(current_topic or "").strip()

    is_unfriendly = (
        not clean_topic
        or clean_topic.startswith("random_")
        or clean_topic in {"핵심_쟁점", "핵심 쟁점", "general", "AUTO"}
    )
    if clean_title and is_unfriendly:
        return clean_title[:40].rstrip(" .,:;·-")
    return clean_topic or clean_title or f"{fallback_type} 퀴즈"


def _shrink_articles_randomly(
    articles: List[Dict[str, Any]],
    *,
    force_min: int = 1,
    force_max: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """보유 자료 수를 임의/랜덤하게 줄여서 새로운 부분집합을 반환합니다."""
    pool = [a for a in (articles or []) if isinstance(a, dict)]
    if not pool:
        return []
    if len(pool) == 1:
        return list(pool)

    upper = len(pool) - 1 if force_max is None else max(force_min, min(force_max, len(pool) - 1))
    lower = max(1, min(force_min, upper))
    target_k = random.randint(lower, upper)
    return random.sample(pool, k=target_k)


def generate_and_save_quiz_with_graph(
    user_text: str,
    fetch_articles_fn: Optional[Callable[..., List[Dict[str, Any]]]],
    llm_call_fn: Callable[[str, int], Optional[str]],
    dbms: QuizProjectDBMS,
    keyword: Optional[str] = None,
    question_type: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
    llm_rule: Optional[str] = None,
    limit: int = 4,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    storage_mode: str = "sqlite",
    auto_postprocess: bool = True,
    retitle_to_own_file: bool = False,
) -> Dict[str, Any]:
    active_mode = normalize_storage_mode(storage_mode)
    resolved_type = _infer_type_with_llm(user_text, question_type, llm_call_fn)
    type_spec = get_quiz_type_spec(resolved_type)
    max_n = int(
        type_spec.get("max_choices")
        or get_quiz_type_spec("csat_passage_set").get("max_choices")
        or 10
    )
    parsed_n, parsed_m = parse_n_m_via_plugin(
        user_text, spec=type_spec, default_n=5, default_m=1
    )
    n_cnt, m_cnt = clamp_choice_counts(
        num_choices, num_correct, parsed_n, parsed_m, max_n
    )

    topic_label = sanitize_topic_filename(keyword or resolved_type)
    ls_run_id = str(uuid.uuid4())
    initial_ls_project = _build_title_project_name(
        title=keyword,
        topic=topic_label,
        fallback=resolved_type,
    )
    ls_run_name = f"quiz_gen_{initial_ls_project}"[:80]
    ls_tags = ["generated", resolved_type, f"topic:{topic_label}", f"db:{active_mode}"]

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = initial_ls_project

    existing_ctx, existing_stems, used_excerpts_ctx = collect_existing_history(
        dbms=dbms, keyword=keyword, limit=20
    )

    def _resolve_essay_and_choices_flag(
        state: QuizGenState, spec: Dict[str, Any]
    ) -> Tuple[bool, bool]:
        plan = state.get("design_plan") or {}
        if wants_multiple_choice(state["user_text"], llm_call_fn=llm_call_fn):
            return False, True
        if wants_essay(state["user_text"]):
            return True, False
        is_essay = bool(plan.get("is_essay"))
        allow_choices = bool(spec.get("allow_choices")) and not is_essay
        return is_essay, allow_choices

    def node_fetch_rag(state: QuizGenState) -> Dict[str, Any]:
        query = state.get("rag_query") or state.get("keyword") or ""
        req_limit = max(limit * 6, 24)
        mode_in_state = normalize_storage_mode(state.get("storage_mode") or active_mode)
        raw_items: List[Dict[str, Any]] = []

        if callable(fetch_articles_fn):
            try:
                raw_items = (
                    fetch_articles_fn(
                        keyword=query or None,
                        limit=req_limit,
                        query_text=state.get("user_text") or "",
                        storage_mode=mode_in_state,
                    )
                    or []
                )
            except TypeError:
                try:
                    raw_items = fetch_articles_fn(query or None, req_limit) or []
                except TypeError:
                    raw_items = fetch_articles_fn() or []

        if not raw_items:
            provider = get_active_quiz_source()
            if provider is not None:
                raw_items = provider.fetch(
                    keyword=query or None,
                    query_text=state.get("user_text") or query,
                    limit=req_limit,
                )

        if not raw_items:
            try:
                store = get_rag_store(storage_mode=mode_in_state)
                raw_items = store.hybrid_search(
                    query_text=state.get("user_text") or query or "핵심 쟁점",
                    keyword=query or None,
                    top_k=req_limit,
                )
            except Exception:
                raw_items = []

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_items or []):
            norm = normalize_source_document(
                item,
                default_source=query or mode_in_state,
                default_category=query or "일반",
                idx=idx,
            )
            if norm is not None:
                normalized.append(norm)

        random.shuffle(normalized)
        return {"articles": normalized}

    def node_judge_relevance(state: QuizGenState) -> Dict[str, Any]:
        target_topic = (state.get("keyword") or "").strip()
        articles = list(state.get("articles") or [])
        retry_cnt = int(state.get("rag_retry_count") or 0)

        if not articles:
            return {
                "relevance_ok": False,
                "rag_retry_count": retry_cnt + 1,
                "rag_feedback": (
                    f"확보된 자료는 '{target_topic or '요청 주제'}'에 대한 문제를 만들기"
                    " 부족합니다. 다른 주제나 데이터를 더 확보해 주세요."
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
            auto_kw = random.choice(words) if words else "핵심_쟁점"
            return {
                "keyword": auto_kw,
                "articles": picked,
                "relevance_ok": True,
                "rag_feedback": "",
            }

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
            "제공된 후보 자료 목록에서 요청 주제와 관련이 있거나 출제 소재로"
            " 활용할 수 있는 항목 idx를 다양하게 고르세요.\n"
            f"요청 주제: {target_topic}\n"
            f"사용자 요청: {state['user_text'][:120]}\n"
            "명백한 무관 항목만 제외하고 JSON만 출력하세요: "
            '{"indices": [0, 1, 2], "reason": "짧은 사유"}\n'
            f"{json.dumps(compact, ensure_ascii=False)}"
        )

        parsed = extract_json_obj(llm_call_fn(prompt, 3200)) or {}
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
                f"확보된 자료는 '{target_topic}'에 대한 문제를 만들기 부족합니다. "
                "다른 주제나 데이터를 더 확보해 주세요."
            ),
        }

    def node_rewrite_rag_query(state: QuizGenState) -> Dict[str, Any]:
        prev_q = state.get("rag_query") or state.get("keyword") or ""
        prompt = (
            "이전 하이브리드 RAG 검색에서 주제와 맞는 자료를 찾지 못했습니다.\n"
            "의미·키워드 검색에 쓸 핵심 대체 검색어 1개만 JSON으로 제안하세요.\n"
            '{"next_query": "대체검색어"}\n'
            f"원래 주제: {state.get('keyword')} | 이전 검색어: {prev_q}"
        )
        parsed = extract_json_obj(llm_call_fn(prompt, 3200)) or {}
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
            f"확보된 자료는 '{topic}'에 대한 문제를 만들기 부족합니다."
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

        if wants_multiple_choice(state["user_text"], llm_call_fn=llm_call_fn):
            is_essay = False
        elif wants_essay(state["user_text"]):
            is_essay = True
        else:
            is_essay = bool(spec.get("is_essay")) or (
                not bool(spec.get("allow_choices"))
            )

        st_n, st_m = clamp_choice_counts(
            state.get("num_choices"),
            state.get("num_correct"),
            n_cnt,
            m_cnt,
            max_n,
        )
        target_indices = pick_random_answer_indices(st_n, st_m)

        avail_cnt = len(articles)
        titles_preview = [
            f"{i + 1}. [{a.get('source') or a.get('press') or '자료'}] {a.get('title') or ''}"
            for i, a in enumerate(articles[:8])
        ]

        shuffled_axes = list(QUIZ_AXES)
        random.shuffle(shuffled_axes)
        picked_axis = shuffled_axes[0]
        existing_ctx_str = state.get("existing_ctx") or ""
        for ax in shuffled_axes:
            if ax["name"] not in existing_ctx_str:
                picked_axis = ax
                break

        prompt = (
            "당신은 출제 전략을 설계하는 LangGraph 설계자입니다.\n"
            f"{KOREAN_ONLY_RULE}\n"
            "확보된 자료 수, 문제 유형, 그리고 이전 문제들과 차별화되는 출제 축을 반영해"
            " 반영할 자료 수(display_article_count)와 출제 각도(angle)를 JSON으로"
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
            + "확보된 자료 목록:\n"
            + ("\n".join(titles_preview) if titles_preview else "(없음)")
        )
        parsed = extract_json_obj(llm_call_fn(prompt, 3200)) or {}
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
        ctx = articles_to_context(ordered_articles, max_items=disp_limit)
        flow_outline = flow_info["flow_outline"]
        plan = state.get("design_plan") or {}
        rag_warn = state.get("rag_feedback") or ""
        used_excerpts = state.get("used_excerpts_ctx") or ""

        collected_urls = collect_article_urls(ordered_articles) or collect_article_urls(
            used_slice
        )

        prompt = (
            f"{KOREAN_ONLY_RULE}\n"
            f"주제 키워드: {state.get('keyword')}\n"
            f"출제 축 및 각도: {plan.get('axis', '')} / {plan.get('angle', '')}\n"
            f"글 전개 흐름: {flow_outline}\n"
            + (
                "이미 퀴즈에 활용된 발췌 요약(가능한 한 겹치지 않는 팩트·세부"
                f" 내용을 우선 반영):\n{used_excerpts}\n"
                if used_excerpts
                else ""
            )
            + f"참고 자료 ({disp_limit}건):\n{ctx}\n\n"
            "참고 자료들의 사실과 관점을 하나의 자연스러운 비문학 지문(passage)으로"
            " 통합 작성하세요.\n"
            "- 참고 자료에 명시된 사실·주체·출처만 사용하고, 자료에 없는 보도 관계나"
            " 외부 사실을 임의로 지어내지 마세요.\n"
            "- 여러 자료의 내용이 서로 다른 대상·사건을 다루는 경우, 각 주체와"
            " 핵심 내용을 혼동하지 않도록 구분해 서술하세요.\n"
            "- '[1]', '사실:', '관점(비판):' 같은 요약 태그나 번호 목록을"
            " 절대 쓰지 마세요.\n"
            "- 도입 → 전개 → 쟁점/한계 → 정리의 흐름이 자연스럽게 이어지는"
            " 문단형 지문으로 작성하고, 마지막 문장까지 온점(.)으로 완결하세요.\n"
            + (f"참고 알림: {rag_warn}\n" if rag_warn else "")
            + "\n반드시 아래 JSON 형식으로만 출력하세요:\n"
            "{\n"
            '  "title": "문제 세트 제목",\n'
            '  "passage": "자연스럽게 이어지는 비문학 지문",\n'
            '  "source_excerpts": [\n'
            '    {"source": "출처/제목", "summary": "지문에 반영된 핵심 사실·관점"}\n'
            "  ]\n"
            "}"
        )

        raw = llm_call_fn(prompt, 3600) or ""
        parsed = extract_json_obj(raw) or {}
        excerpts = parsed.get("source_excerpts")
        if isinstance(excerpts, list):
            excerpts = excerpts[:disp_limit]
            for idx, ex in enumerate(excerpts):
                if (
                    isinstance(ex, dict)
                    and not ex.get("url")
                    and idx < len(collected_urls)
                ):
                    ex["url"] = collected_urls[idx]
        else:
            excerpts = []

        raw_passage = str(parsed.get("passage") or "").strip()
        if not raw_passage or "[1]" in raw_passage or "관점(" in raw_passage:
            cleaned_passage = (
                strip_raw_article_dump(raw_passage)
                or build_natural_passage_fallback(
                    ordered_articles,
                    str(state.get("keyword") or ""),
                )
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

        st_n, st_m = clamp_choice_counts(
            state.get("num_choices"),
            state.get("num_correct"),
            n_cnt,
            m_cnt,
            max_n,
        )
        target_indices = plan.get(
            "target_answer_indices"
        ) or pick_random_answer_indices(st_n, st_m)
        prev_feedback = (state.get("quality_report") or {}).get("feedback") or ""
        extra_rule = state.get("llm_rule") or ""
        rubric_list = state.get("custom_rubric") or DEFAULT_RUBRIC
        type_guide = (
            spec["build_guide"](rubric_list)
            if callable(spec.get("build_guide"))
            else ""
        )

        if q_type == "ox_quiz":
            q_rule = (
                "OX 퀴즈 1문항을 한국어로 출제하세요.\n"
                "1. 문항(stem)은 반드시 [배경 지문]에 명시된 사실·주체·행위·결과만"
                " 바탕으로 참/거짓을 가릴 수 있는 명확한 문장으로 작성하세요.\n"
                "2. 지문에 없는 목적, 동기, 배경, 외부 평가나 일반론을 임의로"
                " 덧붙이지 마세요.\n"
                "3. 거짓(X) 문항을 만들 때는 지문 속 주체·수치·사실·인과관계를"
                " 지문과 다르게 바꾸되, 지문과 무관한 엉뚱한 이야기를 지어내지"
                " 마세요.\n"
                "4. 해설(explanation)에는 지문의 어느 사실·근거로 O 또는 X인지"
                " 명확히 적으세요."
            )
        elif q_type == "fill_in_the_blank":
            q_rule = (
                "빈칸 추론 주관식 1문항을 한국어로 출제하세요.\n"
                "1. 문항(stem)에는 [배경 지문]의 맥락을 바탕으로 핵심 개념·용어·"
                " 조건·결과가 들어갈 빈칸 `(    )`을 두고 출제하세요.\n"
                "2. 빈칸의 정답(answer)은 반드시 [배경 지문]에 직접 제시되거나"
                " 지문 내용만으로 논리적으로 도출 가능한 표현으로 작성하세요.\n"
                "3. 지문에 없는 외부 사실이나 추측을 정답·해설에 끼워 넣지 말고,"
                " 해설(explanation)에 지문 근거를 명시하세요."
            )
        elif q_type == "short_answer":
            q_rule = (
                "단답형 주관식 1문항을 한국어로 출제하세요.\n"
                "1. 문항(stem)은 [배경 지문]에 명시된 핵심 용어·개념·주체·제도·"
                " 수치 등을 간결하게 묻도록 작성하세요.\n"
                "2. 모범 정답(answer)은 지문에 실제로 등장하는 용어·수치·사실에"
                " 딱 맞게 작성하고, 지문에 없는 내용을 임의로 지어내지 마세요.\n"
                "3. 해설(explanation)에 지문 내 근거를 간결히 정리하세요."
            )
        elif q_type == "multi_perspective":
            q_rule = (
                "관점 비교 문항 1개를 한국어로 출제하세요.\n"
                "1. 반드시 [배경 지문]에 나타난 관점·입장·주체 간 차이나 쟁점만을"
                " 바탕으로 비교·대조하도록 출제하세요.\n"
                "2. 지문에 등장하지 않는 제3의 입장이나 외부 주장을 사실처럼"
                " 지어내지 마세요.\n"
                "3. 모범 답안(answer)과 해설(explanation)에 지문 속 각 관점의"
                " 핵심 근거와 차이점을 반영하세요."
            )
        elif is_essay:
            q_rule = (
                "서술형 1문항을 한국어로 출제하세요. 반드시 제공된 [배경 지문]에"
                " 실제로 등장하는 주체·사건·근거만 바탕으로 문항(stem)을 만들고,"
                " 지문에 없는 보도나 관계를 사실처럼 전제하지 마세요.\n"
                "모범 답안 요지(answer), 해설(explanation), 그리고 총점과 항목별"
                " 배점·척도가 일치하는 채점 기준(rubric)을 작성하세요."
            )
        else:
            q_rule = (
                f"객관식 1문항의 질문 문장(stem)만 한국어로 작성하세요. "
                "stem에는 배경 지문 내용을 다시 쓰거나 '1. ... 2. ...' / '① ... ②"
                " ...' 형태의 선택지를 절대 포함하지 마세요. "
                "반드시 [배경 지문]에 근거한 내용만 출제하세요.\n"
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
            "기존 문제에 이미 쓰인 발췌 요약(가능한 한 다른 팩트·근거를"
            f" 활용):\n{state['used_excerpts_ctx']}\n"
            if state.get("used_excerpts_ctx")
            else ""
        )

        prompt = (
            f"{KOREAN_ONLY_RULE}\n"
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
        parsed = extract_json_obj(raw) or {}

        if is_essay:
            cleaned_stem = clean_essay_stem(
                str(parsed.get("stem") or ""), topic=str(state.get("keyword") or "")
            )
        else:
            cleaned_stem = clean_mc_stem(
                spec=spec,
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
        q_item = ensure_korean_question_and_choices(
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

        if q_type == "ox_quiz":
            return {"draft_quiz": build_ox_and_finalize(state, draft, active_mode, DEFAULT_RUBRIC)}
        if q_type == "multi_perspective":
            return {"draft_quiz": build_multi_perspective_and_finalize(state, draft, active_mode)}
        if q_type == "fill_in_the_blank":
            return {"draft_quiz": build_fill_blank_and_finalize(state, draft, active_mode)}
        if q_type == "short_answer":
            return {"draft_quiz": build_short_answer_and_finalize(state, draft, active_mode)}

        _, allow_choices = _resolve_essay_and_choices_flag(state, spec)
        if not allow_choices:
            finalized_essay = build_essay_and_finalize(
                state=state,
                draft=draft,
                q_type=q_type,
                spec=spec,
                active_mode=active_mode,
                default_rubric=DEFAULT_RUBRIC,
            )
            return {"draft_quiz": finalized_essay}

        finalized_mc = build_mc_choices_and_finalize(
            state=state,
            draft=draft,
            q_type=q_type,
            spec=spec,
            active_mode=active_mode,
            default_n=n_cnt,
            default_m=m_cnt,
            max_n=10,
            llm_call_fn=llm_call_fn,
        )
        return {"draft_quiz": finalized_mc}

    def node_verify(state: QuizGenState) -> Dict[str, Any]:
        quiz = state["draft_quiz"]
        q_type = quiz.get("question_type") or resolved_type
        spec = get_quiz_type_spec(q_type)
        next_retry = int(state.get("retry_count") or 0) + 1

        q_list = quiz.get("questions") or []
        first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
        stem_text = str(first_q.get("stem") or "").strip()
        choices_list = first_q.get("choices") or []

        if is_mostly_english_text(stem_text) or any(
            is_mostly_english_text(c) for c in choices_list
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
            has_truncated_or_invalid_choice_text(str(c or "")) for c in choices_list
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
            f"{KOREAN_ONLY_RULE}\n"
            f"요청 주제: {state['keyword']} | 유형: {q_type} |"
            f" is_essay: {quiz.get('is_essay')}\n"
            f"사용자 원문: {state['user_text']}\n"
            "검증 항목:\n"
            "1. 서술형(is_essay=true)인데 선지형/객관식 문항처럼 구성되었거나"
            " 지문과 모순되는 점이 없는가?\n"
            "2. 객관식(is_essay=false)인데 선택지(choices)가 누락되거나 중간에 잘렸거나"
            " 정답 번호가 비어있지 않은가?\n"
            "3. 문항(stem)과 해설(explanation)이 지문(passage)에 없는 보도·주체·사실을"
            " 사실처럼 단정하거나 지문과 충돌하지 않는가?\n"
            "4. 채점 기준(rubric)의 배점과 평가 척도가 서로 모순되지 않고 문항 요구와"
            " 맞물리는가?\n"
            "검증 대상 JSON:\n"
            f"{json.dumps(sanitized_for_judge, ensure_ascii=False)[:3000]}\n\n"
            '출력 형식: {"passed": true, "score": 0.9, "feedback": "개선점 또는'
            ' 양호"}'
        )
        raw = llm_call_fn(judge_prompt, 3200)
        judged = extract_json_obj(raw)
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

    def node_shrink_articles(state: QuizGenState) -> Dict[str, Any]:
        current_articles = list(state.get("articles") or [])
        shrink_cnt = int(state.get("shrink_retry_count") or 0) + 1

        if shrink_cnt == 1:
            reduced = _shrink_articles_randomly(current_articles, force_min=1, force_max=2)
        else:
            reduced = _shrink_articles_randomly(current_articles, force_min=1, force_max=1)

        if not reduced and current_articles:
            reduced = [random.choice(current_articles)]

        prev_fb = str((state.get("quality_report") or {}).get("feedback") or "").strip()
        updated_fb = (
            f"{prev_fb} | 자료 수를 {len(current_articles)}개에서 {len(reduced)}개로 "
            "줄여 핵심 근거만 남겼으니 지문과 문항을 다시 구성하세요."
        ).strip(" |")

        return {
            "articles": reduced,
            "source_display_limit": len(reduced),
            "shrink_retry_count": shrink_cnt,
            "quality_report": {
                **(state.get("quality_report") or {}),
                "passed": False,
                "feedback": updated_fb,
            },
        }

    def route_after_verify(state: QuizGenState) -> str:
        if (state.get("quality_report") or {}).get("passed"):
            return "done"

        retry_cnt = int(state.get("retry_count") or 0)
        shrink_cnt = int(state.get("shrink_retry_count") or 0)
        articles = list(state.get("articles") or [])
        fb_low = str((state.get("quality_report") or {}).get("feedback") or "").lower()

        should_shrink = (
            len(articles) > 1
            and shrink_cnt < 2
            and (
                retry_cnt >= 1
                or any(k in fb_low for k in ("산만", "모순", "불일치", "부족", "중복", "관점", "비교"))
            )
        )
        if should_shrink:
            return "shrink"

        if retry_cnt >= 2:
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
    graph.add_node("shrink_articles", node_shrink_articles)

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
        "verify",
        route_after_verify,
        {
            "shrink": "shrink_articles",
            "retry": "generate_question",
            "done": END,
        },
    )
    graph.add_edge("shrink_articles", "generate_passage")
    compiled = graph.compile()

    initial_state: QuizGenState = {
        "user_text": user_text,
        "keyword": keyword,
        "rag_query": keyword,
        "storage_mode": active_mode,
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
        "ls_project": initial_ls_project,
    }

    ls_metadata = {
        "keyword": keyword,
        "topic": topic_label,
        "storage_mode": active_mode,
        "question_type": resolved_type,
        "num_choices": n_cnt,
        "num_correct": m_cnt,
        "llm_rule": llm_rule or "",
        "langsmith_project": initial_ls_project,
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

    quiz_record = dict(final_state.get("draft_quiz") or {})
    if not quiz_record.get("quiz_id"):
        quiz_record["quiz_id"] = f"quiz_{uuid.uuid4().hex[:10]}"
    resolved_topic = _prettify_topic_from_title(
        current_topic=quiz_record.get("topic") or final_state.get("keyword"),
        title=quiz_record.get("title"),
        fallback_type=resolved_type,
    )
    quiz_record["topic"] = resolved_topic
    quiz_record["storage_mode"] = active_mode
    quiz_record["quality_report"] = final_state["quality_report"]

    final_ls_project = _build_title_project_name(
        title=quiz_record.get("title"),
        topic=resolved_topic,
        quiz_id=quiz_record.get("quiz_id"),
        fallback=initial_ls_project,
    )
    final_ls_run_name = str(quiz_record.get("title") or ls_run_name).strip()[:80]
    os.environ["LANGCHAIN_PROJECT"] = final_ls_project

    final_articles = final_state.get("articles") or []
    merged_record_urls = list(
        dict.fromkeys(
            list(quiz_record.get("source_urls") or [])
            + collect_article_urls(final_articles)
        )
    )
    quiz_record["source_urls"] = merged_record_urls
    quiz_record["langsmith"] = {
        "project_name": final_ls_project,
        "run_id": ls_run_id,
        "run_name": final_ls_run_name,
        "tags": ls_tags,
        "metadata": {
            **ls_metadata,
            "topic": resolved_topic,
            "langsmith_project": final_ls_project,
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
            "ls_project": final_ls_project,
            "articles": [],
            "aborted": True,
        }

    saved_path = dbms.save_quiz(topic=resolved_topic, quiz_record=quiz_record)
    result: Dict[str, Any] = {
        "quiz_record": quiz_record,
        "saved_path": saved_path,
        "ls_project": final_ls_project,
        "articles": final_articles,
        "aborted": False,
    }

    if auto_postprocess:
        from QUIZ.storage.quiz_postprocess import postprocess_generated_quiz

        result = postprocess_generated_quiz(
            result,
            dbms=dbms,
            default_topic=quiz_record["topic"] or "AUTO",
            llm_call_fn=llm_call_fn,
            q_type=resolved_type,
            retitle_to_own_file=retitle_to_own_file,
        )
        post_rec = result.get("quiz_record") if isinstance(result, dict) else None
        if isinstance(post_rec, dict):
            synced_project = _build_title_project_name(
                title=post_rec.get("title"),
                topic=post_rec.get("topic"),
                quiz_id=post_rec.get("quiz_id"),
                fallback=final_ls_project,
            )
            post_rec.setdefault("langsmith", {})["project_name"] = synced_project
            post_rec["langsmith"]["run_name"] = str(post_rec.get("title") or final_ls_run_name).strip()[:80]
            post_rec["langsmith"].setdefault("metadata", {})["langsmith_project"] = synced_project
            result["ls_project"] = synced_project
    return result


def regenerate_quiz_from_record(
    source_quiz: Dict[str, Any],
    user_text: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
    dbms: QuizProjectDBMS,
    target_format: Optional[str] = None,
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    storage_mode: Optional[str] = None,
) -> Dict[str, Any]:
    active_mode = normalize_storage_mode(
        storage_mode or source_quiz.get("storage_mode") or "sqlite"
    )
    available = load_all_quiz_types()
    topic = source_quiz.get("topic") or "general"
    topic_label = sanitize_topic_filename(topic)
    ls_run_id = str(uuid.uuid4())
    ls_tags = ["regenerated", f"topic:{topic_label}", f"db:{active_mode}"]

    want_essay = target_format == "essay" or (
        target_format is None and wants_essay(user_text)
    )
    want_mc = target_format == "multiple_choice" or (
        target_format is None and wants_multiple_choice(user_text)
    )

    if want_essay:
        resolved_type = pick_essay_type_name(available, question_type)
        allow_choices = False
    elif want_mc:
        resolved_type = pick_mc_type_name(available, question_type)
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
    parsed_n, parsed_m = parse_n_m_via_plugin(
        user_text, spec=spec, default_n=5, default_m=1
    )
    n_cnt, m_cnt = clamp_choice_counts(
        num_choices, num_correct, parsed_n, parsed_m, max_n
    )
    target_indices = pick_random_answer_indices(n_cnt, m_cnt)

    inherited_urls = list(
        dict.fromkeys(
            list(source_quiz.get("source_urls") or [])
            + collect_article_urls(source_quiz.get("source_excerpts") or [])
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
        f"{KOREAN_ONLY_RULE}\n"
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
    parsed = extract_json_obj(raw) or {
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

    if allow_choices:
        from QUIZ.engine.engine_multiple_choice import normalize_mc_record

        parsed = normalize_mc_record(
            parsed,
            spec=spec,
            num_choices=n_cnt,
            num_correct=m_cnt,
            topic=topic,
        )
    else:
        from QUIZ.engine.engine_essay import normalize_essay_record

        parsed = normalize_essay_record(parsed, spec=spec, topic=topic)

    if parsed.get("questions"):
        parsed["questions"][0] = ensure_korean_question_and_choices(
            first_q=parsed["questions"][0],
            passage=str(parsed.get("passage") or ""),
            topic=topic,
            allow_choices=allow_choices,
            llm_call_fn=llm_call_fn,
        )

    ls_project = _build_title_project_name(
        title=parsed.get("title") or source_quiz.get("title"),
        topic=topic,
        fallback=topic_label,
    )
    ls_run_name = str(parsed.get("title") or f"quiz_regen_{topic_label}").strip()[:80]
    os.environ["LANGCHAIN_PROJECT"] = ls_project

    parsed.update({
        "quiz_id": f"quiz_{uuid.uuid4().hex[:10]}",
        "topic": topic,
        "question_type": resolved_type,
        "is_essay": not allow_choices,
        "storage_mode": active_mode,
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
                "title": parsed.get("title"),
                "storage_mode": active_mode,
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