from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Callable

from langchain_core.messages import HumanMessage
from QUIZ.router.quiz_tool_router import (
    QUIZ_TYPE_META_BY_TOOL,
    interpret_quiz_request_with_llm,
)
from QUIZ.quiz_engine import (
    build_quiz_slack_blocks,
    format_quiz_for_slack,
    generate_and_save_quiz_with_graph,
    regenerate_quiz_from_record,
)
from QUIZ.types import get_quiz_type_spec
from slack.llm_router import (
    clean_str_arg,
    extract_json,
    invoke_llm_with_fallback,
    resolve_positive_int_with_llm,
    resolve_quiz_keyword_with_llm,
    unwrap_tool_args,
)
from slack.quiz_mcp.quiz_common import (
    _PROJECT_DIR,
    attach_top_level_source_urls,
    clean_text_whitespace,
    extract_urls_from_record,
    is_duplicate_quiz_generation,
    llm_for_quiz_graph,
    normalize_article_url,
    quiz_dbms,
)
from slack.quiz_mcp.quiz_rag import fetch_articles_for_quiz

def _coerce_llm_text(resp: Any) -> str:
    if resp is None:
        return ""
    if isinstance(resp, str):
        return resp
    if isinstance(resp, (bytes, bytearray)):
        return resp.decode("utf-8", errors="replace")
    if isinstance(resp, dict):
        for key in ("text", "content", "output_text"):
            if key in resp and resp[key] is not None:
                return _coerce_llm_text(resp[key])
        return json.dumps(resp, ensure_ascii=False)
    if isinstance(resp, list):
        parts: List[str] = []
        for item in resp:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("content") or ""
                if txt:
                    parts.append(_coerce_llm_text(txt))
            else:
                txt = getattr(item, "text", None) or getattr(item, "content", None)
                if txt is not None:
                    parts.append(_coerce_llm_text(txt))
                else:
                    parts.append(str(item))
        return "\n".join(p for p in parts if p)
    content_attr = getattr(resp, "content", None)
    if content_attr is not None and content_attr is not resp:
        return _coerce_llm_text(content_attr)
    return str(resp)

def _make_safe_llm_fn(llm_fn: Callable[[str, int], Any]) -> Callable[[str, int], str]:
    def _call(prompt: str, max_tokens: int = 3200) -> str:
        return _coerce_llm_text(llm_fn(prompt, max_tokens))
    return _call
def _parse_n_m(user_text: str) -> Tuple[int, int]:
    csat_spec = get_quiz_type_spec("csat_passage_set")
    parser = csat_spec.get("parse_n_m")
    if callable(parser):
        return parser(user_text, default_n=5, default_m=1)
    return 5, 1


def _generate_passage_fitting_title_with_llm(
    rec: Dict[str, Any],
    fallback_topic: str,
) -> str:
    """지문(passage)과 문항 내용을 바탕으로 지문에 어울리는 고유 문제 이름을 생성합니다."""
    passage = str(rec.get("passage") or "").strip()
    q0 = (
        ((rec.get("questions") or [{}])[0])
        if isinstance(rec.get("questions"), list)
        else {}
    )
    stem = str(q0.get("stem") or "").strip()

    if not passage and not stem:
        return f"{fallback_topic}_독해_문제"

    prompt = (
        "제공된 지문과 문항을 읽고, 지문의 핵심 쟁점과 내용이 바로 드러나는 "
        "고유한 문제 이름(제목)을 하나 만들어 주세요.\n"
        "규칙:\n"
        "- 'AI 퀴즈', '문제 1', '제재성 문항' 같은 뭉뚱그린 이름 대신 지문 고유 주제가 드러나게 작성하세요.\n"
        "- 특수문자 없이 간결한 한국어 명사구로 8~28자 내외로 작성하세요.\n"
        "- 설명이나 따옴표 없이 제목 텍스트만 출력하세요.\n\n"
        f"참고 분야: {fallback_topic}\n"
        f"문항: {stem[:300]}\n"
        f"지문:\n{passage[:1500]}"
    )
    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.4,
        max_tokens=3200,
        prefer_local=None,
    )
    title_text = re.sub(r'^[\s"\'`]+|[\s"\'`]+$', "", (raw or "").strip())
    title_text = clean_text_whitespace(title_text)
    if title_text:
        return title_text[:50]
    return stem[:30].strip() or f"{fallback_topic}_문제"


def _sanitize_quiz_filename(title_text: Optional[str], fallback: str = "새_퀴즈") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", str(title_text or "")).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9가-힣_-]+", "_", cleaned).strip("_")
    return cleaned[:60] if cleaned else fallback


def _resolve_unique_topic_for_title(
    preferred_title: Optional[str],
    fallback_topic: str,
    existing_json_path: Optional[str] = None,
) -> str:
    base_stem = _sanitize_quiz_filename(preferred_title, fallback=fallback_topic)
    os.makedirs(_PROJECT_DIR, exist_ok=True)
    candidate_path = os.path.join(_PROJECT_DIR, f"{base_stem}.json")
    if not os.path.exists(candidate_path) or os.path.abspath(candidate_path) == os.path.abspath(
        existing_json_path or ""
    ):
        return base_stem

    suffix_idx = 2
    while True:
        alt_stem = f"{base_stem}_{suffix_idx}"
        alt_path = os.path.join(_PROJECT_DIR, f"{alt_stem}.json")
        if not os.path.exists(alt_path):
            return alt_stem
        suffix_idx += 1


def _detect_regeneration_request(
    user_text: str, candidate_kw: Optional[str]
) -> Optional[Dict[str, Any]]:
    topics = quiz_dbms.list_topics()
    if not topics:
        return None

    topic_names = [str(t.get("topic") or "") for t in topics if t.get("topic")]
    prompt = (
        "사용자 요청이 기존 저장된 문제를 바탕으로 '변형/재탄생/다시 출제'하려는 재생성 요청인지,\n"
        "아니면 새로운 기사/주제 기반으로 '새 문제'를 만드는 요청인지 판별하세요.\n"
        "'중복되지 않은 새 문제', '다른 기사로 새로 만들어줘', '새로 출제'처럼 새 문제를 원하면 is_regen은 반드시 false입니다.\n"
        "반드시 JSON 객체 1개만 출력하세요.\n"
        '출력 형식: {"is_regen": false, "target_topic": null, "target_format": null}\n\n'
        f"현재 PROJECT 주제 목록: {json.dumps(topic_names, ensure_ascii=False)}\n"
        f"후보 키워드: {candidate_kw!r}\n"
        f"사용자 원문: {user_text!r}"
    )
    parsed = extract_json(
        invoke_llm_with_fallback(
            [HumanMessage(content=prompt)],
            temperature=0.0,
            max_tokens=3200,
            prefer_local=None,
        )
        or ""
    )
    if not parsed or not parsed.get("is_regen"):
        return None

    raw_topic = str(parsed.get("target_topic") or candidate_kw or "").strip()
    matched_topic = None
    if raw_topic:
        for t_name in topic_names:
            if (
                t_name.lower() == raw_topic.lower()
                or raw_topic.lower() in t_name.lower()
                or t_name.lower() in raw_topic.lower()
            ):
                matched_topic = t_name
                break
        if not matched_topic:
            matched_topic = raw_topic

    records = (
        quiz_dbms.select_quizzes(topic=matched_topic)
        if matched_topic
        else quiz_dbms.select_quizzes()
    )
    if not records:
        return None

    fmt = str(parsed.get("target_format") or "").strip().lower()
    if fmt not in ("essay", "multiple_choice"):
        fmt = None

    return {
        "source_quiz": records[-1],
        "target_format": fmt,
    }


def _retitle_quiz_record_to_own_file(
    result: Dict[str, Any],
    default_topic: str,
) -> Dict[str, Any]:
    """생성된 문제에 출처 URL과 지문 기반 고유 제목을 부여하고 PROJECT/<제목>.json으로 분리 저장합니다."""
    rec = dict(result.get("quiz_record") or {})
    if not rec or result.get("aborted") or rec.get("aborted_no_articles"):
        return result

    articles = [normalize_article_url(a) for a in (result.get("articles") or [])]
    article_urls: List[str] = []
    for art in articles:
        if isinstance(art, dict):
            u = str(art.get("url") or "").strip()
            if u and u not in article_urls:
                article_urls.append(u)

    existing_urls = extract_urls_from_record(rec)
    merged_urls = list(dict.fromkeys(existing_urls + article_urls))
    rec["source_urls"] = merged_urls

    excerpts = rec.get("source_excerpts")
    if isinstance(excerpts, list):
        for idx, ex in enumerate(excerpts):
            if isinstance(ex, dict) and not ex.get("url") and idx < len(merged_urls):
                ex["url"] = merged_urls[idx]

    fitted_title = _generate_passage_fitting_title_with_llm(
        rec=rec,
        fallback_topic=default_topic,
    )
    rec["title"] = fitted_title

    old_saved_path = result.get("saved_path")
    new_topic_key = _resolve_unique_topic_for_title(
        preferred_title=fitted_title,
        fallback_topic=default_topic,
        existing_json_path=None,
    )
    rec["topic"] = new_topic_key

    ls_info = dict(rec.get("langsmith") or {})
    ls_meta = dict(ls_info.get("metadata") or {})
    ls_meta.update({
        "quiz_id": rec.get("quiz_id"),
        "title": fitted_title,
        "topic": new_topic_key,
        "langsmith_project": ls_info.get("project_name"),
    })
    ls_info["metadata"] = ls_meta
    rec["langsmith"] = ls_info

    saved_file = quiz_dbms.save_quiz(topic=new_topic_key, quiz_record=rec)
    attach_top_level_source_urls(saved_file, merged_urls, rec)

    qid = str(rec.get("quiz_id") or "").strip()
    if (
        qid
        and old_saved_path
        and os.path.abspath(old_saved_path) != os.path.abspath(saved_file)
    ):
        try:
            quiz_dbms.delete_quiz(qid)
            saved_file = quiz_dbms.save_quiz(topic=new_topic_key, quiz_record=rec)
            attach_top_level_source_urls(saved_file, merged_urls, rec)
        except Exception:
            pass

    updated_result = dict(result)
    updated_result["articles"] = articles
    updated_result["quiz_record"] = rec
    updated_result["saved_path"] = saved_file
    return updated_result

def _populate_rag_sources_and_urls(
    result: Dict[str, Any],
    default_topic: str,
) -> Dict[str, Any]:
    """
    RAG에서 가져온 articles 및 기존 레코드 정보를 바탕으로
    source_excerpts와 source_urls를 채우고 저장 파일에 반영합니다.
    """
    rec = dict(result.get("quiz_record") or {})
    if not rec or result.get("aborted") or rec.get("aborted_no_articles"):
        return result

    raw_articles = [normalize_article_url(a) for a in (result.get("articles") or []) if isinstance(a, dict)]
    existing_excerpts = [e for e in (rec.get("source_excerpts") or []) if isinstance(e, dict)]
    existing_urls = extract_urls_from_record(rec)

    collected_urls: List[str] = list(existing_urls)
    for art in raw_articles:
        u = str(art.get("url") or art.get("link") or art.get("source_url") or "").strip()
        if u and u not in collected_urls:
            collected_urls.append(u)
    for ex in existing_excerpts:
        u = str(ex.get("url") or ex.get("link") or "").strip()
        if u and u not in collected_urls:
            collected_urls.append(u)

    built_excerpts: List[Dict[str, Any]] = []
    if existing_excerpts:
        for idx, ex in enumerate(existing_excerpts):
            item = dict(ex)
            src_name = (
                item.get("source")
                or item.get("publisher")
                or (raw_articles[idx].get("source") if idx < len(raw_articles) else None)
                or (raw_articles[idx].get("publisher") if idx < len(raw_articles) else None)
                or default_topic
            )
            title = (
                item.get("title")
                or (raw_articles[idx].get("title") if idx < len(raw_articles) else "")
                or ""
            )
            summary = (
                item.get("summary")
                or item.get("snippet")
                or item.get("content")
                or (raw_articles[idx].get("summary") if idx < len(raw_articles) else "")
                or (raw_articles[idx].get("content") if idx < len(raw_articles) else "")
                or ""
            )
            url_val = str(item.get("url") or "").strip() or (
                collected_urls[idx] if idx < len(collected_urls) else ""
            )
            item["source"] = clean_text_whitespace(str(src_name))
            if title:
                item["title"] = clean_text_whitespace(str(title))
            item["summary"] = clean_text_whitespace(str(summary))[:600]
            if url_val:
                item["url"] = url_val
            built_excerpts.append(item)
    else:
        for idx, art in enumerate(raw_articles):
            src_name = (
                art.get("source")
                or art.get("publisher")
                or art.get("press")
                or default_topic
            )
            title = clean_text_whitespace(str(art.get("title") or ""))
            body = clean_text_whitespace(
                str(
                    art.get("summary")
                    or art.get("description")
                    or art.get("content")
                    or art.get("text")
                    or ""
                )
            )
            excerpt_text = f"[{title}] {body}".strip() if title and body else (body or title)
            url_val = str(art.get("url") or art.get("link") or "").strip() or (
                collected_urls[idx] if idx < len(collected_urls) else ""
            )
            entry: Dict[str, Any] = {
                "source": clean_text_whitespace(str(src_name)),
                "title": title,
                "summary": excerpt_text[:600],
            }
            if url_val:
                entry["url"] = url_val
            built_excerpts.append(entry)

    # 기존 source_count가 있고 excerpts가 적다면 레코드의 passage/topic 기반 백업 발췌라도 남김
    if not built_excerpts and rec.get("passage"):
        built_excerpts.append({
            "source": str(rec.get("topic") or default_topic),
            "title": str(rec.get("title") or ""),
            "summary": clean_text_whitespace(str(rec.get("passage") or ""))[:600],
            "url": collected_urls[0] if collected_urls else "",
        })

    rec["source_excerpts"] = built_excerpts
    rec["source_urls"] = collected_urls
    if built_excerpts and not rec.get("source_count"):
        rec["source_count"] = len(built_excerpts)

    updated = dict(result)
    updated["articles"] = raw_articles
    updated["quiz_record"] = rec

    topic_key = str(rec.get("topic") or default_topic or "general")
    try:
        saved_file = quiz_dbms.save_quiz(topic=topic_key, quiz_record=rec)
        attach_top_level_source_urls(saved_file, collected_urls, rec)
        updated["saved_path"] = saved_file
    except Exception:
        pass

    return updated


def _build_question_and_answer_section(rec: Dict[str, Any]) -> str:
    """
    레코드의 questions[0].stem, choices, answer, explanation을 모아
    지문과 함께 볼 수 있는 텍스트 블록을 만듭니다.
    """
    q_list = rec.get("questions") or []
    q0 = q_list[0] if q_list and isinstance(q_list[0], dict) else {}

    q_num = q0.get("number", 1)
    stem = clean_text_whitespace(str(q0.get("stem") or "")).strip()
    choices = [clean_text_whitespace(str(c)) for c in (q0.get("choices") or []) if str(c).strip()]
    answer_text = clean_text_whitespace(str(q0.get("answer") or "")).strip()
    answer_indices = q0.get("answer_indices") or []
    explanation = clean_text_whitespace(str(q0.get("explanation") or "")).strip()
    intent_text = _extract_essay_intent_text(rec) if _is_essay_quiz_record(rec) else ""

    lines: List[str] = []
    if stem:
        lines.append(f"*❓ 문항 {q_num}.* {stem}")
    if choices:
        lines.append("*선택지*")
        for ch in choices:
            lines.append(f"• {ch}")
    if intent_text:
        lines.append(f"*🎯 출제 의도*\n• {intent_text}")
    if answer_text or answer_indices:
        idx_part = f" (번호: {', '.join(str(i) for i in answer_indices)})" if answer_indices else ""
        lines.append(f"*✅ 정답*{idx_part}\n> {answer_text or '별도 기재 없음'}")
    if explanation:
        lines.append(f"*💡 해설 및 피드백 기준*\n{explanation}")

    return "\n".join(lines).strip()


def _append_qa_blocks_to_slack_blocks(
    blocks: Optional[List[Dict[str, Any]]],
    rec: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(blocks, list) or not blocks:
        return blocks

    qa_text = _build_question_and_answer_section(rec)
    if not qa_text:
        return blocks

    existing_all = json.dumps(blocks, ensure_ascii=False)
    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    stem = clean_text_whitespace(str(q0.get("stem") or "")).strip()
    if stem and stem in existing_all and ("✅ 정답" in existing_all or "💡 해설" in existing_all):
        return blocks

    qa_blocks: List[Dict[str, Any]] = [
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": qa_text[:2900],
            },
        },
    ]

    insert_idx = len(blocks)
    for idx, blk in enumerate(blocks):
        if not isinstance(blk, dict):
            continue
        if blk.get("type") in ("actions",):
            insert_idx = idx
            break
        if blk.get("type") == "context":
            ctx_txt = " ".join(
                str((e or {}).get("text") or "")
                for e in (blk.get("elements") or [])
                if isinstance(e, dict)
            )
            if "스레드" in ctx_txt or "제출" in ctx_txt or "반박" in ctx_txt:
                insert_idx = idx
                break

    return list(blocks[:insert_idx]) + qa_blocks + list(blocks[insert_idx:])


def _post_and_bind_thread(
    result: Dict[str, Any], event: Dict[str, Any], say: Any
) -> None:
    rec = result.get("quiz_record") or {}
    if result.get("aborted") or rec.get("aborted_no_articles"):
        warn_msg = (
            rec.get("rag_warning")
            or "수집한 RSS는 문제를 만들기 부족합니다. 다른 카테고리 혹은 뉴스"
            " 데이터를 더 가져오시오."
        )
        say(text=f"⚠️ {warn_msg}")
        return

    fallback_text = format_quiz_for_slack(
        result,
        articles=result.get("articles"),
        show_sources=True,
        show_rubric=False,
    )
    blocks = build_quiz_slack_blocks(result, show_sources=True, show_rubric=False)

    qa_section = _build_question_and_answer_section(rec)
    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    stem = clean_text_whitespace(str(q0.get("stem") or "")).strip()
    if qa_section and (not stem or stem not in fallback_text):
        fallback_text = f"{fallback_text}\n\n{qa_section}"

    blocks = _append_qa_blocks_to_slack_blocks(blocks, rec)

    posted = say(text=fallback_text, blocks=blocks)
    posted_data = getattr(posted, "data", posted) if posted is not None else {}
    thread_ts = None
    if isinstance(posted_data, dict):
        thread_ts = posted_data.get("ts") or (posted_data.get("message") or {}).get(
            "ts"
        )
    if thread_ts:
        saved_file = quiz_dbms.save_quiz(
            topic=rec["topic"],
            quiz_record=rec,
            thread_ts=str(thread_ts),
            channel_id=event.get("channel"),
        )
        attach_top_level_source_urls(
            saved_file,
            list(rec.get("source_urls") or []),
            rec,
        )
def _is_essay_quiz_record(rec: Dict[str, Any], q_type: Optional[str] = None) -> bool:
    if bool(rec.get("is_essay")):
        return True
    qt = str(rec.get("question_type") or q_type or "").strip().lower()
    if any(k in qt for k in ("essay", "subjective", "descriptive", "multi_perspective")):
        return True
    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    choices = q0.get("choices") or []
    return len(choices) == 0


def _extract_essay_intent_text(rec: Dict[str, Any]) -> str:
    """레코드에 담긴 출제 의도·논점·방향성을 깔끔한 한두 문장으로 정리합니다."""
    for key in ("flow_outline", "intent", "purpose", "question_intent", "guide"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return clean_text_whitespace(val.strip())
        if isinstance(val, list) and val:
            joined = " / ".join(clean_text_whitespace(str(x)) for x in val if str(x).strip())
            if joined:
                return joined

    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    for q_key in ("intent", "rationale", "focus"):
        val = q0.get(q_key)
        if isinstance(val, str) and val.strip():
            return clean_text_whitespace(val.strip())

    rubric = rec.get("rubric") or []
    if isinstance(rubric, list) and rubric:
        items = [clean_text_whitespace(str(r)) for r in rubric[:3] if str(r).strip()]
        if items:
            return f"다음 핵심 요소를 포함해 서술하는지 평가: {', '.join(items)}"

    return "지문의 핵심 쟁점과 찬반·영향 요인을 근거로 들어 자신의 논지를 체계적으로 서술하도록 출제했습니다."


def _generate_missing_essay_stem_with_llm(
    rec: Dict[str, Any],
    intent_text: str,
) -> str:
    """서술형 문항(stem)이 누락된 경우 지문과 출제 의도를 바탕으로 명확한 발문을 생성합니다."""
    passage = str(rec.get("passage") or "").strip()
    title = str(rec.get("title") or "").strip()
    q_type = str(rec.get("question_type") or "").strip()

    prompt = (
        "제시된 지문과 출제 의도를 바탕으로 수험자/응시자가 정확히 무엇을 서술해야 "
        "하는지 알 수 있도록 서술형 문항(발문)을 1개 작성하세요.\n"
        "규칙:\n"
        "- 지문 요약만 하지 말고, 비교·분석·입장 제시·근거 서술 등 구체적 요구사항을 포함하세요.\n"
        "- '~서술하시오.' 또는 '~설명하시오.' 형태로 끝내세요.\n"
        "- 부가 설명이나 따옴표 없이 문항 텍스트만 출력하세요.\n\n"
        f"제목: {title}\n"
        f"유형: {q_type}\n"
        f"출제 의도: {intent_text}\n"
        f"지문:\n{passage[:1600]}"
    )
    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.3,
        max_tokens=800,
        prefer_local=None,
    )
    cleaned = clean_text_whitespace(re.sub(r'^[\s"\'`]+|[\s"\'`]+$', "", (raw or "").strip()))
    if cleaned:
        return cleaned
    return (
        "제시된 지문의 핵심 쟁점과 주요 입장을 정리하고, 각 주장의 근거와 한계를 "
        "비교하여 자신의 견해를 논리적으로 서술하시오."
    )


def _ensure_essay_question_and_intent(
    result: Dict[str, Any],
    q_type: Optional[str] = None,
) -> Dict[str, Any]:
    """서술형 레코드의 is_essay, stem, 출제 의도를 보완해 result에 반영합니다."""
    rec = dict(result.get("quiz_record") or {})
    if not rec or result.get("aborted") or rec.get("aborted_no_articles"):
        return result

    if not _is_essay_quiz_record(rec, q_type=q_type):
        return result

    rec["is_essay"] = True
    questions = list(rec.get("questions") or [])
    q0 = dict(questions[0]) if questions and isinstance(questions[0], dict) else {}
    q0["choices"] = []

    intent_text = _extract_essay_intent_text(rec)
    if not rec.get("flow_outline"):
        rec["flow_outline"] = intent_text

    stem = clean_text_whitespace(str(q0.get("stem") or "").strip())
    if not stem or len(stem) < 12:
        stem = _generate_missing_essay_stem_with_llm(rec=rec, intent_text=intent_text)
    q0["stem"] = stem
    if not q0.get("number"):
        q0["number"] = 1

    if questions:
        questions[0] = q0
    else:
        questions = [q0]
    rec["questions"] = questions

    updated = dict(result)
    updated["quiz_record"] = rec
    if rec.get("topic"):
        try:
            saved_file = quiz_dbms.save_quiz(topic=rec["topic"], quiz_record=rec)
            attach_top_level_source_urls(
                saved_file,
                list(rec.get("source_urls") or []),
                rec,
            )
            updated["saved_path"] = saved_file
        except Exception:
            pass
    return updated


def _build_essay_prompt_and_intent_block(rec: Dict[str, Any]) -> str:
    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    stem = clean_text_whitespace(str(q0.get("stem") or "").strip()) or (
        "지문의 핵심 쟁점과 입장을 분석하여 자신의 견해를 서술하시오."
    )
    intent_text = _extract_essay_intent_text(rec)
    return (
        "\n\n*📝 서술형 문항*\n"
        f"> {stem}\n\n"
        "*🎯 출제 의도*\n"
        f"• {intent_text}"
    )


def _append_essay_section_to_blocks(
    blocks: Optional[List[Dict[str, Any]]],
    rec: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(blocks, list) or not blocks:
        return blocks

    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    stem = clean_text_whitespace(str(q0.get("stem") or "").strip()) or (
        "지문의 핵심 쟁점과 입장을 분석하여 자신의 견해를 서술하시오."
    )
    intent_text = _extract_essay_intent_text(rec)

    essay_blocks: List[Dict[str, Any]] = [
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*📝 서술형 문항*\n>{stem[:2800]}",
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*🎯 출제 의도*\n• {intent_text[:2800]}",
            },
        },
    ]

    # 안내/버튼 블록 앞에 문항과 출제 의도를 배치해 읽는 순서가 자연스럽게 이어지도록 구성
    insert_idx = len(blocks)
    for idx, blk in enumerate(blocks):
        if not isinstance(blk, dict):
            continue
        blk_type = blk.get("type")
        if blk_type in ("actions",):
            insert_idx = idx
            break
        if blk_type == "context":
            ctx_elems = blk.get("elements") or []
            ctx_txt = " ".join(
                str((e or {}).get("text") or "") for e in ctx_elems if isinstance(e, dict)
            )
            if "스레드" in ctx_txt or "제출" in ctx_txt or "반박" in ctx_txt:
                insert_idx = idx
                break

    new_blocks = list(blocks[:insert_idx]) + essay_blocks + list(blocks[insert_idx:])
    return new_blocks


def _post_and_bind_thread(
    result: Dict[str, Any], event: Dict[str, Any], say: Any
) -> None:
    rec = result.get("quiz_record") or {}
    if result.get("aborted") or rec.get("aborted_no_articles"):
        warn_msg = (
            rec.get("rag_warning")
            or "수집한 RSS는 문제를 만들기 부족합니다. 다른 카테고리 혹은 뉴스"
            " 데이터를 더 가져오시오."
        )
        say(text=f"⚠️ {warn_msg}")
        return

    fallback_text = format_quiz_for_slack(
        result,
        articles=result.get("articles"),
        show_sources=False,
        show_rubric=False,
    )
    blocks = build_quiz_slack_blocks(result, show_sources=False, show_rubric=False)

    if _is_essay_quiz_record(rec):
        essay_section_text = _build_essay_prompt_and_intent_block(rec)
        if "📝 서술형 문항" not in fallback_text:
            fallback_text = f"{fallback_text}{essay_section_text}"
        blocks = _append_essay_section_to_blocks(blocks, rec)

    posted = say(text=fallback_text, blocks=blocks)
    posted_data = getattr(posted, "data", posted) if posted is not None else {}
    thread_ts = None
    if isinstance(posted_data, dict):
        thread_ts = posted_data.get("ts") or (posted_data.get("message") or {}).get(
            "ts"
        )
    if thread_ts:
        saved_file = quiz_dbms.save_quiz(
            topic=rec["topic"],
            quiz_record=rec,
            thread_ts=str(thread_ts),
            channel_id=event.get("channel"),
        )
        attach_top_level_source_urls(
            saved_file,
            list(rec.get("source_urls") or []),
            rec,
        )


def handle_quiz_generate(
    event: Dict[str, Any],
    user_text: str,
    chosen: Dict[str, Any],
    say: Any,
    mcp_tools: Any,
) -> None:
    channel_id = str(event.get("channel") or "")
    user_id = str(event.get("user") or "")
    event_ts = str(event.get("ts") or event.get("event_ts") or "")
    gen_dedup_key = f"gen:{channel_id}:{user_id}:{event_ts or (user_text or '').strip()}"
    if is_duplicate_quiz_generation(gen_dedup_key):
        return

    merged = unwrap_tool_args(chosen)
    tool_name = str(merged.get("tool") or "").strip()
    tool_meta = QUIZ_TYPE_META_BY_TOOL.get(tool_name) or {}

    interpreted = interpret_quiz_request_with_llm(
        user_text=user_text,
        context={
            "selected_tool": tool_name,
            "channel_id": channel_id,
            "has_files": bool(event.get("files")),
        },
        default_limit=int(tool_meta.get("default_limit") or 4),
    )

    candidate_kw = (
        clean_str_arg(merged.get("keyword"))
        or clean_str_arg(merged.get("category"))
        or clean_str_arg(merged.get("topic"))
        or interpreted.get("keyword")
    )
    q_type = (
        clean_str_arg(merged.get("question_type"))
        or tool_meta.get("question_type")
        or interpreted.get("question_type")
    )
    num_choices = interpreted["num_choices"]
    num_correct = interpreted["num_correct"]
    limit = interpreted["limit"]
    llm_rule = clean_str_arg(merged.get("llm_rule")) or interpreted.get("llm_rule")

    raw_rubric = merged.get("custom_rubric")
    rubric_list = (
        [str(x) for x in raw_rubric] if isinstance(raw_rubric, list) else None
    )

    safe_llm_fn = _make_safe_llm_fn(llm_for_quiz_graph)

    regen_info = _detect_regeneration_request(user_text, candidate_kw)
    if regen_info:
        say(
            text=(
                "♻️ 기존 프로젝트 문제를 바탕으로 *독립된 새 문제*로"
                " 재탄생시키는 중이에요..."
            )
        )
        regen_result = regenerate_quiz_from_record(
            source_quiz=regen_info["source_quiz"],
            user_text=user_text,
            llm_call_fn=safe_llm_fn,
            dbms=quiz_dbms,
            target_format=regen_info["target_format"],
            question_type=q_type,
            num_choices=num_choices,
            num_correct=num_correct,
        )
        regen_result = _retitle_quiz_record_to_own_file(
            regen_result, default_topic=candidate_kw or "AI"
        )
        regen_result = _ensure_essay_question_and_intent(
            regen_result, q_type=q_type or regen_info.get("target_format")
        )
        _post_and_bind_thread(regen_result, event=event, say=say)
        return

    raw_kw = resolve_quiz_keyword_with_llm(candidate_kw, user_text=user_text)

    is_essay_mode = bool(interpreted.get("is_essay")) or bool(tool_meta.get("is_essay")) or (
        q_type in ("short_answer", "essay", "fill_in_the_blank", "multi_perspective")
    )
    mode_desc = (
        f"유형: `{q_type}`"
        if is_essay_mode
        else f"유형: `{q_type or 'multiple_choice'}` · {num_choices}지선다·{num_correct}정답"
    )

    say(
        text=(
            f"🧠 하이브리드 RAG(최대 {limit}건 조회) + *LangGraph + LangSmith*로 "
            f"1문항 퀴즈({mode_desc})를 생성해 새 문제 제목 파일로 저장 중이에요..."
        )
    )

    def _fetch_rag_items(kw: Optional[str], lim: int) -> List[Dict[str, Any]]:
        effective_lim = max(1, int(lim or limit))
        items = fetch_articles_for_quiz(
            kw,
            effective_lim,
            mcp_tools=mcp_tools,
            user_text=user_text,
        )
        return list(items or [])

    result = generate_and_save_quiz_with_graph(
        user_text=user_text,
        fetch_articles_fn=_fetch_rag_items,
        llm_call_fn=safe_llm_fn,
        dbms=quiz_dbms,
        keyword=raw_kw,
        question_type=q_type,
        custom_rubric=rubric_list,
        llm_rule=llm_rule,
        limit=limit,
        num_choices=num_choices,
        num_correct=num_correct,
    )
    result = _retitle_quiz_record_to_own_file(result, default_topic=raw_kw or "AUTO")
    result = _populate_rag_sources_and_urls(result, default_topic=raw_kw or "AUTO")
    result = _ensure_essay_question_and_intent(result, q_type=q_type)
    _post_and_bind_thread(result, event=event, say=say)



