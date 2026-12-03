from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional

from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from QUIZ.sources.base import normalize_source_document


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def extract_urls_from_record(rec: Dict[str, Any]) -> List[str]:
    """퀴즈 레코드 1건에 포함된 모든 출처 URL을 순서 유지 및 중복 제거하여 반환합니다."""
    urls: List[str] = []
    if not isinstance(rec, dict):
        return urls

    def _add(raw_u: Any) -> None:
        u = str(raw_u or "").strip()
        if u and u not in urls:
            urls.append(u)

    for key in ("source_urls", "used_urls", "urls"):
        val = rec.get(key)
        if isinstance(val, list):
            for item in val:
                _add(item)

    for key in ("url", "link", "source_url", "article_url"):
        _add(rec.get(key))

    excerpts = rec.get("source_excerpts")
    if isinstance(excerpts, list):
        for ex in excerpts:
            if isinstance(ex, dict):
                for k in ("url", "link", "source_url", "article_url"):
                    _add(ex.get(k))

    return urls


def attach_top_level_source_urls(
    json_file_path: str,
    new_urls: List[str],
    rec: Dict[str, Any],
) -> None:
    """저장된 PROJECT/<주제>.json 파일 최상위에 source_urls를 기록합니다."""
    if not json_file_path or not os.path.isfile(json_file_path):
        return

    with open(json_file_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        return

    existing_top = payload.get("source_urls")
    merged: List[str] = []
    if isinstance(existing_top, list):
        for u in existing_top:
            u_clean = str(u or "").strip()
            if u_clean and u_clean not in merged:
                merged.append(u_clean)

    for u in list(new_urls or []) + extract_urls_from_record(rec):
        u_clean = str(u or "").strip()
        if u_clean and u_clean not in merged:
            merged.append(u_clean)

    payload["source_urls"] = merged

    tmp_path = f"{json_file_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as out_f:
        json.dump(payload, out_f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, json_file_path)


def sanitize_quiz_filename(title_text: Optional[str], fallback: str = "새_퀴즈") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", str(title_text or "")).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9가-힣_-]+", "_", cleaned).strip("_")
    return cleaned[:60] if cleaned else fallback


def resolve_unique_topic_for_title(
    base_dir: str,
    preferred_title: Optional[str],
    fallback_topic: str,
) -> str:
    base_stem = sanitize_quiz_filename(preferred_title, fallback=fallback_topic)
    os.makedirs(base_dir, exist_ok=True)
    if not os.path.exists(os.path.join(base_dir, f"{base_stem}.json")):
        return base_stem

    suffix_idx = 2
    while True:
        alt_stem = f"{base_stem}_{suffix_idx}"
        if not os.path.exists(os.path.join(base_dir, f"{alt_stem}.json")):
            return alt_stem
        suffix_idx += 1


def generate_passage_fitting_title(
    rec: Dict[str, Any],
    fallback_topic: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
) -> str:
    passage = str(rec.get("passage") or "").strip()
    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    stem = str(q0.get("stem") or "").strip()

    if not passage and not stem:
        return f"{fallback_topic}_독해_문제"

    prompt = (
        "제공된 지문과 문항을 읽고, 지문의 핵심 쟁점과 내용이 바로 드러나는 "
        "고유한 문제 이름(제목)을 하나 만들어 주세요.\n"
        "규칙:\n"
        "- 'AI 퀴즈', '문제 1' 같은 뭉뚱그린 이름 대신 지문 고유 주제가 드러나게 작성하세요.\n"
        "- 특수문자 없이 간결한 한국어 명사구로 8~28자 내외로 작성하세요.\n"
        "- 설명이나 따옴표 없이 제목 텍스트만 출력하세요.\n\n"
        f"참고 분야: {fallback_topic}\n"
        f"문항: {stem[:300]}\n"
        f"지문:\n{passage[:1500]}"
    )
    raw = llm_call_fn(prompt, 400) or ""
    title_text = clean_whitespace(re.sub(r'^[\s"\'`]+|[\s"\'`]+$', "", raw.strip()))
    if title_text:
        return title_text[:50]
    return stem[:30].strip() or f"{fallback_topic}_문제"


def is_essay_quiz_record(rec: Dict[str, Any], q_type: Optional[str] = None) -> bool:
    if bool(rec.get("is_essay")):
        return True
    qt = str(rec.get("question_type") or q_type or "").strip().lower()
    if any(k in qt for k in ("essay", "subjective", "descriptive", "multi_perspective")):
        return True
    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    return len(q0.get("choices") or []) == 0


def extract_essay_intent_text(rec: Dict[str, Any]) -> str:
    for key in ("flow_outline", "intent", "purpose", "question_intent", "guide"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return clean_whitespace(val)
        if isinstance(val, list) and val:
            joined = " / ".join(clean_whitespace(str(x)) for x in val if str(x).strip())
            if joined:
                return joined

    q0 = ((rec.get("questions") or [{}])[0]) if isinstance(rec.get("questions"), list) else {}
    for q_key in ("intent", "rationale", "focus"):
        val = q0.get(q_key)
        if isinstance(val, str) and val.strip():
            return clean_whitespace(val)

    rubric = rec.get("rubric") or []
    if isinstance(rubric, list) and rubric:
        items = [clean_whitespace(str(r)) for r in rubric[:3] if str(r).strip()]
        if items:
            return f"다음 핵심 요소를 포함해 서술하는지 평가: {', '.join(items)}"

    return "지문의 핵심 쟁점과 입장을 근거로 들어 자신의 논지를 체계적으로 서술하도록 출제했습니다."


def postprocess_generated_quiz(
    result: Dict[str, Any],
    *,
    dbms: QuizProjectDBMS,
    default_topic: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
    q_type: Optional[str] = None,
    retitle_to_own_file: bool = True,
) -> Dict[str, Any]:
    """생성된 퀴즈의 출처 URL/발췌, 고유 파일명 분리 저장, 서술형 문항/출제 의도를 일괄 보완합니다."""
    rec = dict(result.get("quiz_record") or {})
    if not rec or result.get("aborted") or rec.get("aborted_no_articles"):
        return result

    raw_docs = [
        d for d in (
            normalize_source_document(a, default_source=default_topic, idx=i)
            for i, a in enumerate(result.get("articles") or [])
        )
        if d is not None
    ]
    existing_urls = extract_urls_from_record(rec)
    merged_urls = list(
        dict.fromkeys(
            existing_urls
            + [str(d.get("url") or "").strip() for d in raw_docs if d.get("url")]
        )
    )

    existing_excerpts = [e for e in (rec.get("source_excerpts") or []) if isinstance(e, dict)]
    built_excerpts: List[Dict[str, Any]] = []
    if existing_excerpts:
        for idx, ex in enumerate(existing_excerpts):
            item = dict(ex)
            url_val = str(item.get("url") or "").strip() or (
                merged_urls[idx] if idx < len(merged_urls) else ""
            )
            item["source"] = clean_whitespace(str(item.get("source") or default_topic))
            item["summary"] = clean_whitespace(str(item.get("summary") or ""))[:600]
            if url_val:
                item["url"] = url_val
            built_excerpts.append(item)
    else:
        for idx, doc in enumerate(raw_docs):
            url_val = str(doc.get("url") or "").strip() or (
                merged_urls[idx] if idx < len(merged_urls) else ""
            )
            entry: Dict[str, Any] = {
                "source": clean_whitespace(str(doc.get("source") or default_topic)),
                "title": clean_whitespace(str(doc.get("title") or "")),
                "summary": clean_whitespace(str(doc.get("summary") or doc.get("facts") or ""))[:600],
            }
            if url_val:
                entry["url"] = url_val
            built_excerpts.append(entry)

    rec["source_excerpts"] = built_excerpts
    rec["source_urls"] = merged_urls
    if built_excerpts and not rec.get("source_count"):
        rec["source_count"] = len(built_excerpts)

    if is_essay_quiz_record(rec, q_type=q_type):
        rec["is_essay"] = True
        questions = list(rec.get("questions") or [])
        q0 = dict(questions[0]) if questions and isinstance(questions[0], dict) else {"number": 1}
        q0["choices"] = []
        intent_text = extract_essay_intent_text(rec)
        if not rec.get("flow_outline"):
            rec["flow_outline"] = intent_text
        if len(clean_whitespace(str(q0.get("stem") or ""))) < 12:
            q0["stem"] = (
                "제시된 지문의 핵심 쟁점과 주요 입장을 정리하고, 각 주장의 근거와 한계를 "
                "비교하여 자신의 견해를 논리적으로 서술하시오."
            )
        rec["questions"] = [q0] + questions[1:]

    old_saved_path = result.get("saved_path")
    if retitle_to_own_file:
        fitted_title = generate_passage_fitting_title(
            rec=rec,
            fallback_topic=default_topic,
            llm_call_fn=llm_call_fn,
        )
        rec["title"] = fitted_title
        new_topic_key = resolve_unique_topic_for_title(
            base_dir=dbms.base_dir,
            preferred_title=fitted_title,
            fallback_topic=default_topic,
        )
        rec["topic"] = new_topic_key

        ls_info = dict(rec.get("langsmith") or {})
        ls_meta = dict(ls_info.get("metadata") or {})
        ls_meta.update({
            "quiz_id": rec.get("quiz_id"),
            "title": fitted_title,
            "topic": new_topic_key,
        })
        ls_info["metadata"] = ls_meta
        rec["langsmith"] = ls_info

    topic_key = str(rec.get("topic") or default_topic or "general")
    saved_file = dbms.save_quiz(topic=topic_key, quiz_record=rec)
    attach_top_level_source_urls(saved_file, merged_urls, rec)

    qid = str(rec.get("quiz_id") or "").strip()
    if (
        retitle_to_own_file
        and qid
        and old_saved_path
        and os.path.abspath(old_saved_path) != os.path.abspath(saved_file)
    ):
        try:
            dbms.delete_quiz(qid)
            saved_file = dbms.save_quiz(topic=topic_key, quiz_record=rec)
            attach_top_level_source_urls(saved_file, merged_urls, rec)
        except Exception:
            pass

    updated = dict(result)
    updated["articles"] = raw_docs
    updated["quiz_record"] = rec
    updated["saved_path"] = saved_file
    return updated