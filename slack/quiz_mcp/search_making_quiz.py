from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

from QUIZ.engine.quiz_engine_main import generate_and_save_quiz_with_graph
from QUIZ.rag.hybrid_rag_store import normalize_storage_mode
from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from slack.quiz_mcp.rss_data_select_picker_ui_2 import (
    ACTIVE_DATA_PICKERS,
    _DATA_PICKER_LOCK,
    get_selected_articles_for_channel,
)

MAX_PICKED_ARTICLES_FOR_QUIZ = 4


def cap_picked_articles_to_four(articles: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """선택된 자료가 4개를 초과하지 않도록 최대 4건까지만 안전하게 제한합니다."""
    if not isinstance(articles, list):
        return []
    cleaned = [dict(a) for a in articles if isinstance(a, dict)]
    return cleaned[:MAX_PICKED_ARTICLES_FOR_QUIZ]


def enforce_four_item_picker_cap(channel_id: str) -> List[Dict[str, Any]]:
    """채널 피커 세션에 저장된 선택 항목도 최대 4개 이하로 유지하도록 동기화합니다."""
    if not channel_id:
        return []
    with _DATA_PICKER_LOCK:
        session = ACTIVE_DATA_PICKERS.get(channel_id)
        if not session:
            return []
        extra = cap_picked_articles_to_four(session.get("extra_selected_items"))
        items = list(session.get("items") or [])
        uid_to_item = {str(it.get("uid")): it for it in items if isinstance(it, dict) and it.get("uid")}

        if extra:
            session["extra_selected_items"] = extra
            capped_uids = [str(it.get("uid")) for it in extra if it.get("uid")]
            session["selected"] = capped_uids[:MAX_PICKED_ARTICLES_FOR_QUIZ]
            return extra

        raw_selected = [str(u) for u in (session.get("selected") or []) if str(u) in uid_to_item]
        capped_uids = raw_selected[:MAX_PICKED_ARTICLES_FOR_QUIZ]
        session["selected"] = capped_uids
        return [dict(uid_to_item[u]) for u in capped_uids]


def pick_articles_for_custom_quiz(
    *,
    channel_id: str,
    selected_articles: Optional[List[Dict[str, Any]]] = None,
    data_dict: Optional[Dict[str, Any]] = None,
    texts: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """선택 UI(최대 4개) 또는 dict/텍스트 입력에서 출제용 자료를 최대 4개까지만 추출합니다."""
    pool: List[Dict[str, Any]] = []

    if selected_articles:
        pool.extend(cap_picked_articles_to_four(selected_articles))
    elif channel_id:
        picked = enforce_four_item_picker_cap(channel_id) or get_selected_articles_for_channel(channel_id)
        pool.extend(cap_picked_articles_to_four(picked))

    if len(pool) < MAX_PICKED_ARTICLES_FOR_QUIZ and isinstance(data_dict, dict):
        for idx, (k, v) in enumerate(data_dict.items()):
            if len(pool) >= MAX_PICKED_ARTICLES_FOR_QUIZ:
                break
            if isinstance(v, dict):
                pool.append({
                    "id": str(v.get("id") or f"dict_{idx}"),
                    "title": str(v.get("title") or k),
                    "source": str(v.get("source") or "선택데이터"),
                    "category": str(v.get("category") or "커스텀"),
                    "url": str(v.get("url") or ""),
                    "facts": str(v.get("facts") or v.get("content") or v.get("summary") or json.dumps(v, ensure_ascii=False)),
                    "opinion": str(v.get("opinion") or ""),
                })
            elif v is not None:
                pool.append({
                    "id": f"dict_{idx}",
                    "title": str(k),
                    "source": "선택데이터",
                    "category": "커스텀",
                    "url": "",
                    "facts": str(v),
                    "opinion": "",
                })

    if len(pool) < MAX_PICKED_ARTICLES_FOR_QUIZ and texts:
        for idx, t in enumerate(texts):
            if len(pool) >= MAX_PICKED_ARTICLES_FOR_QUIZ:
                break
            if t and str(t).strip():
                pool.append({
                    "id": f"text_{idx}",
                    "title": f"직접입력자료_{idx + 1}",
                    "source": "직접입력",
                    "category": "커스텀",
                    "url": "",
                    "facts": str(t).strip(),
                    "opinion": "",
                })

    return cap_picked_articles_to_four(pool)


def _infer_question_type_from_text(user_text: str, requested_type: Optional[str] = None) -> str:
    if requested_type:
        return requested_type.strip()
    t = (user_text or "").strip()
    if re.search(r"\b(ox|o/x)\b|참거짓|진위", t, flags=re.IGNORECASE):
        return "ox_quiz"
    if "빈칸" in t:
        return "fill_in_the_blank"
    if "단답" in t:
        return "short_answer"
    if "관점" in t or "비교" in t:
        return "multi_perspective"
    if any(k in t for k in ("서술형", "논술형")):
        return "essay"
    return "multiple_choice"


def run_custom_selected_quiz(
    *,
    channel_id: str,
    user_text: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
    dbms: QuizProjectDBMS,
    question_type: Optional[str] = None,
    topic: Optional[str] = None,
    selected_articles: Optional[List[Dict[str, Any]]] = None,
    data_dict: Optional[Dict[str, Any]] = None,
    texts: Optional[List[str]] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    llm_rule: Optional[str] = None,
    storage_mode: str = "sqlite",
) -> Dict[str, Any]:
    """선택 UI에서 고른 자료(최대 4개)를 직접 주입해 RAG 없이 커스텀 퀴즈를 생성합니다."""
    picked_articles = pick_articles_for_custom_quiz(
        channel_id=channel_id,
        selected_articles=selected_articles,
        data_dict=data_dict,
        texts=texts,
    )
    if not picked_articles:
        return {
            "aborted": True,
            "error": "선택된 뉴스/데이터가 없습니다. 먼저 조회 선택 UI에서 자료(최대 4개)를 선택해 주세요.",
        }

    # 4개 초과 방지 보장
    safe_articles = cap_picked_articles_to_four(picked_articles)
    safe_limit = min(len(safe_articles), MAX_PICKED_ARTICLES_FOR_QUIZ)
    resolved_type = _infer_question_type_from_text(user_text, question_type)
    resolved_topic = (topic or "").strip() or str(safe_articles[0].get("title") or "선택_자료_퀴즈")[:30]
    mode = normalize_storage_mode(storage_mode)

    def _direct_picked_fetcher(
        keyword: Optional[str] = None,
        limit: int = MAX_PICKED_ARTICLES_FOR_QUIZ,
        query_text: str = "",
        storage_mode: str = mode,
    ) -> List[Dict[str, Any]]:
        eff_limit = min(int(limit or MAX_PICKED_ARTICLES_FOR_QUIZ), MAX_PICKED_ARTICLES_FOR_QUIZ, len(safe_articles))
        return cap_picked_articles_to_four(safe_articles[:eff_limit])

    return generate_and_save_quiz_with_graph(
        user_text=user_text,
        fetch_articles_fn=_direct_picked_fetcher,
        llm_call_fn=llm_call_fn,
        dbms=dbms,
        keyword=resolved_topic,
        question_type=resolved_type,
        llm_rule=llm_rule,
        limit=safe_limit,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
        auto_postprocess=True,
    )