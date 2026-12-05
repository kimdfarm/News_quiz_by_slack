from __future__ import annotations

import json
import math
import re
import threading
from typing import Any, Callable, Dict, List, Optional

from slack_bolt import App

QUIZ_PICKER_PAGE_SIZE = 5

QUIZ_RADIO_ACTION_ID = "quiz_list_radio_select"
QUIZ_PAGE_PREV_ACTION_ID = "quiz_list_page_prev"
QUIZ_PAGE_NEXT_ACTION_ID = "quiz_list_page_next"
QUIZ_OPEN_DETAIL_ACTION_ID = "quiz_list_open_detail"
QUIZ_REFRESH_ACTION_ID = "quiz_list_refresh"
QUIZ_OPEN_FILTER_MODAL_ACTION_ID = "quiz_list_open_filter_modal"
QUIZ_RESET_FILTER_ACTION_ID = "quiz_list_reset_filter"
QUIZ_FILTER_MODAL_CALLBACK_ID = "quiz_list_filter_modal_submit"

# key: f"{channel_id}:{msg_ts}" -> 세션 데이터
ACTIVE_QUIZ_LIST_SESSIONS: Dict[str, Dict[str, Any]] = {}
# channel_id -> 가장 최근 활성 목록의 msg_ts
CHANNEL_LATEST_QUIZ_LIST_TS: Dict[str, str] = {}
_QUIZ_LIST_LOCK = threading.Lock()


def _format_quiz_radio_option(q: Dict[str, Any], index_num: int) -> Dict[str, Any]:
    """Slack radio_buttons 옵션(text 최대 75자, description 최대 75자)을 생성합니다."""
    qid = str(q.get("quiz_id") or "").strip()
    qtype = str(q.get("question_type") or "").strip()
    is_essay = bool(q.get("is_essay")) or ("essay" in qtype) or ("perspective" in qtype)
    type_tag = "서술" if is_essay else "객관"
    title = str(q.get("title") or q.get("topic") or "제목 없음").strip()
    topic = str(q.get("topic") or "-").strip()

    main_text = f"{index_num}. [{type_tag}] {title}"
    if len(main_text) > 75:
        main_text = main_text[:72].rstrip() + "..."

    desc_text = f"주제: {topic} · 유형: {qtype or '-'} · ID: {qid}"
    if len(desc_text) > 75:
        desc_text = desc_text[:72].rstrip() + "..."

    value_payload = json.dumps(
        {"quiz_id": qid},
        ensure_ascii=False,
        separators=(",", ":"),
    )[:150]

    return {
        "text": {"type": "plain_text", "text": main_text},
        "description": {"type": "plain_text", "text": desc_text},
        "value": value_payload,
    }


def _filter_quizzes(
    quizzes: List[Dict[str, Any]],
    *,
    topic_query: Optional[str] = None,
    question_types: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """주제/제목 검색어 및 선택된 문제 유형(카테고리)으로 전체 퀴즈를 필터링합니다."""
    q_low = str(topic_query or "").strip().lower()
    allowed_types = {str(t).strip() for t in (question_types or []) if str(t).strip()}

    filtered: List[Dict[str, Any]] = []
    for r in quizzes:
        if allowed_types:
            r_type = str(r.get("question_type") or "").strip()
            if r_type not in allowed_types:
                continue
        if q_low:
            haystack = " ".join(
                [
                    str(r.get("topic") or ""),
                    str(r.get("title") or ""),
                    str(r.get("quiz_id") or ""),
                ]
            ).lower()
            tokens = [t for t in q_low.split() if t]
            if not all(tok in haystack for tok in tokens):
                continue
        filtered.append(r)
    return filtered


def _replace_creation_badge_with_loaded(text: str) -> str:
    """기존 퀴즈 조회 시 '[퀴즈 생성 완료]' 문구를 '[저장된 퀴즈 불러옴]'으로 치환합니다."""
    if not text:
        return "[저장된 퀴즈 불러옴]"
    replaced = re.sub(r"\[?\s*퀴즈\s*생성\s*완료\s*\]?", "[저장된 퀴즈 불러옴]", text)
    if "[저장된 퀴즈 불러옴]" not in replaced:
        return f"[저장된 퀴즈 불러옴] {replaced}"
    return replaced


def _normalize_loaded_quiz_response(formatted: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(formatted or {})
    out["text"] = _replace_creation_badge_with_loaded(str(out.get("text") or ""))
    if isinstance(out.get("blocks"), list):
        new_blocks: List[Dict[str, Any]] = []
        for blk in out["blocks"]:
            if not isinstance(blk, dict):
                new_blocks.append(blk)
                continue
            copied = json.loads(json.dumps(blk, ensure_ascii=False))
            txt_obj = copied.get("text")
            if isinstance(txt_obj, dict) and isinstance(txt_obj.get("text"), str):
                txt_obj["text"] = _replace_creation_badge_with_loaded(txt_obj["text"])
            new_blocks.append(copied)
        out["blocks"] = new_blocks
    return out


def build_quiz_list_select_blocks(
    quizzes: List[Dict[str, Any]],
    *,
    page: int = 0,
    topic_filter: Optional[str] = None,
    type_filters: Optional[List[str]] = None,
    selected_quiz: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """저장된 퀴즈 목록을 Slack radio_buttons + 검색/유형 필터 + 메인 게시 버튼 UI로 구성합니다."""
    clean_types = [str(t).strip() for t in (type_filters or []) if str(t).strip()]
    filter_parts: List[str] = []
    if topic_filter:
        filter_parts.append(f"주제 검색: `{topic_filter}`")
    if clean_types:
        filter_parts.append(f"유형: `{', '.join(clean_types)}`")
    filter_badge = f" | {' · '.join(filter_parts)}" if filter_parts else ""

    toolbar_meta = json.dumps(
        {"page": 0, "topic": topic_filter, "types": clean_types},
        ensure_ascii=False,
    )[:2000]

    toolbar_elements: List[Dict[str, Any]] = [
        {
            "type": "button",
            "style": "primary",
            "text": {"type": "plain_text", "text": "🔍 주제 검색 / 유형 필터"},
            "action_id": QUIZ_OPEN_FILTER_MODAL_ACTION_ID,
            "value": toolbar_meta,
        },
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "조건 초기화"},
            "action_id": QUIZ_RESET_FILTER_ACTION_ID,
            "value": toolbar_meta,
        },
        {
            "type": "button",
            "text": {"type": "plain_text", "text": "새로고침"},
            "action_id": QUIZ_REFRESH_ACTION_ID,
            "value": toolbar_meta,
        },
    ]

    if not quizzes:
        empty_msg = (
            f"📭 조건에 맞는 저장된 퀴즈가 없습니다.{filter_badge}"
            if filter_badge
            else "📭 저장된 퀴즈가 없습니다."
        )
        return {
            "text": empty_msg,
            "blocks": [
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": empty_msg},
                },
                {
                    "type": "actions",
                    "block_id": "quiz_list_toolbar",
                    "elements": toolbar_elements,
                },
            ],
        }

    total_count = len(quizzes)
    total_pages = max(1, math.ceil(total_count / QUIZ_PICKER_PAGE_SIZE))
    safe_page = max(0, min(int(page), total_pages - 1))

    start_idx = safe_page * QUIZ_PICKER_PAGE_SIZE
    page_items = quizzes[start_idx : start_idx + QUIZ_PICKER_PAGE_SIZE]

    radio_options = [
        _format_quiz_radio_option(q, index_num=start_idx + idx + 1)
        for idx, q in enumerate(page_items)
    ]

    initial_option: Optional[Dict[str, Any]] = None
    active_qid = str((selected_quiz or {}).get("quiz_id") or "").strip()
    if active_qid:
        for opt in radio_options:
            try:
                parsed_val = json.loads(opt["value"])
                if str(parsed_val.get("quiz_id") or "") == active_qid:
                    initial_option = opt
                    break
            except Exception:
                continue

    radio_element: Dict[str, Any] = {
        "type": "radio_buttons",
        "action_id": QUIZ_RADIO_ACTION_ID,
        "options": radio_options,
    }
    if initial_option:
        radio_element["initial_option"] = initial_option

    page_meta = json.dumps(
        {"page": safe_page, "topic": topic_filter, "types": clean_types},
        ensure_ascii=False,
    )[:2000]

    blocks: List[Dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"📚 *저장된 퀴즈 목록* (총 {total_count}건{filter_badge} · 페이지 {safe_page + 1}/{total_pages})\n"
                    "_라디오 버튼에서 퀴즈를 선택한 뒤 메인 채널에 게시할 수 있습니다._"
                ),
            },
        },
        {
            "type": "actions",
            "block_id": "quiz_list_toolbar",
            "elements": toolbar_elements,
        },
        {
            "type": "actions",
            "block_id": f"quiz_list_radio_p{safe_page}",
            "elements": [radio_element],
        },
        {
            "type": "actions",
            "block_id": "quiz_list_page_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "< 이전"},
                    "action_id": QUIZ_PAGE_PREV_ACTION_ID,
                    "value": page_meta,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"{safe_page + 1} / {total_pages}"},
                    "action_id": "quiz_list_page_noop",
                    "value": page_meta,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "다음 >"},
                    "action_id": QUIZ_PAGE_NEXT_ACTION_ID,
                    "value": page_meta,
                },
            ],
        },
    ]

    if active_qid:
        active_title = str((selected_quiz or {}).get("title") or "").strip()
        active_topic = (selected_quiz or {}).get("topic")
        action_val = json.dumps(
            {
                "quiz_id": active_qid,
                "topic": active_topic,
                "title": active_title,
                "page": safe_page,
                "topic_filter": topic_filter,
                "type_filters": clean_types,
            },
            ensure_ascii=False,
        )[:2000]

        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"🎯 *선택된 퀴즈:* *{active_title or active_qid}* (`{active_qid}`)",
                },
            }
        )
        blocks.append(
            {
                "type": "actions",
                "block_id": "quiz_list_item_actions",
                "elements": [
                    {
                        "type": "button",
                        "style": "primary",
                        "text": {"type": "plain_text", "text": "메인에 문제 풀기 / 상세 게시"},
                        "action_id": QUIZ_OPEN_DETAIL_ACTION_ID,
                        "value": action_val,
                    },
                ],
            }
        )

    return {
        "text": f"저장된 퀴즈 목록 ({total_count}건) — 라디오 버튼에서 퀴즈를 선택해 주세요.",
        "blocks": blocks,
    }


def register_quiz_list_message_ts(channel_id: str, msg_ts: Optional[str]) -> None:
    """새 퀴즈 목록 메시지가 올라올 때 채널의 최신 목록 ts를 기록합니다."""
    if not channel_id or not msg_ts:
        return
    with _QUIZ_LIST_LOCK:
        CHANNEL_LATEST_QUIZ_LIST_TS[channel_id] = str(msg_ts)


def expire_active_quiz_list(
    channel_id: str,
    client: Any,
    *,
    only_ts: Optional[str] = None,
    reason: str = "다른 요청 또는 작업이 진행되어 이전 퀴즈 목록 창이 비활성화되었습니다.",
) -> None:
    """활성 퀴즈 목록의 인터랙션 버튼을 제거하고 세션을 종료해 이후 클릭 오류를 방지합니다."""
    if not channel_id:
        return

    targets: List[tuple[str, Dict[str, Any]]] = []
    with _QUIZ_LIST_LOCK:
        latest_ts = CHANNEL_LATEST_QUIZ_LIST_TS.get(channel_id)
        target_ts = str(only_ts or latest_ts or "").strip()
        if target_ts:
            key = f"{channel_id}:{target_ts}"
            sess = ACTIVE_QUIZ_LIST_SESSIONS.pop(key, None)
            if sess is not None:
                targets.append((target_ts, sess))
            if CHANNEL_LATEST_QUIZ_LIST_TS.get(channel_id) == target_ts:
                CHANNEL_LATEST_QUIZ_LIST_TS.pop(channel_id, None)
        else:
            prefix = f"{channel_id}:"
            matched_keys = [k for k in ACTIVE_QUIZ_LIST_SESSIONS if k.startswith(prefix)]
            for k in matched_keys:
                sess = ACTIVE_QUIZ_LIST_SESSIONS.pop(k, None)
                ts_part = k.split(":", 1)[1]
                if sess is not None:
                    targets.append((ts_part, sess))
            CHANNEL_LATEST_QUIZ_LIST_TS.pop(channel_id, None)

    if client is None:
        return

    for ts_val, _ in targets:
        try:
            client.chat_update(
                channel=channel_id,
                ts=ts_val,
                text=reason,
                blocks=[
                    {
                        "type": "section",
                        "text": {"type": "mrkdwn", "text": f"🔒 _{reason}_"},
                    }
                ],
            )
        except Exception:
            pass


def _load_compact_quizzes(
    get_dbms_fn: Callable[[], Any],
    topic_query: Optional[str] = None,
    question_types: Optional[List[str]] = None,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """DB에서 전체 퀴즈를 읽은 뒤 (필터링된 목록, 전체 고유 문제 유형 목록)을 반환합니다."""
    dbms = get_dbms_fn()
    records = dbms.select_quizzes() or []
    all_compact = [
        {
            "quiz_id": r.get("quiz_id"),
            "topic": r.get("topic"),
            "title": r.get("title"),
            "question_type": r.get("question_type"),
            "is_essay": bool(r.get("is_essay")),
            "storage_mode": r.get("storage_mode", "sqlite"),
        }
        for r in records
        if isinstance(r, dict)
    ]
    all_types = sorted(
        {str(r.get("question_type")).strip() for r in all_compact if r.get("question_type")}
    )
    filtered = _filter_quizzes(
        all_compact,
        topic_query=topic_query,
        question_types=question_types,
    )
    return filtered, all_types


def register_quiz_list_handlers(
    bolt_app: App,
    *,
    get_dbms_fn: Callable[[], Any],
    invoke_tool_fn: Callable[..., Dict[str, Any]],
    format_response_fn: Callable[[str, Dict[str, Any]], Dict[str, Any]],
) -> None:
    """Quiz_list 라디오 선택 + 주제/유형 필터 모달 + 메인 게시 및 비활성화 핸들러를 등록합니다."""

    def _validate_active_session(
        channel_id: str,
        msg_ts: str,
        client: Any,
    ) -> Optional[Dict[str, Any]]:
        if not channel_id or not msg_ts:
            return None
        key = f"{channel_id}:{msg_ts}"
        with _QUIZ_LIST_LOCK:
            latest_ts = CHANNEL_LATEST_QUIZ_LIST_TS.get(channel_id)
            if latest_ts and latest_ts != msg_ts:
                sess = ACTIVE_QUIZ_LIST_SESSIONS.pop(key, None)
                stale = True
            else:
                sess = ACTIVE_QUIZ_LIST_SESSIONS.get(key)
                stale = False

        if stale:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=msg_ts,
                    text="다른 목록 창이 열려 비활성화되었습니다.",
                    blocks=[
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": "🔒 _다른 목록 창이 열려 비활성화되었습니다._",
                            },
                        }
                    ],
                )
            except Exception:
                pass
            return None

        if sess is None:
            filtered, all_types = _load_compact_quizzes(get_dbms_fn)
            sess = {
                "quizzes": filtered,
                "all_types": all_types,
                "page": 0,
                "topic_filter": None,
                "type_filters": [],
                "selected_quiz": None,
            }
            with _QUIZ_LIST_LOCK:
                ACTIVE_QUIZ_LIST_SESSIONS[key] = sess
                CHANNEL_LATEST_QUIZ_LIST_TS[channel_id] = msg_ts
        return sess

    def _update_message(client: Any, channel_id: str, msg_ts: str, sess: Dict[str, Any]) -> None:
        rendered = build_quiz_list_select_blocks(
            sess["quizzes"],
            page=sess.get("page", 0),
            topic_filter=sess.get("topic_filter"),
            type_filters=sess.get("type_filters"),
            selected_quiz=sess.get("selected_quiz"),
        )
        try:
            client.chat_update(
                channel=channel_id,
                ts=msg_ts,
                text=rendered["text"],
                blocks=rendered["blocks"],
            )
        except Exception:
            pass

    @bolt_app.action(QUIZ_RADIO_ACTION_ID)
    def _on_quiz_radio_select(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_active_session(channel_id, msg_ts, client)
        if not sess:
            return

        action = (body.get("actions") or [{}])[0]
        raw_val = ((action.get("selected_option") or {}).get("value")) or ""
        try:
            picked = json.loads(raw_val) if raw_val else {}
        except Exception:
            picked = {}

        sess["selected_quiz"] = picked if picked.get("quiz_id") else None
        _update_message(client, channel_id, msg_ts, sess)

    @bolt_app.action("quiz_list_page_noop")
    def _on_page_noop(ack):
        ack()

    @bolt_app.action(QUIZ_PAGE_PREV_ACTION_ID)
    def _on_quiz_page_prev(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_active_session(channel_id, msg_ts, client)
        if not sess:
            return

        action = (body.get("actions") or [{}])[0]
        try:
            meta = json.loads(action.get("value") or "{}")
        except Exception:
            meta = {}

        total_pages = max(1, math.ceil(len(sess["quizzes"]) / QUIZ_PICKER_PAGE_SIZE))
        cur_page = int(meta.get("page", sess.get("page", 0)))
        sess["page"] = (cur_page - 1) % total_pages
        _update_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(QUIZ_PAGE_NEXT_ACTION_ID)
    def _on_quiz_page_next(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_active_session(channel_id, msg_ts, client)
        if not sess:
            return

        action = (body.get("actions") or [{}])[0]
        try:
            meta = json.loads(action.get("value") or "{}")
        except Exception:
            meta = {}

        total_pages = max(1, math.ceil(len(sess["quizzes"]) / QUIZ_PICKER_PAGE_SIZE))
        cur_page = int(meta.get("page", sess.get("page", 0)))
        sess["page"] = (cur_page + 1) % total_pages
        _update_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(QUIZ_REFRESH_ACTION_ID)
    def _on_quiz_refresh(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_active_session(channel_id, msg_ts, client)
        if not sess:
            return

        filtered, all_types = _load_compact_quizzes(
            get_dbms_fn,
            topic_query=sess.get("topic_filter"),
            question_types=sess.get("type_filters"),
        )
        sess["quizzes"] = filtered
        sess["all_types"] = all_types
        sess["page"] = 0
        sess["selected_quiz"] = None
        _update_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(QUIZ_RESET_FILTER_ACTION_ID)
    def _on_quiz_reset_filter(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_active_session(channel_id, msg_ts, client)
        if not sess:
            return

        filtered, all_types = _load_compact_quizzes(get_dbms_fn)
        sess["quizzes"] = filtered
        sess["all_types"] = all_types
        sess["topic_filter"] = None
        sess["type_filters"] = []
        sess["page"] = 0
        sess["selected_quiz"] = None
        _update_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(QUIZ_OPEN_FILTER_MODAL_ACTION_ID)
    def _on_open_filter_modal(ack, body, client):
        ack()
        trigger_id = body.get("trigger_id")
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        if not trigger_id:
            return
        sess = _validate_active_session(channel_id, msg_ts, client)
        if not sess:
            return

        _, all_types = _load_compact_quizzes(get_dbms_fn)
        sess["all_types"] = all_types

        current_topic = str(sess.get("topic_filter") or "")
        current_types = set(sess.get("type_filters") or [])

        modal_blocks: List[Dict[str, Any]] = [
            {
                "type": "input",
                "block_id": "quiz_filter_topic_block",
                "optional": True,
                "label": {"type": "plain_text", "text": "주제 / 제목 검색 (일치 항목 전체 조회)"},
                "element": {
                    "type": "plain_text_input",
                    "action_id": "quiz_filter_topic_input",
                    "initial_value": current_topic,
                    "placeholder": {
                        "type": "plain_text",
                        "text": "예: AI, 아람코, 반도체 (비우면 전체 주제)",
                    },
                },
            }
        ]

        if all_types:
            type_options = [
                {"text": {"type": "plain_text", "text": t[:75]}, "value": t}
                for t in all_types[:100]
            ]
            init_opts = [opt for opt in type_options if opt["value"] in current_types]
            type_el: Dict[str, Any] = {
                "type": "checkboxes" if len(type_options) <= 10 else "multi_static_select",
                "action_id": "quiz_filter_type_select",
                "options": type_options,
            }
            if type_el["type"] == "multi_static_select":
                type_el["placeholder"] = {
                    "type": "plain_text",
                    "text": "문제 유형을 선택하세요 (복수 선택 가능)",
                }
            if init_opts:
                type_el["initial_options"] = init_opts

            modal_blocks.append(
                {
                    "type": "input",
                    "block_id": "quiz_filter_type_block",
                    "optional": True,
                    "label": {"type": "plain_text", "text": "문제 유형(카테고리) 선택"},
                    "element": type_el,
                }
            )

        client.views_open(
            trigger_id=trigger_id,
            view={
                "type": "modal",
                "callback_id": QUIZ_FILTER_MODAL_CALLBACK_ID,
                "private_metadata": json.dumps(
                    {"channel_id": channel_id, "message_ts": msg_ts},
                    ensure_ascii=False,
                ),
                "title": {"type": "plain_text", "text": "퀴즈 주제 검색 · 유형 선택"},
                "submit": {"type": "plain_text", "text": "조회 적용"},
                "close": {"type": "plain_text", "text": "취소"},
                "blocks": modal_blocks,
            },
        )

    @bolt_app.view(QUIZ_FILTER_MODAL_CALLBACK_ID)
    def _on_filter_modal_submit(ack, body, client):
        ack()
        view = body.get("view") or {}
        try:
            meta = json.loads(view.get("private_metadata") or "{}")
        except Exception:
            meta = {}

        channel_id = str(meta.get("channel_id") or "")
        msg_ts = str(meta.get("message_ts") or "")
        sess = _validate_active_session(channel_id, msg_ts, client)
        if not sess:
            return

        values = (view.get("state") or {}).get("values") or {}
        topic_query = str(
            ((values.get("quiz_filter_topic_block") or {}).get("quiz_filter_topic_input") or {}).get("value")
            or ""
        ).strip()
        selected_type_opts = (
            ((values.get("quiz_filter_type_block") or {}).get("quiz_filter_type_select") or {}).get(
                "selected_options"
            )
            or []
        )
        selected_types = [
            str(o.get("value")).strip() for o in selected_type_opts if o.get("value")
        ]

        filtered, all_types = _load_compact_quizzes(
            get_dbms_fn,
            topic_query=topic_query or None,
            question_types=selected_types,
        )
        sess["quizzes"] = filtered
        sess["all_types"] = all_types
        sess["topic_filter"] = topic_query or None
        sess["type_filters"] = selected_types
        sess["page"] = 0
        sess["selected_quiz"] = None
        _update_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(QUIZ_OPEN_DETAIL_ACTION_ID)
    def _on_quiz_open_detail(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        action = (body.get("actions") or [{}])[0]
        try:
            meta = json.loads(action.get("value") or "{}")
        except Exception:
            meta = {}

        qid = str(meta.get("quiz_id") or "").strip()
        if not qid or not channel_id:
            return

        # 메인에 게시한 뒤 목록 창 비활성화 (이후 중복/만료 클릭 방지)
        expire_active_quiz_list(
            channel_id=channel_id,
            client=client,
            only_ts=msg_ts or None,
            reason="선택한 퀴즈가 메인 채널에 게시되어 목록 창이 비활성화되었습니다.",
        )

        payload = invoke_tool_fn(
            "get_quiz_detail",
            {"quiz_id": qid, "topic": meta.get("topic")},
        )

        # 메인 카드 게시 + main_ts 저장을 동기화 스토어에 일임
        try:
            from main_quiz_card_sync import post_main_quiz_card

            post_main_quiz_card(
                client=client,
                channel_id=channel_id,
                quiz_or_payload=payload,
                tool_name="get_quiz_detail",
                is_loaded_from_saved=True,
            )
        except Exception:
            formatted = format_response_fn("get_quiz_detail", payload)
            loaded = _normalize_loaded_quiz_response(formatted)
            say_kwargs: Dict[str, Any] = {
                "channel": channel_id,
                "text": loaded.get("text") or "[저장된 퀴즈 불러옴]",
            }
            if loaded.get("blocks"):
                say_kwargs["blocks"] = loaded["blocks"]
            client.chat_postMessage(**say_kwargs)