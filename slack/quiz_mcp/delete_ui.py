from __future__ import annotations

import json
import math
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from slack_bolt import App

DELETE_PICKER_PAGE_SIZE = 5
SLACK_DISPLAY_LIMIT = 100

DELETE_CONFIRM_BTN_ACTION_ID = "delete_quiz_confirm_btn"
DELETE_CANCEL_BTN_ACTION_ID = "delete_quiz_cancel_btn"
DELETE_DIRECT_FIND_BTN_ACTION_ID = "delete_quiz_direct_find_btn"

DELETE_CHECKBOX_ACTION_ID = "delete_quiz_checkboxes"
DELETE_PAGE_PREV_ACTION_ID = "delete_quiz_page_prev"
DELETE_PAGE_NEXT_ACTION_ID = "delete_quiz_page_next"
DELETE_SELECT_SHOWN_ALL_ACTION_ID = "delete_quiz_select_shown_all"
DELETE_SELECT_ALL_DATA_ACTION_ID = "delete_quiz_select_all_data"
DELETE_OPEN_FILTER_MODAL_ACTION_ID = "delete_quiz_open_filter_modal"
DELETE_RESET_FILTER_ACTION_ID = "delete_quiz_reset_filter"
DELETE_FILTER_MODAL_CALLBACK_ID = "delete_quiz_filter_modal_submit"
DELETE_EXECUTE_SELECTED_ACTION_ID = "delete_quiz_execute_selected"
DELETE_CANCEL_PICKER_ACTION_ID = "delete_quiz_cancel_picker"

# key: f"{channel_id}:{msg_ts}" -> 삭제 확인/직접 찾기 세션
ACTIVE_DELETE_SESSIONS: Dict[str, Dict[str, Any]] = {}
CHANNEL_LATEST_DELETE_TS: Dict[str, str] = {}
_DELETE_LOCK = threading.Lock()
def _is_delete_ok(res: Any) -> bool:
    if not isinstance(res, dict):
        return False
    inner = res.get("result") if isinstance(res.get("result"), dict) else res
    return bool(inner.get("deleted") or inner.get("ok"))

def _update_session_message(client: Any, channel_id: str, msg_ts: str, sess: Dict[str, Any]) -> None:
        if sess.get("mode") == "confirm":
            rendered = build_delete_confirm_blocks(
                sess.get("candidates") or [],
                query_text=sess.get("query_text"),
            )
        else:
            rendered = build_delete_direct_picker_blocks(sess)
        try:
            client.chat_update(
                channel=channel_id,
                ts=msg_ts,
                text=rendered["text"],
                blocks=rendered["blocks"],
            )
        except Exception:
            pass

def _is_tool_delete_success(res: Any) -> bool:
    if not isinstance(res, dict):
        return False
    inner = res.get("result") if isinstance(res.get("result"), dict) else res
    return bool(inner.get("deleted"))

def _format_quiz_checkbox_option(q: Dict[str, Any], index_num: int) -> Dict[str, Any]:
    """Slack checkboxes 옵션(text 최대 75자, description 최대 75자)을 생성합니다."""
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

    return {
        "text": {"type": "plain_text", "text": main_text},
        "description": {"type": "plain_text", "text": desc_text},
        "value": qid,
    }


def _filter_quizzes(
    quizzes: List[Dict[str, Any]],
    *,
    topic_query: Optional[str] = None,
    question_types: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """주제/제목 검색어 및 선택된 문제 유형으로 전체 퀴즈를 필터링합니다."""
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


def _load_all_compact_quizzes(get_dbms_fn: Callable[[], Any]) -> List[Dict[str, Any]]:
    dbms = get_dbms_fn()
    records = dbms.select_quizzes() or []
    return [
        {
            "quiz_id": str(r.get("quiz_id") or "").strip(),
            "topic": r.get("topic"),
            "title": r.get("title"),
            "question_type": r.get("question_type"),
            "is_essay": bool(r.get("is_essay")),
            "storage_mode": r.get("storage_mode", "sqlite"),
        }
        for r in records
        if isinstance(r, dict) and str(r.get("quiz_id") or "").strip()
    ]


def build_delete_confirm_blocks(
    candidates: List[Dict[str, Any]],
    *,
    query_text: Optional[str] = None,
) -> Dict[str, Any]:
    """유사도/검색으로 찾은 N개 삭제 후보를 안내하고 [직접 찾기] [삭제] [취소] 버튼을 구성합니다."""
    q_label = f"`{query_text}`" if query_text else "요청 조건"
    if not candidates:
        empty_msg = f"🔍 {q_label} 기준으로 삭제할 퀴즈를 찾지 못했습니다. [직접 찾기]로 목록에서 골라 삭제할 수 있습니다."
        return {
            "text": empty_msg,
            "blocks": [
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": empty_msg},
                },
                {
                    "type": "actions",
                    "block_id": "delete_confirm_empty_actions",
                    "elements": [
                        {
                            "type": "button",
                            "style": "primary",
                            "text": {"type": "plain_text", "text": "직접 찾기"},
                            "action_id": DELETE_DIRECT_FIND_BTN_ACTION_ID,
                            "value": json.dumps({"query": query_text}, ensure_ascii=False),
                        },
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "취소"},
                            "action_id": DELETE_CANCEL_BTN_ACTION_ID,
                            "value": "cancel",
                        },
                    ],
                },
            ],
        }

    found_names = ", ".join(
        f"*{str(c.get('title') or c.get('topic') or c.get('quiz_id'))}* (`{c.get('quiz_id')}`)"
        for c in candidates[:10]
    )
    more_note = f" 외 {len(candidates) - 10}건" if len(candidates) > 10 else ""

    detail_lines: List[str] = []
    for idx, c in enumerate(candidates[:10], start=1):
        qid = c.get("quiz_id") or "-"
        title = c.get("title") or "-"
        topic = c.get("topic") or "-"
        qtype = c.get("question_type") or "-"
        score = c.get("_similarity")
        score_str = f" · 유사도 `{score:.2f}`" if isinstance(score, (int, float)) else ""
        detail_lines.append(
            f"`{idx}.` *{title}* (`{qid}` · 주제: `{topic}` · `{qtype}`{score_str})"
        )
    if len(candidates) > 10:
        detail_lines.append(f"_...외 {len(candidates) - 10}건_")

    header_text = (
        f"🗑️ {q_label} 기준으로 {found_names}{more_note}들이 발견했습니다. *삭제하시겠습니까?*"
    )

    blocks: List[Dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"{header_text}\n\n" + "\n".join(detail_lines),
            },
        },
        {
            "type": "actions",
            "block_id": "delete_confirm_actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "직접 찾기"},
                    "action_id": DELETE_DIRECT_FIND_BTN_ACTION_ID,
                    "value": json.dumps({"query": query_text}, ensure_ascii=False),
                },
                {
                    "type": "button",
                    "style": "danger",
                    "text": {"type": "plain_text", "text": "삭제"},
                    "action_id": DELETE_CONFIRM_BTN_ACTION_ID,
                    "value": json.dumps({"query": query_text}, ensure_ascii=False),
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "취소"},
                    "action_id": DELETE_CANCEL_BTN_ACTION_ID,
                    "value": "cancel",
                },
            ],
        },
    ]

    return {
        "text": header_text,
        "blocks": blocks,
    }


def _get_effective_selected_ids(session: Dict[str, Any]) -> List[str]:
    """전체 데이터 선택 모드이면 전체 필터링 ID를, 아니면 Slack 표시 범위 내 선택 ID를 반환합니다."""
    if session.get("select_all_data"):
        return [
            str(it.get("quiz_id"))
            for it in (session.get("filtered_quizzes") or [])
            if str(it.get("quiz_id") or "").strip()
        ]
    shown_ids = {
        str(it.get("quiz_id"))
        for it in (session.get("filtered_quizzes") or [])[:SLACK_DISPLAY_LIMIT]
        if str(it.get("quiz_id") or "").strip()
    }
    return [
        str(qid)
        for qid in (session.get("selected_ids") or [])
        if str(qid) in shown_ids
    ]


def build_delete_direct_picker_blocks(session: Dict[str, Any]) -> Dict[str, Any]:
    """Quiz_list 기반 체크박스 선택 + 2종 전체선택 + [~~건] [slack에 나타낸 자료 수/ 전체 자료 수] UI를 구성합니다."""
    filtered: List[Dict[str, Any]] = list(session.get("filtered_quizzes") or [])
    total_data_count = len(filtered)
    shown_items = filtered[:SLACK_DISPLAY_LIMIT]
    shown_count = len(shown_items)

    page = int(session.get("page", 0))
    total_pages = max(1, math.ceil(shown_count / DELETE_PICKER_PAGE_SIZE))
    page = max(0, min(page, total_pages - 1))
    session["page"] = page

    topic_filter = session.get("topic_filter")
    type_filters = list(session.get("type_filters") or [])

    selected_ids = _get_effective_selected_ids(session)
    selected_set = set(selected_ids)
    selected_count = len(selected_ids)

    filter_parts: List[str] = []
    if topic_filter:
        filter_parts.append(f"주제 검색: `{topic_filter}`")
    if type_filters:
        filter_parts.append(f"유형: `{', '.join(type_filters)}`")
    filter_badge = f" | {' · '.join(filter_parts)}" if filter_parts else ""

    mode_badge = " (전체 데이터 선택 모드)" if session.get("select_all_data") else ""

    blocks: List[Dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"🗑️ *삭제할 퀴즈 직접 찾기 (체크박스 선택)*{filter_badge}\n"
                    f"*[{selected_count}건]*  *[{shown_count} / {total_data_count}]*{mode_badge}"
                ),
            },
        },
        {
            "type": "actions",
            "block_id": "delete_picker_filter_bar",
            "elements": [
                {
                    "type": "button",
                    "style": "primary",
                    "text": {"type": "plain_text", "text": "🔍 주제 검색 / 유형 필터"},
                    "action_id": DELETE_OPEN_FILTER_MODAL_ACTION_ID,
                    "value": "open_filter",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "조건 초기화"},
                    "action_id": DELETE_RESET_FILTER_ACTION_ID,
                    "value": "reset_filter",
                },
            ],
        },
    ]

    start_idx = page * DELETE_PICKER_PAGE_SIZE
    page_items = shown_items[start_idx : start_idx + DELETE_PICKER_PAGE_SIZE]

    if page_items:
        options = []
        initial_options = []
        for idx, item in enumerate(page_items):
            opt = _format_quiz_checkbox_option(item, index_num=start_idx + idx + 1)
            options.append(opt)
            if item["quiz_id"] in selected_set:
                initial_options.append(opt)

        cb_element: Dict[str, Any] = {
            "type": "checkboxes",
            "action_id": DELETE_CHECKBOX_ACTION_ID,
            "options": options,
        }
        if initial_options:
            cb_element["initial_options"] = initial_options

        blocks.append(
            {
                "type": "actions",
                "block_id": f"delete_picker_items_p{page}",
                "elements": [cb_element],
            }
        )
    else:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "_조건에 맞는 삭제 대상 퀴즈가 없습니다._",
                },
            }
        )

    blocks.append(
        {
            "type": "actions",
            "block_id": "delete_picker_page_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "< 이전"},
                    "action_id": DELETE_PAGE_PREV_ACTION_ID,
                    "value": "prev",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"{page + 1} / {total_pages}"},
                    "action_id": "delete_picker_page_noop",
                    "value": "noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "다음 >"},
                    "action_id": DELETE_PAGE_NEXT_ACTION_ID,
                    "value": "next",
                },
            ],
        }
    )

    blocks.append(
        {
            "type": "actions",
            "block_id": "delete_picker_select_all_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"전체 선택 (Slack 표시 {shown_count}건)"},
                    "action_id": DELETE_SELECT_SHOWN_ALL_ACTION_ID,
                    "value": "select_shown_all",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"전체 선택 (전체 {total_data_count}건)"},
                    "action_id": DELETE_SELECT_ALL_DATA_ACTION_ID,
                    "value": "select_all_data",
                },
            ],
        }
    )

    blocks.append(
        {
            "type": "actions",
            "block_id": "delete_picker_submit_bar",
            "elements": [
                {
                    "type": "button",
                    "style": "danger",
                    "text": {"type": "plain_text", "text": f"선택 항목 삭제 ({selected_count}건)"},
                    "action_id": DELETE_EXECUTE_SELECTED_ACTION_ID,
                    "value": "execute_delete",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "취소"},
                    "action_id": DELETE_CANCEL_PICKER_ACTION_ID,
                    "value": "cancel_picker",
                },
            ],
        }
    )

    return {
        "text": f"삭제할 퀴즈 직접 찾기 [{selected_count}건] [{shown_count} / {total_data_count}]",
        "blocks": blocks,
    }


def register_delete_message_ts(channel_id: str, msg_ts: Optional[str]) -> None:
    if not channel_id or not msg_ts:
        return
    with _DELETE_LOCK:
        CHANNEL_LATEST_DELETE_TS[channel_id] = str(msg_ts)


def expire_active_delete_ui(
    channel_id: str,
    client: Any,
    *,
    only_ts: Optional[str] = None,
    reason: str = "다른 요청 또는 작업이 진행되어 삭제 선택 창이 비활성화되었습니다.",
) -> None:
    """활성 삭제 확인/직접 찾기 UI를 잠금 처리하고 세션을 정리합니다."""
    if not channel_id:
        return

    targets: List[str] = []
    with _DELETE_LOCK:
        latest_ts = CHANNEL_LATEST_DELETE_TS.get(channel_id)
        target_ts = str(only_ts or latest_ts or "").strip()
        if target_ts:
            key = f"{channel_id}:{target_ts}"
            if ACTIVE_DELETE_SESSIONS.pop(key, None) is not None:
                targets.append(target_ts)
            if CHANNEL_LATEST_DELETE_TS.get(channel_id) == target_ts:
                CHANNEL_LATEST_DELETE_TS.pop(channel_id, None)
        else:
            prefix = f"{channel_id}:"
            for k in [k for k in ACTIVE_DELETE_SESSIONS if k.startswith(prefix)]:
                if ACTIVE_DELETE_SESSIONS.pop(k, None) is not None:
                    targets.append(k.split(":", 1)[1])
            CHANNEL_LATEST_DELETE_TS.pop(channel_id, None)

    if client is None:
        return

    for ts_val in targets:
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


def open_delete_confirm_message(
    *,
    channel_id: str,
    client: Any,
    candidates: List[Dict[str, Any]],
    query_text: Optional[str] = None,
    thread_ts: Optional[str] = None,
) -> None:
    """삭제 후보 N개를 안내하고 [직접 찾기] [삭제] [취소] 창을 게시합니다."""
    expire_active_delete_ui(
        channel_id=channel_id,
        client=client,
        reason="새 삭제 요청이 입력되어 이전 삭제 창이 비활성화되었습니다.",
    )

    rendered = build_delete_confirm_blocks(candidates, query_text=query_text)
    post_kwargs: Dict[str, Any] = {
        "channel": channel_id,
        "text": rendered["text"],
        "blocks": rendered["blocks"],
    }
    if thread_ts:
        post_kwargs["thread_ts"] = thread_ts

    resp = client.chat_postMessage(**post_kwargs)
    msg_ts = str(resp.get("ts") or "")
    if msg_ts:
        key = f"{channel_id}:{msg_ts}"
        with _DELETE_LOCK:
            ACTIVE_DELETE_SESSIONS[key] = {
                "mode": "confirm",
                "query_text": query_text,
                "candidates": list(candidates or []),
                "filtered_quizzes": [],
                "page": 0,
                "topic_filter": None,
                "type_filters": [],
                "selected_ids": [],
                "select_all_data": False,
            }
            CHANNEL_LATEST_DELETE_TS[channel_id] = msg_ts


def register_delete_quiz_handlers(
    bolt_app: App,
    *,
    get_dbms_fn: Callable[[], Any],
    invoke_tool_fn: Callable[..., Dict[str, Any]],
) -> None:
    """delect_ui의 [직접 찾기/삭제/취소] 및 체크박스 직접 선택/삭제 핸들러를 등록합니다."""

    def _validate_session(channel_id: str, msg_ts: str, client: Any) -> Optional[Dict[str, Any]]:
        if not channel_id or not msg_ts:
            return None
        key = f"{channel_id}:{msg_ts}"
        with _DELETE_LOCK:
            latest_ts = CHANNEL_LATEST_DELETE_TS.get(channel_id)
            if latest_ts and latest_ts != msg_ts:
                ACTIVE_DELETE_SESSIONS.pop(key, None)
                stale = True
            else:
                sess = ACTIVE_DELETE_SESSIONS.get(key)
                stale = False

        if stale:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=msg_ts,
                    text="다른 삭제 창이 열려 비활성화되었습니다.",
                    blocks=[
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": "🔒 _다른 삭제 창이 열려 비활성화되었습니다._",
                            },
                        }
                    ],
                )
            except Exception:
                pass
            return None

        if sess is None:
            all_items = _load_all_compact_quizzes(get_dbms_fn)
            sess = {
                "mode": "picker",
                "query_text": None,
                "candidates": [],
                "filtered_quizzes": all_items,
                "page": 0,
                "topic_filter": None,
                "type_filters": [],
                "selected_ids": [],
                "select_all_data": False,
            }
            with _DELETE_LOCK:
                ACTIVE_DELETE_SESSIONS[key] = sess
                CHANNEL_LATEST_DELETE_TS[channel_id] = msg_ts
        return sess

    def _refresh_picker_session(sess: Dict[str, Any]) -> None:
        all_items = _load_all_compact_quizzes(get_dbms_fn)
        filtered = _filter_quizzes(
            all_items,
            topic_query=sess.get("topic_filter"),
            question_types=sess.get("type_filters"),
        )
        sess["filtered_quizzes"] = filtered
        valid_ids = {it["quiz_id"] for it in filtered}
        sess["selected_ids"] = [qid for qid in (sess.get("selected_ids") or []) if qid in valid_ids]
        if not sess.get("select_all_data"):
            sess["select_all_data"] = False

    def _update_picker_message(client: Any, channel_id: str, msg_ts: str, sess: Dict[str, Any]) -> None:
        rendered = build_delete_direct_picker_blocks(sess)
        try:
            client.chat_update(
                channel=channel_id,
                ts=msg_ts,
                text=rendered["text"],
                blocks=rendered["blocks"],
            )
        except Exception:
            pass

    @bolt_app.action(DELETE_DIRECT_FIND_BTN_ACTION_ID)
    def _on_direct_find(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        all_items = _load_all_compact_quizzes(get_dbms_fn)
        sess["mode"] = "picker"
        sess["filtered_quizzes"] = all_items
        sess["page"] = 0
        sess["topic_filter"] = None
        sess["type_filters"] = []
        sess["selected_ids"] = []
        sess["select_all_data"] = False
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_CONFIRM_BTN_ACTION_ID)
    def _on_confirm_delete(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        candidates = list(sess.get("candidates") or [])
        deleted_titles: List[str] = []
        failed_ids: List[str] = []

        for c in candidates:
            qid = str(c.get("quiz_id") or "").strip()
            title_label = str(c.get("title") or c.get("topic") or qid)
            if not qid:
                continue
            res = invoke_tool_fn("delete_quiz", {"quiz_id": qid})
            if _is_tool_delete_success(res):
                deleted_titles.append(title_label)
            else:
                failed_ids.append(qid)

        expire_active_delete_ui(
            channel_id=channel_id,
            client=client,
            only_ts=msg_ts,
            reason=f"삭제 처리가 완료되었습니다. ({len(deleted_titles)}건 삭제)",
        )

        summary = f"🗑️ *삭제 완료*: 총 *{len(deleted_titles)}건* 삭제됨"
        if deleted_titles:
            summary += "\n• " + "\n• ".join(deleted_titles[:15])
        if failed_ids:
            summary += f"\n⚠️ 실패 ID: `{', '.join(failed_ids)}`"

        if channel_id:
            client.chat_postMessage(channel=channel_id, text=summary)

    @bolt_app.action(DELETE_CANCEL_BTN_ACTION_ID)
    @bolt_app.action(DELETE_CANCEL_PICKER_ACTION_ID)
    def _on_cancel_delete(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        expire_active_delete_ui(
            channel_id=channel_id,
            client=client,
            only_ts=msg_ts or None,
            reason="삭제 요청이 취소되어 창이 비활성화되었습니다.",
        )

    @bolt_app.action("delete_picker_page_noop")
    def _on_page_noop(ack):
        ack()

    @bolt_app.action(DELETE_PAGE_PREV_ACTION_ID)
    def _on_page_prev(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return
        shown_count = min(len(sess.get("filtered_quizzes") or []), SLACK_DISPLAY_LIMIT)
        total_pages = max(1, math.ceil(shown_count / DELETE_PICKER_PAGE_SIZE))
        sess["page"] = (int(sess.get("page", 0)) - 1) % total_pages
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_PAGE_NEXT_ACTION_ID)
    def _on_page_next(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return
        shown_count = min(len(sess.get("filtered_quizzes") or []), SLACK_DISPLAY_LIMIT)
        total_pages = max(1, math.ceil(shown_count / DELETE_PICKER_PAGE_SIZE))
        sess["page"] = (int(sess.get("page", 0)) + 1) % total_pages
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_CHECKBOX_ACTION_ID)
    def _on_checkbox_change(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        shown_items = (sess.get("filtered_quizzes") or [])[:SLACK_DISPLAY_LIMIT]
        start_idx = int(sess.get("page", 0)) * DELETE_PICKER_PAGE_SIZE
        page_ids = {it["quiz_id"] for it in shown_items[start_idx : start_idx + DELETE_PICKER_PAGE_SIZE]}

        actions = body.get("actions") or []
        checked_now = {
            str(opt.get("value")).strip()
            for act in actions
            for opt in (act.get("selected_options") or [])
            if opt.get("value")
        }

        if sess.get("select_all_data"):
            base_ids = [it["quiz_id"] for it in shown_items]
            sess["select_all_data"] = False
        else:
            base_ids = list(sess.get("selected_ids") or [])

        kept = [qid for qid in base_ids if qid not in page_ids]
        for it in shown_items[start_idx : start_idx + DELETE_PICKER_PAGE_SIZE]:
            if it["quiz_id"] in checked_now:
                kept.append(it["quiz_id"])
        sess["selected_ids"] = kept
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_SELECT_SHOWN_ALL_ACTION_ID)
    def _on_select_shown_all(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        shown_ids = [
            it["quiz_id"]
            for it in (sess.get("filtered_quizzes") or [])[:SLACK_DISPLAY_LIMIT]
        ]
        current_set = set(_get_effective_selected_ids(sess))
        sess["select_all_data"] = False
        if shown_ids and all(qid in current_set for qid in shown_ids):
            sess["selected_ids"] = []
        else:
            sess["selected_ids"] = shown_ids
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_SELECT_ALL_DATA_ACTION_ID)
    def _on_select_all_data(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        all_ids = [
            it["quiz_id"]
            for it in (sess.get("filtered_quizzes") or [])
        ]
        if sess.get("select_all_data"):
            sess["select_all_data"] = False
            sess["selected_ids"] = []
        else:
            sess["select_all_data"] = True
            sess["selected_ids"] = all_ids[:SLACK_DISPLAY_LIMIT]
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_RESET_FILTER_ACTION_ID)
    def _on_reset_filter(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        sess["topic_filter"] = None
        sess["type_filters"] = []
        sess["page"] = 0
        sess["selected_ids"] = []
        sess["select_all_data"] = False
        _refresh_picker_session(sess)
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_OPEN_FILTER_MODAL_ACTION_ID)
    def _on_open_filter_modal(ack, body, client):
        ack()
        trigger_id = body.get("trigger_id")
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        if not trigger_id:
            return
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        all_items = _load_all_compact_quizzes(get_dbms_fn)
        all_types = sorted(
            {str(it.get("question_type")).strip() for it in all_items if it.get("question_type")}
        )
        current_topic = str(sess.get("topic_filter") or "")
        current_types = set(sess.get("type_filters") or [])

        modal_blocks: List[Dict[str, Any]] = [
            {
                "type": "input",
                "block_id": "delete_filter_topic_block",
                "optional": True,
                "label": {"type": "plain_text", "text": "주제 / 제목 검색"},
                "element": {
                    "type": "plain_text_input",
                    "action_id": "delete_filter_topic_input",
                    "initial_value": current_topic,
                    "placeholder": {"type": "plain_text", "text": "예: AI, 반도체 (비우면 전체)"},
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
                "action_id": "delete_filter_type_select",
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
                    "block_id": "delete_filter_type_block",
                    "optional": True,
                    "label": {"type": "plain_text", "text": "문제 유형 선택"},
                    "element": type_el,
                }
            )

        client.views_open(
            trigger_id=trigger_id,
            view={
                "type": "modal",
                "callback_id": DELETE_FILTER_MODAL_CALLBACK_ID,
                "private_metadata": json.dumps(
                    {"channel_id": channel_id, "message_ts": msg_ts},
                    ensure_ascii=False,
                ),
                "title": {"type": "plain_text", "text": "삭제 대상 주제 · 유형 검색"},
                "submit": {"type": "plain_text", "text": "적용"},
                "close": {"type": "plain_text", "text": "취소"},
                "blocks": modal_blocks,
            },
        )

    @bolt_app.view(DELETE_FILTER_MODAL_CALLBACK_ID)
    def _on_filter_modal_submit(ack, body, client):
        ack()
        view = body.get("view") or {}
        try:
            meta = json.loads(view.get("private_metadata") or "{}")
        except Exception:
            meta = {}
        channel_id = str(meta.get("channel_id") or "")
        msg_ts = str(meta.get("message_ts") or "")
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        values = (view.get("state") or {}).get("values") or {}
        topic_q = str(
            ((values.get("delete_filter_topic_block") or {}).get("delete_filter_topic_input") or {}).get("value")
            or ""
        ).strip()
        type_opts = (
            ((values.get("delete_filter_type_block") or {}).get("delete_filter_type_select") or {}).get(
                "selected_options"
            )
            or []
        )
        selected_types = [str(o.get("value")).strip() for o in type_opts if o.get("value")]

        sess["topic_filter"] = topic_q or None
        sess["type_filters"] = selected_types
        sess["page"] = 0
        sess["selected_ids"] = []
        sess["select_all_data"] = False
        _refresh_picker_session(sess)
        _update_picker_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_EXECUTE_SELECTED_ACTION_ID)
    def _on_execute_selected_delete(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        target_ids = _get_effective_selected_ids(sess)
        if not target_ids:
            client.chat_postMessage(
                channel=channel_id,
                text="⚠️ 삭제할 퀴즈를 먼저 체크박스로 선택해 주세요.",
            )
            return

        by_id = {
            str(it.get("quiz_id")).strip(): dict(it)
            for it in (sess.get("filtered_quizzes") or [])
            if str(it.get("quiz_id") or "").strip()
        }
        selected_candidates: List[Dict[str, Any]] = [
            by_id.get(qid, {"quiz_id": qid, "title": qid})
            for qid in target_ids
        ]

        # 2 -> 1(확인 단계)로 전환
        sess["mode"] = "confirm"
        sess["candidates"] = selected_candidates
        sess["query_text"] = f"직접 선택 {len(selected_candidates)}건"
        _update_session_message(client, channel_id, msg_ts, sess)

    @bolt_app.action(DELETE_CONFIRM_BTN_ACTION_ID)
    def _on_confirm_delete(ack, body, client):
        ack()
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_ts = ((body.get("message") or {}).get("ts")) or ""
        sess = _validate_session(channel_id, msg_ts, client)
        if not sess:
            return

        candidates = list(sess.get("candidates") or [])
        deleted_titles: List[str] = []
        failed_ids: List[str] = []

        # 1(확인 후) -> 3(고유 quiz_id별 실제 삭제)
        for c in candidates:
            qid = str(c.get("quiz_id") or "").strip()
            title_label = str(c.get("title") or c.get("topic") or qid)
            if not qid:
                continue
            res = invoke_tool_fn("delete_quiz", {"quiz_id": qid})
            if _is_delete_ok(res):
                deleted_titles.append(title_label)
            else:
                failed_ids.append(qid)

        expire_active_delete_ui(
            channel_id=channel_id,
            client=client,
            only_ts=msg_ts,
            reason=f"삭제 처리가 완료되었습니다. ({len(deleted_titles)}건 삭제)",
        )

        summary = f"🗑️ *삭제 완료*: 총 *{len(deleted_titles)}건* 삭제됨"
        if deleted_titles:
            summary += "\n• " + "\n• ".join(deleted_titles[:15])
        if failed_ids:
            summary += f"\n⚠️ 실패 ID: `{', '.join(failed_ids)}`"

        if channel_id:
            client.chat_postMessage(channel=channel_id, text=summary)