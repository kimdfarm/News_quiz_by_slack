import importlib
import json
import math
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Set

import requests

PAGE_SIZE = 5

ACTIVE_RSS_PICKERS: Dict[str, Dict[str, Any]] = {}
_PICKER_LOCK = threading.Lock()

DEFAULT_RSS_LIMIT = 5
MIN_RSS_LIMIT = 1
MAX_RSS_LIMIT = 50
LIMIT_MODAL_CALLBACK_ID = "rss_picker_limit_modal_submit"


def get_rss_sources_map() -> Dict[str, Any]:
    """NEWS.crawler.rss_sources에서 RSS 소스 맵을 안전하게 가져옵니다."""
    mod = importlib.import_module("NEWS.crawler.rss_sources")

    fn = getattr(mod, "get_rss_sources_map", None)
    if callable(fn):
        res = fn()
        if isinstance(res, dict):
            return res

    for attr in (
        "DEFAULT_PRESS_RSS_MAP",
        "PRESS_RSS_MAP",
        "RSS_SOURCES_MAP",
        "DEFAULT_RSS_SOURCES",
        "RSS_SOURCES",
    ):
        val = getattr(mod, attr, None)
        if isinstance(val, dict) and val:
            return val

    for attr, val in vars(mod).items():
        if isinstance(val, dict) and val and not attr.startswith("_"):
            first_v = next(iter(val.values()), None)
            if isinstance(first_v, (str, list, tuple, dict)):
                return val

    return {}


def _safe_parse_int(raw_val: Any, default: Optional[int] = DEFAULT_RSS_LIMIT) -> Optional[int]:
    """문자열/공백/기호가 섞여도 오류 없이 안전하게 정수로 변환합니다."""
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        return default
    if isinstance(raw_val, int):
        return raw_val
    s = str(raw_val).strip()
    if not s:
        return default
    if s in ("최대", "전체", "max", "none", "None"):
        return None
    m = re.search(r"-?\d+", s)
    if not m:
        return default
    try:
        return int(m.group(0))
    except Exception:
        return default


def _normalize_limit(val: Any) -> Optional[int]:
    """None 또는 0 이하는 최대(None)로, 양수는 MIN~MAX 범위로 정규화합니다."""
    parsed = _safe_parse_int(val, default=DEFAULT_RSS_LIMIT)
    if parsed is None:
        return None
    if parsed <= 0:
        return None
    return max(MIN_RSS_LIMIT, min(MAX_RSS_LIMIT, parsed))


def _is_max_limit(session: Dict[str, Any]) -> bool:
    return session.get("limit") is None


def _format_m_value(session: Dict[str, Any]) -> str:
    """[-] [M] [+] 및 직접입력 표시용 M 값"""
    if session.get("limit") is None:
        return "최대"
    return f"{session['limit']}개"


def _call_slack_api(client: Any, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if client is not None:
        fn = getattr(client, method.replace(".", "_"), None)
        if callable(fn):
            resp = fn(**payload)
            return dict(resp) if hasattr(resp, "data") else (resp or {})

    token = (os.getenv("SLACK_BOT_TOKEN") or "").strip()
    if not token:
        return {"ok": False, "error": "missing_slack_bot_token"}

    r = requests.post(
        f"https://slack.com/api/{method}",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        },
        json=payload,
        timeout=10,
    )
    return r.json() if r.content else {"ok": False}


def _get_catalog_items(mode: str) -> List[str]:
    """
    mode == "press": 언론사/RSS 키 목록 (예: ["연합/종합", "연합/경제", ...])
    mode == "category": 중복 제거된 카테고리 목록 (예: ["종합", "경제", "IT", ...])
    """
    rss_map = get_rss_sources_map()
    if mode == "category":
        cats: List[str] = []
        seen: Set[str] = set()
        for key in rss_map.keys():
            cat = key.split("/", 1)[1].strip() if "/" in key else "종합"
            if cat and cat not in seen:
                seen.add(cat)
                cats.append(cat)
        return cats
    return list(rss_map.keys())


def build_rss_picker_blocks(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    mode: str = session["mode"]
    page: int = session["page"]
    selected: List[str] = session["selected"]
    selected_set = set(selected)

    items = _get_catalog_items(mode)
    total_pages = max(1, math.ceil(len(items) / PAGE_SIZE))
    page = max(0, min(page, total_pages - 1))
    session["page"] = page

    start_idx = page * PAGE_SIZE
    page_items = items[start_idx : start_idx + PAGE_SIZE]

    mode_label = "이름 (언론사/RSS)" if mode == "press" else "카테고리"
    mode_notice = (
        "현재 모드: *이름(언론사/RSS)* — 카테고리 모드로 전환하면 이전 선택은 초기화됩니다."
        if mode == "press"
        else "현재 모드: *카테고리* — 이름 모드로 전환하면 이전 선택은 초기화됩니다."
    )

    blocks: List[Dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*RSS 수동 수집 선택*\n{mode_notice}",
            },
        },
        {
            "type": "actions",
            "block_id": "rss_picker_mode_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "<"},
                    "action_id": "rss_picker_mode_prev",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": mode_label},
                    "action_id": "rss_picker_mode_noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ">"},
                    "action_id": "rss_picker_mode_next",
                },
            ],
        },
    ]

    if page_items:
        options = []
        initial_options = []
        for item in page_items:
            opt = {
                "text": {"type": "plain_text", "text": item},
                "value": item,
            }
            options.append(opt)
            if item in selected_set:
                initial_options.append(opt)

        checkbox_element: Dict[str, Any] = {
            "type": "checkboxes",
            "action_id": "rss_picker_checkboxes",
            "options": options,
        }
        if initial_options:
            checkbox_element["initial_options"] = initial_options

        blocks.append(
            {
                "type": "actions",
                "block_id": f"rss_picker_items_p{page}_{mode}",
                "elements": [checkbox_element],
            }
        )
    else:
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "_표시할 항목이 없습니다._"},
            }
        )

    blocks.append(
        {
            "type": "actions",
            "block_id": "rss_picker_page_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "<"},
                    "action_id": "rss_picker_page_prev",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"{page + 1}/{total_pages}"},
                    "action_id": "rss_picker_page_noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ">"},
                    "action_id": "rss_picker_page_next",
                },
            ],
        }
    )

    selected_preview = ", ".join(f"`{x}`" for x in selected) if selected else "`없음`"
    blocks.append(
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*선택된 항목 ({mode_label}):* [{selected_preview}]",
            },
        }
    )

    all_selected = len(items) > 0 and len(selected_set) == len(items)
    blocks.append(
        {
            "type": "actions",
            "block_id": "rss_picker_footer_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {
                        "type": "plain_text",
                        "text": "전체 해제" if all_selected else "전체 선택",
                    },
                    "action_id": "rss_picker_select_all",
                },
                {
                    "type": "button",
                    "style": "primary",
                    "text": {"type": "plain_text", "text": "선택 완료"},
                    "action_id": "rss_picker_submit",
                },
            ],
        }
    )

    input_mode = session.get("limit_input_mode", "button")  # "button" | "direct"
    is_max = _is_max_limit(session)
    m_label = _format_m_value(session)
    input_mode_label = "버튼" if input_mode == "button" else "직접입력"

    blocks.append(
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*피드당 수집 개수:* `{m_label}`"
                    + (" _(최대: 피드 끝까지 수집)_" if is_max else "")
                ),
            },
        }
    )

    # 1줄: (<) (버튼 / 직접입력) (>)   (최대)
    blocks.append(
        {
            "type": "actions",
            "block_id": "rss_picker_limit_mode_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "<"},
                    "action_id": "rss_picker_limit_mode_prev",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": input_mode_label},
                    "action_id": "rss_picker_limit_mode_noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ">"},
                    "action_id": "rss_picker_limit_mode_next",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "최대"},
                    "action_id": "rss_picker_limit_max",
                },
            ],
        }
    )

    # 2줄: 버튼 모드면 [-] [M] [+], 직접입력 모드면 [   M (숫자 입력)   ]
    if input_mode == "direct":
        blocks.append(
            {
                "type": "actions",
                "block_id": "rss_picker_limit_direct_bar",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": f"   {m_label} (숫자 입력)   "},
                        "action_id": "rss_picker_limit_edit",
                    },
                ],
            }
        )
    else:
        blocks.append(
            {
                "type": "actions",
                "block_id": "rss_picker_limit_step_bar",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "-"},
                        "action_id": "rss_picker_limit_dec",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": m_label},
                        "action_id": "rss_picker_limit_noop",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "+"},
                        "action_id": "rss_picker_limit_inc",
                    },
                ],
            }
        )

    return blocks


def open_rss_picker_limit_modal(body: Dict[str, Any], client: Any) -> None:
    trigger_id = body.get("trigger_id")
    channel_id = (body.get("channel") or {}).get("id") or ""
    message_ts = (body.get("message") or {}).get("ts") or ""
    if not trigger_id:
        return

    with _PICKER_LOCK:
        session = ACTIVE_RSS_PICKERS.get(channel_id)
        if not session or session.get("ts") != message_ts:
            return
        cur_limit = session.get("limit")

    initial_val = str(cur_limit if cur_limit is not None else DEFAULT_RSS_LIMIT)

    _call_slack_api(
        client,
        "views.open",
        {
            "trigger_id": trigger_id,
            "view": {
                "type": "modal",
                "callback_id": LIMIT_MODAL_CALLBACK_ID,
                "private_metadata": json.dumps(
                    {"channel_id": channel_id, "message_ts": message_ts},
                    ensure_ascii=False,
                ),
                "title": {"type": "plain_text", "text": "수집 개수 직접 입력"},
                "submit": {"type": "plain_text", "text": "적용"},
                "close": {"type": "plain_text", "text": "취소"},
                "blocks": [
                    {
                        "type": "input",
                        "block_id": "rss_picker_limit_input_block",
                        "label": {
                            "type": "plain_text",
                            "text": f"피드당 수집 개수 ({MIN_RSS_LIMIT}~{MAX_RSS_LIMIT}, 0 이하는 최대)",
                        },
                        "element": {
                            "type": "plain_text_input",
                            "action_id": "rss_picker_limit_input",
                            "initial_value": initial_val,
                            "placeholder": {
                                "type": "plain_text",
                                "text": "예: 10 (문자열 입력 시 안전 처리)",
                            },
                        },
                    }
                ],
            },
        },
    )


def handle_rss_picker_limit_modal_submit(
    body: Dict[str, Any], client: Any
) -> Dict[str, Any]:
    """문자열/특수문자/빈값 입력이 들어와도 예외 없이 안전하게 파싱해 반영합니다."""
    try:
        view = body.get("view") or {}
        meta_raw = view.get("private_metadata") or "{}"
        try:
            meta = json.loads(meta_raw)
        except Exception:
            meta = {}

        channel_id = str(meta.get("channel_id") or "")
        message_ts = str(meta.get("message_ts") or "")

        state_values = (view.get("state") or {}).get("values") or {}
        raw_input = (
            (
                (state_values.get("rss_picker_limit_input_block") or {})
                .get("rss_picker_limit_input")
                or {}
            ).get("value")
            or ""
        ).strip()

        parsed = _safe_parse_int(raw_input, default=None)
        if parsed is None:
            return {
                "response_action": "errors",
                "errors": {
                    "rss_picker_limit_input_block": (
                        f"올바른 숫자를 입력해 주세요. ({MIN_RSS_LIMIT}~{MAX_RSS_LIMIT}, 또는 0 입력 시 최대)"
                    )
                },
            }

        new_limit = _normalize_limit(parsed)

        with _PICKER_LOCK:
            session = ACTIVE_RSS_PICKERS.get(channel_id)
            if not session or session.get("ts") != message_ts:
                return {}
            session["limit"] = new_limit
            blocks = build_rss_picker_blocks(session)

        try:
            client.chat_update(
                channel=channel_id,
                ts=message_ts,
                text="RSS 수동 수집 대상을 선택해 주세요.",
                blocks=blocks,
            )
        except Exception:
            pass
    except Exception:
        pass

    return {}


def expire_active_picker(channel_id: str, client: Any, reason: str) -> None:
    with _PICKER_LOCK:
        session = ACTIVE_RSS_PICKERS.pop(channel_id, None)
    if not session:
        return

    ts = session.get("ts")
    if not ts:
        return
    try:
        client.chat_update(
            channel=channel_id,
            ts=ts,
            text=reason,
            blocks=[
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": reason},
                }
            ],
        )
    except Exception:
        pass


def open_rss_picker_for_slack_tool(
    channel: str,
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
    client: Any = None,
) -> Dict[str, Any]:
    if not channel:
        return {"status": "error", "message": "channel 값이 없습니다."}
    open_rss_picker(
        channel_id=channel,
        client=client,
        limit=limit,
        storage_mode=storage_mode,
    )
    return {
        "status": "ok",
        "opened_picker": True,
        "channel": channel,
    }


def open_rss_picker(
    channel_id: str,
    client: Any,
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
) -> None:
    expire_active_picker(
        channel_id=channel_id,
        client=client,
        reason="새 RSS 선택 창이 열려 이전 선택 창은 종료되었습니다.",
    )

    normalized_limit = _normalize_limit(limit)
    session: Dict[str, Any] = {
        "channel": channel_id,
        "ts": None,
        "mode": "press",
        "page": 0,
        "selected": [],
        "limit": normalized_limit,
        "limit_input_mode": "button",  # "button" | "direct"
        "storage_mode": storage_mode,
    }
    blocks = build_rss_picker_blocks(session)
    resp = client.chat_postMessage(
        channel=channel_id,
        text="RSS 수동 수집 대상을 선택해 주세요.",
        blocks=blocks,
    )
    session["ts"] = resp.get("ts")
    with _PICKER_LOCK:
        ACTIVE_RSS_PICKERS[channel_id] = session


def handle_rss_picker_action(
    action_id: str,
    body: Dict[str, Any],
    client: Any,
    on_submit_collect: Callable[[str, str, List[str], Optional[int], Optional[str]], None],
) -> None:
    channel_id = (body.get("channel") or {}).get("id") or ""
    message_ts = (body.get("message") or {}).get("ts") or ""

    with _PICKER_LOCK:
        session = ACTIVE_RSS_PICKERS.get(channel_id)
        if not session or session.get("ts") != message_ts:
            return

        if action_id in ("rss_picker_mode_prev", "rss_picker_mode_next"):
            session["mode"] = "category" if session["mode"] == "press" else "press"
            session["page"] = 0
            session["selected"] = []

        elif action_id == "rss_picker_page_prev":
            items = _get_catalog_items(session["mode"])
            total_pages = max(1, math.ceil(len(items) / PAGE_SIZE))
            session["page"] = (session["page"] - 1) % total_pages

        elif action_id == "rss_picker_page_next":
            items = _get_catalog_items(session["mode"])
            total_pages = max(1, math.ceil(len(items) / PAGE_SIZE))
            session["page"] = (session["page"] + 1) % total_pages

        elif action_id == "rss_picker_checkboxes":
            items = _get_catalog_items(session["mode"])
            start_idx = session["page"] * PAGE_SIZE
            page_items = set(items[start_idx : start_idx + PAGE_SIZE])

            actions = body.get("actions") or []
            checked_now = {
                opt.get("value")
                for act in actions
                for opt in (act.get("selected_options") or [])
                if opt.get("value")
            }
            kept = [x for x in session["selected"] if x not in page_items]
            for item in items[start_idx : start_idx + PAGE_SIZE]:
                if item in checked_now:
                    kept.append(item)
            session["selected"] = kept

        elif action_id == "rss_picker_select_all":
            items = _get_catalog_items(session["mode"])
            if len(session["selected"]) == len(items):
                session["selected"] = []
            else:
                session["selected"] = list(items)

        elif action_id == "rss_picker_submit":
            selected = list(session["selected"])
            mode = session["mode"]
            limit = _normalize_limit(session.get("limit"))
            storage_mode = session.get("storage_mode")
            if selected:
                ACTIVE_RSS_PICKERS.pop(channel_id, None)
                summary = ", ".join(f"`{x}`" for x in selected)
                limit_text = "최대(전체)" if limit is None else f"{limit}개"
                try:
                    client.chat_update(
                        channel=channel_id,
                        ts=message_ts,
                        text=f"RSS 선택 완료: {summary} ({limit_text})",
                        blocks=[
                            {
                                "type": "section",
                                "text": {
                                    "type": "mrkdwn",
                                    "text": (
                                        f"*RSS 수동 선택 완료* — 대상: [{summary}]"
                                        f" / 수집량: `{limit_text}`"
                                    ),
                                },
                            }
                        ],
                    )
                except Exception:
                    pass
                on_submit_collect(channel_id, mode, selected, limit, storage_mode)
                return

        elif action_id in ("rss_picker_limit_mode_prev", "rss_picker_limit_mode_next"):
            cur_mode = session.get("limit_input_mode", "button")
            session["limit_input_mode"] = "direct" if cur_mode == "button" else "button"

        elif action_id == "rss_picker_limit_max":
            session["limit"] = None

        elif action_id == "rss_picker_limit_dec":
            cur = _safe_parse_int(session.get("limit"), default=DEFAULT_RSS_LIMIT)
            base = DEFAULT_RSS_LIMIT if cur is None else cur
            session["limit"] = max(MIN_RSS_LIMIT, base - 1)

        elif action_id == "rss_picker_limit_inc":
            cur = _safe_parse_int(session.get("limit"), default=DEFAULT_RSS_LIMIT)
            base = DEFAULT_RSS_LIMIT if cur is None else cur
            session["limit"] = min(MAX_RSS_LIMIT, base + 1)

        blocks = build_rss_picker_blocks(session)

    try:
        client.chat_update(
            channel=channel_id,
            ts=message_ts,
            text="RSS 수동 수집 대상을 선택해 주세요.",
            blocks=blocks,
        )
    except Exception:
        pass