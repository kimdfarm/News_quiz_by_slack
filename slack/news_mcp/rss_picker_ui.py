from datetime import datetime, timedelta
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
SCHEDULE_MODAL_CALLBACK_ID = "rss_picker_schedule_modal_submit"

DEFAULT_INTERVAL_HOURS = 0
DEFAULT_INTERVAL_MINUTES = 5
MIN_INTERVAL_SECONDS = 5
MAX_INTERVAL_MINUTES = 1440

WEEKDAY_MAP_KR: Dict[str, int] = {
    "월": 0,
    "월요일": 0,
    "화": 1,
    "화요일": 1,
    "수": 2,
    "수요일": 2,
    "목": 3,
    "목요일": 3,
    "금": 4,
    "금요일": 4,
    "토": 5,
    "토요일": 5,
    "일": 6,
    "일요일": 6,
}
WEEKDAY_NAMES_KR: List[str] = [
    "월요일",
    "화요일",
    "수요일",
    "목요일",
    "금요일",
    "토요일",
    "일요일",
]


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


def _clamp_int(val: Any, min_v: int, max_v: int, default: int) -> int:
    parsed = _safe_parse_int(val, default=default)
    if parsed is None:
        return default
    return max(min_v, min(max_v, parsed))


def _normalize_limit(val: Any) -> Optional[int]:
    """None 또는 0 이하는 최대(None)로, 양수는 MIN~MAX 범위로 정규화합니다."""
    parsed = _safe_parse_int(val, default=DEFAULT_RSS_LIMIT)
    if parsed is None:
        return None
    if parsed <= 0:
        return None
    return max(MIN_RSS_LIMIT, min(MAX_RSS_LIMIT, parsed))


def _get_duration_hm(session: Dict[str, Any]) -> tuple[int, int]:
    """N시간 M분 동안 모드의 독립 (hours, minutes) 반환. 0시간 0분이면 최소 1분 보장."""
    h = _clamp_int(session.get("duration_hours"), 0, 72, 0)
    m = _clamp_int(session.get("duration_minutes"), 0, 59, 10)
    if h == 0 and m == 0:
        m = 1
    return h, m


def _get_interval_hm(session: Dict[str, Any]) -> tuple[int, int]:
    """반복 주기의 독립 (hours, minutes) 반환. 0시간 0분이면 최소 1분 보장."""
    h = _clamp_int(
        session.get("interval_hours"),
        0,
        48,
        DEFAULT_INTERVAL_HOURS,
    )
    m = _clamp_int(
        session.get("interval_minutes"),
        0,
        59,
        DEFAULT_INTERVAL_MINUTES,
    )
    if h == 0 and m == 0:
        m = 1
    return h, m


def _get_interval_seconds(session: Dict[str, Any]) -> float:
    h, m = _get_interval_hm(session)
    total_sec = float(h * 3600 + m * 60)
    return max(float(MIN_INTERVAL_SECONDS), total_sec)


def _format_hm_label(hours: int, minutes: int, suffix: str = "") -> str:
    if hours and minutes:
        core = f"{hours}시간 {minutes}분"
    elif hours:
        core = f"{hours}시간"
    else:
        core = f"{minutes}분"
    return f"{core}{suffix}".strip()


def _get_until_wd_hms(session: Dict[str, Any]) -> tuple[Optional[int], int, int, int]:
    """독립된 (요일 또는 None, 시, 분, 초) 반환"""
    raw_wd = session.get("until_weekday")
    wd: Optional[int]
    if raw_wd is None or raw_wd == "":
        wd = None
    else:
        wd = _clamp_int(raw_wd, 0, 6, 0)
    hour = _clamp_int(session.get("until_hour"), 0, 23, 18)
    minute = _clamp_int(session.get("until_minute"), 0, 59, 0)
    second = _clamp_int(session.get("until_second"), 0, 59, 0)
    return wd, hour, minute, second


def _resolve_target_deadline(session: Dict[str, Any], now: Optional[datetime] = None) -> datetime:
    base = now or datetime.now()
    period_mode = session.get("period_mode", "duration")

    if period_mode == "duration":
        dh, dm = _get_duration_hm(session)
        return base + timedelta(hours=dh, minutes=dm)

    wd, hour, minute, second = _get_until_wd_hms(session)
    if wd is not None:
        days_ahead = (wd - base.weekday()) % 7
        candidate = (base + timedelta(days=days_ahead)).replace(
            hour=hour, minute=minute, second=second, microsecond=0
        )
        if candidate <= base:
            candidate += timedelta(days=7)
        return candidate

    candidate = base.replace(
        hour=hour, minute=minute, second=second, microsecond=0
    )
    if candidate <= base:
        candidate += timedelta(days=1)
    return candidate


def _format_period_summary(session: Dict[str, Any]) -> str:
    period_mode = session.get("period_mode", "duration")
    if period_mode == "duration":
        dh, dm = _get_duration_hm(session)
        return _format_hm_label(dh, dm, " 동안")

    wd, hour, minute, second = _get_until_wd_hms(session)
    time_str = f"{hour:02d}시 {minute:02d}분 {second:02d}초까지"
    if wd is not None:
        return f"{WEEKDAY_NAMES_KR[wd]} {time_str}"
    return f"오늘/다음 {time_str}"


def _parse_duration_hm_input(raw_text: str) -> Optional[tuple[int, int]]:
    """'1시간 30분', '90분', '2시간', '45' 등을 독립 (hours, minutes)로 파싱합니다."""
    s = (raw_text or "").strip()
    if not s:
        return None
    h_match = re.search(r"(\d+)\s*시간", s)
    m_match = re.search(r"(\d+)\s*분", s)
    if h_match or m_match:
        h = int(h_match.group(1)) if h_match else 0
        m = int(m_match.group(1)) if m_match else 0
        if h == 0 and m == 0:
            return None
        extra_h, rem_m = divmod(h * 60 + m, 60)
        return _clamp_int(extra_h, 0, 72, 0), rem_m

    num = _safe_parse_int(s, default=None)
    if num is not None and num > 0:
        h, m = divmod(num, 60)
        return _clamp_int(h, 0, 72, 0), m
    return None


def _parse_until_target_input(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    '금요일 18시 30분 15초', '수요일 17시', '15시 20분', '14:05:30', '14:05' 등을 파싱합니다.
    """
    s = (raw_text or "").strip()
    if not s:
        return None

    weekday_idx: Optional[int] = None
    for token, idx in WEEKDAY_MAP_KR.items():
        if re.search(rf"(?:^|\s){re.escape(token)}(?=\s|$|\d)", s):
            weekday_idx = idx
            break

    hour: Optional[int] = None
    minute: int = 0
    second: int = 0

    hms_match = re.search(
        r"(\d{1,2})\s*시(?:\s*(\d{1,2})\s*분)?(?:\s*(\d{1,2})\s*초)?",
        s,
    )
    colon_match = re.search(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b", s)

    if hms_match and ("시" in s):
        hour = int(hms_match.group(1))
        minute = int(hms_match.group(2)) if hms_match.group(2) else 0
        second = int(hms_match.group(3)) if hms_match.group(3) else 0
    elif colon_match:
        hour = int(colon_match.group(1))
        minute = int(colon_match.group(2))
        second = int(colon_match.group(3)) if colon_match.group(3) else 0
    else:
        nums = re.findall(r"\d+", s)
        if nums:
            hour = int(nums[0])
            minute = int(nums[1]) if len(nums) > 1 else 0
            second = int(nums[2]) if len(nums) > 2 else 0

    if (
        hour is None
        or not (0 <= hour <= 23)
        or not (0 <= minute <= 59)
        or not (0 <= second <= 59)
    ):
        return None

    return {
        "until_weekday": weekday_idx,
        "until_hour": hour,
        "until_minute": minute,
        "until_second": second,
    }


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

    # --- 스케줄 설정 섹션 (단발 / 주기 스케줄, 독립 기간, 독립 주기) ---
    run_mode = session.get("run_mode", "once")  # "once" | "schedule"
    run_mode_label = "단발 수집" if run_mode == "once" else "주기 스케줄"
    period_mode = session.get("period_mode", "duration")  # "duration" | "until"
    period_mode_label = "N시간 M분 동안" if period_mode == "duration" else "정해진 시각/요일까지"
    period_summary = _format_period_summary(session)
    ih, im = _get_interval_hm(session)
    interval_label = _format_hm_label(ih, im, "마다")
    sched_input_mode = session.get("sched_input_mode", "button")  # "button" | "direct"
    sched_input_label = "버튼" if sched_input_mode == "button" else "직접입력"

    blocks.append(
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*실행 방식:* `{run_mode_label}`"
                    + (
                        f"\n• *기간:* `{period_summary}` ({period_mode_label})\n"
                        f"• *주기:* `{interval_label}`"
                        if run_mode == "schedule"
                        else " _(1회 즉시 수집)_"
                    )
                ),
            },
        }
    )

    blocks.append(
        {
            "type": "actions",
            "block_id": "rss_picker_run_mode_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "<"},
                    "action_id": "rss_picker_run_mode_prev",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": run_mode_label},
                    "action_id": "rss_picker_run_mode_noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ">"},
                    "action_id": "rss_picker_run_mode_next",
                },
            ],
        }
    )

    if run_mode == "schedule":
        blocks.append(
            {
                "type": "actions",
                "block_id": "rss_picker_period_mode_bar",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "<"},
                        "action_id": "rss_picker_period_mode_prev",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": period_mode_label},
                        "action_id": "rss_picker_period_mode_noop",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": ">"},
                        "action_id": "rss_picker_period_mode_next",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": sched_input_label},
                        "action_id": "rss_picker_sched_input_toggle",
                    },
                ],
            }
        )

        if sched_input_mode == "direct":
            blocks.append(
                {
                    "type": "actions",
                    "block_id": "rss_picker_sched_direct_bar",
                    "elements": [
                        {
                            "type": "button",
                            "text": {
                                "type": "plain_text",
                                "text": f"기간/주기 직접 입력 ({period_summary} / {interval_label})",
                            },
                            "action_id": "rss_picker_schedule_edit",
                        },
                    ],
                }
            )
        else:
            if period_mode == "duration":
                dh, dm = _get_duration_hm(session)
                # 1줄: 독립 시간(< N시간 >)
                blocks.append(
                    {
                        "type": "actions",
                        "block_id": "rss_picker_dur_hour_bar",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "<"},
                                "action_id": "rss_picker_dur_hour_prev",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": f"{dh}시간"},
                                "action_id": "rss_picker_dur_hour_noop",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": ">"},
                                "action_id": "rss_picker_dur_hour_next",
                            },
                        ],
                    }
                )
                # 2줄: 독립 분(- M분 +)
                blocks.append(
                    {
                        "type": "actions",
                        "block_id": "rss_picker_dur_min_bar",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "-"},
                                "action_id": "rss_picker_dur_min_dec",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": f"{dm}분"},
                                "action_id": "rss_picker_dur_min_noop",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "+"},
                                "action_id": "rss_picker_dur_min_inc",
                            },
                        ],
                    }
                )
            else:
                wd, uh, um, us = _get_until_wd_hms(session)
                wd_label = "매일(다음 시각)" if wd is None else WEEKDAY_NAMES_KR[wd]
                # 1줄: 독립 요일(< 요일 >)
                blocks.append(
                    {
                        "type": "actions",
                        "block_id": "rss_picker_until_wd_bar",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "<"},
                                "action_id": "rss_picker_until_wd_prev",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": wd_label},
                                "action_id": "rss_picker_until_wd_noop",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": ">"},
                                "action_id": "rss_picker_until_wd_next",
                            },
                        ],
                    }
                )
                # 2줄: 독립 시(< HH시 >)
                blocks.append(
                    {
                        "type": "actions",
                        "block_id": "rss_picker_until_hour_bar",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "<"},
                                "action_id": "rss_picker_until_hour_prev",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": f"{uh:02d}시"},
                                "action_id": "rss_picker_until_hour_noop",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": ">"},
                                "action_id": "rss_picker_until_hour_next",
                            },
                        ],
                    }
                )
                # 3줄: 독립 분(- MM분 +)
                blocks.append(
                    {
                        "type": "actions",
                        "block_id": "rss_picker_until_min_bar",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "-"},
                                "action_id": "rss_picker_until_min_dec",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": f"{um:02d}분"},
                                "action_id": "rss_picker_until_min_noop",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "+"},
                                "action_id": "rss_picker_until_min_inc",
                            },
                        ],
                    }
                )
                # 4줄: 독립 초(- SS초 +)
                blocks.append(
                    {
                        "type": "actions",
                        "block_id": "rss_picker_until_sec_bar",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "-"},
                                "action_id": "rss_picker_until_sec_dec",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": f"{us:02d}초"},
                                "action_id": "rss_picker_until_sec_noop",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "+"},
                                "action_id": "rss_picker_until_sec_inc",
                            },
                        ],
                    }
                )

            # --- 주기: 독립 시간(< H시간 >) + 독립 분(- M분 +) ---
            blocks.append(
                {
                    "type": "actions",
                    "block_id": "rss_picker_interval_hour_bar",
                    "elements": [
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "<"},
                            "action_id": "rss_picker_interval_hour_prev",
                        },
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": f"주기 {ih}시간"},
                            "action_id": "rss_picker_interval_hour_noop",
                        },
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": ">"},
                            "action_id": "rss_picker_interval_hour_next",
                        },
                    ],
                }
            )
            blocks.append(
                {
                    "type": "actions",
                    "block_id": "rss_picker_interval_step_bar",
                    "elements": [
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "-"},
                            "action_id": "rss_picker_interval_dec",
                        },
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": f"주기 {im}분"},
                            "action_id": "rss_picker_interval_noop",
                        },
                        {
                            "type": "button",
                            "text": {"type": "plain_text", "text": "+"},
                            "action_id": "rss_picker_interval_inc",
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


def open_rss_picker_schedule_modal(body: Dict[str, Any], client: Any) -> None:
    """기간(N시간 M분 동안 또는 요일/시/분/초)과 주기(H시간 M분)를 직접 입력하는 모달"""
    trigger_id = body.get("trigger_id")
    channel_id = (body.get("channel") or {}).get("id") or ""
    message_ts = (body.get("message") or {}).get("ts") or ""
    if not trigger_id:
        return

    with _PICKER_LOCK:
        session = ACTIVE_RSS_PICKERS.get(channel_id)
        if not session or session.get("ts") != message_ts:
            return
        period_mode = session.get("period_mode", "duration")
        dh, dm = _get_duration_hm(session)
        wd, uh, um, us = _get_until_wd_hms(session)
        ih, im = _get_interval_hm(session)

    if period_mode == "duration":
        initial_period = _format_hm_label(dh, dm)
        period_label = "지속 기간 입력 (예: 1시간 30분, 45분, 2시간)"
    else:
        w_prefix = f"{WEEKDAY_NAMES_KR[wd]} " if wd is not None else ""
        initial_period = f"{w_prefix}{uh:02d}시 {um:02d}분 {us:02d}초"
        period_label = "종료 시각/요일 입력 (예: 금요일 18시 30분 00초, 16시 30분)"

    _call_slack_api(
        client,
        "views.open",
        {
            "trigger_id": trigger_id,
            "view": {
                "type": "modal",
                "callback_id": SCHEDULE_MODAL_CALLBACK_ID,
                "private_metadata": json.dumps(
                    {"channel_id": channel_id, "message_ts": message_ts},
                    ensure_ascii=False,
                ),
                "title": {"type": "plain_text", "text": "기간 및 주기 직접 입력"},
                "submit": {"type": "plain_text", "text": "적용"},
                "close": {"type": "plain_text", "text": "취소"},
                "blocks": [
                    {
                        "type": "input",
                        "block_id": "rss_picker_period_input_block",
                        "label": {"type": "plain_text", "text": period_label},
                        "element": {
                            "type": "plain_text_input",
                            "action_id": "rss_picker_period_input",
                            "initial_value": initial_period,
                            "placeholder": {
                                "type": "plain_text",
                                "text": "예: 1시간 30분 또는 금요일 18시 30분 00초",
                            },
                        },
                    },
                    {
                        "type": "input",
                        "block_id": "rss_picker_interval_input_block",
                        "label": {
                            "type": "plain_text",
                            "text": "반복 주기 (예: 1시간 30분, 10분, 2시간)",
                        },
                        "element": {
                            "type": "plain_text_input",
                            "action_id": "rss_picker_interval_input",
                            "initial_value": _format_hm_label(ih, im),
                            "placeholder": {
                                "type": "plain_text",
                                "text": "예: 5분 또는 1시간 15분",
                            },
                        },
                    },
                ],
            },
        },
    )


def handle_rss_picker_schedule_modal_submit(
    body: Dict[str, Any], client: Any
) -> Dict[str, Any]:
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

        raw_period = (
            (
                (state_values.get("rss_picker_period_input_block") or {})
                .get("rss_picker_period_input")
                or {}
            ).get("value")
            or ""
        ).strip()
        raw_interval = (
            (
                (state_values.get("rss_picker_interval_input_block") or {})
                .get("rss_picker_interval_input")
                or {}
            ).get("value")
            or ""
        ).strip()

        parsed_interval = _parse_duration_hm_input(raw_interval)
        if parsed_interval is None:
            return {
                "response_action": "errors",
                "errors": {
                    "rss_picker_interval_input_block": (
                        "반복 주기를 입력해 주세요. (예: 5분, 1시간 30분, 2시간)"
                    )
                },
            }

        with _PICKER_LOCK:
            session = ACTIVE_RSS_PICKERS.get(channel_id)
            if not session or session.get("ts") != message_ts:
                return {}

            period_mode = session.get("period_mode", "duration")
            if period_mode == "duration":
                dur_hm = _parse_duration_hm_input(raw_period)
                if dur_hm is None:
                    return {
                        "response_action": "errors",
                        "errors": {
                            "rss_picker_period_input_block": (
                                "지속 기간을 입력해 주세요. (예: 1시간 30분, 30분, 2시간)"
                            )
                        },
                    }
                session["duration_hours"], session["duration_minutes"] = dur_hm
            else:
                until_info = _parse_until_target_input(raw_period)
                if until_info is None:
                    return {
                        "response_action": "errors",
                        "errors": {
                            "rss_picker_period_input_block": (
                                "종료 시각 또는 요일/시/분/초를 입력해 주세요. (예: 금요일 18시 30분 00초)"
                            )
                        },
                    }
                session["until_weekday"] = until_info["until_weekday"]
                session["until_hour"] = until_info["until_hour"]
                session["until_minute"] = until_info["until_minute"]
                session["until_second"] = until_info["until_second"]

            session["interval_hours"], session["interval_minutes"] = parsed_interval
            session["run_mode"] = "schedule"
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
        "run_mode": "once",  # "once" | "schedule"
        "period_mode": "duration",  # "duration" | "until"
        "sched_input_mode": "button",  # "button" | "direct"
        "duration_hours": 0,
        "duration_minutes": 10,
        "until_weekday": None,
        "until_hour": 18,
        "until_minute": 0,
        "until_second": 0,
        "interval_hours": DEFAULT_INTERVAL_HOURS,
        "interval_minutes": DEFAULT_INTERVAL_MINUTES,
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
    on_submit_collect: Callable[..., None],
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
            run_mode = session.get("run_mode", "once")
            ih, im = _get_interval_hm(session)
            interval_sec = _get_interval_seconds(session)
            interval_label = _format_hm_label(ih, im, "마다")
            period_mode = session.get("period_mode", "duration")
            period_summary = _format_period_summary(session)
            deadline = _resolve_target_deadline(session)

            if selected:
                ACTIVE_RSS_PICKERS.pop(channel_id, None)
                summary = ", ".join(f"`{x}`" for x in selected)
                limit_text = "최대(전체)" if limit is None else f"{limit}개"
                sched_suffix = (
                    f" / 스케줄: `{period_summary}`, `{interval_label}`"
                    if run_mode == "schedule"
                    else " / 방식: `단발 수집`"
                )
                try:
                    client.chat_update(
                        channel=channel_id,
                        ts=message_ts,
                        text=f"RSS 선택 완료: {summary} ({limit_text}){sched_suffix}",
                        blocks=[
                            {
                                "type": "section",
                                "text": {
                                    "type": "mrkdwn",
                                    "text": (
                                        f"*RSS 수동 선택 완료* — 대상: [{summary}]"
                                        f" / 수집량: `{limit_text}`{sched_suffix}"
                                    ),
                                },
                            }
                        ],
                    )
                except Exception:
                    pass

                schedule_cfg: Optional[Dict[str, Any]] = None
                if run_mode == "schedule":
                    schedule_cfg = {
                        "enabled": True,
                        "period_mode": period_mode,
                        "period_summary": period_summary,
                        "interval_hours": ih,
                        "interval_minutes": im,
                        "interval_seconds": interval_sec,
                        "deadline": deadline,
                        "deadline_iso": deadline.isoformat(timespec="seconds"),
                    }

                try:
                    on_submit_collect(
                        channel_id,
                        mode,
                        selected,
                        limit,
                        storage_mode,
                        schedule_cfg,
                    )
                except TypeError:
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

        elif action_id in ("rss_picker_run_mode_prev", "rss_picker_run_mode_next"):
            session["run_mode"] = (
                "schedule" if session.get("run_mode", "once") == "once" else "once"
            )

        elif action_id in ("rss_picker_period_mode_prev", "rss_picker_period_mode_next"):
            session["period_mode"] = (
                "until" if session.get("period_mode", "duration") == "duration" else "duration"
            )

        elif action_id == "rss_picker_sched_input_toggle":
            cur_s = session.get("sched_input_mode", "button")
            session["sched_input_mode"] = "direct" if cur_s == "button" else "button"

        # --- 독립 기간(N시간 M분 동안) 제어 ---
        elif action_id == "rss_picker_dur_hour_prev":
            dh, _ = _get_duration_hm(session)
            session["duration_hours"] = (dh - 1) % 73

        elif action_id == "rss_picker_dur_hour_next":
            dh, _ = _get_duration_hm(session)
            session["duration_hours"] = (dh + 1) % 73

        elif action_id == "rss_picker_dur_min_dec":
            dh, dm = _get_duration_hm(session)
            next_m = (dm - 1) % 60
            if dh == 0 and next_m == 0:
                next_m = 59
            session["duration_minutes"] = next_m

        elif action_id == "rss_picker_dur_min_inc":
            dh, dm = _get_duration_hm(session)
            next_m = (dm + 1) % 60
            if dh == 0 and next_m == 0:
                next_m = 1
            session["duration_minutes"] = next_m

        # --- 독립 종료 시각/요일(요일, 시, 분, 초) 제어 ---
        elif action_id in ("rss_picker_until_wd_prev", "rss_picker_until_wd_next"):
            # None(매일) -> 0(월) -> 1(화) -> 2(수) -> 3(목) -> 4(금) -> 5(토) -> 6(일) -> None
            cycle: List[Optional[int]] = [None, 0, 1, 2, 3, 4, 5, 6]
            wd, _, _, _ = _get_until_wd_hms(session)
            try:
                idx = cycle.index(wd)
            except ValueError:
                idx = 0
            step = -1 if action_id.endswith("_prev") else 1
            session["until_weekday"] = cycle[(idx + step) % len(cycle)]

        elif action_id == "rss_picker_until_hour_prev":
            _, uh, _, _ = _get_until_wd_hms(session)
            session["until_hour"] = (uh - 1) % 24

        elif action_id == "rss_picker_until_hour_next":
            _, uh, _, _ = _get_until_wd_hms(session)
            session["until_hour"] = (uh + 1) % 24

        elif action_id == "rss_picker_until_min_dec":
            _, _, um, _ = _get_until_wd_hms(session)
            session["until_minute"] = (um - 1) % 60

        elif action_id == "rss_picker_until_min_inc":
            _, _, um, _ = _get_until_wd_hms(session)
            session["until_minute"] = (um + 1) % 60

        elif action_id == "rss_picker_until_sec_dec":
            _, _, _, us = _get_until_wd_hms(session)
            session["until_second"] = (us - 1) % 60

        elif action_id == "rss_picker_until_sec_inc":
            _, _, _, us = _get_until_wd_hms(session)
            session["until_second"] = (us + 1) % 60

        # --- 독립 주기(시간 + 분) 제어 ---
        elif action_id == "rss_picker_interval_hour_prev":
            ih, im = _get_interval_hm(session)
            next_h = (ih - 1) % 49
            if next_h == 0 and im == 0:
                session["interval_minutes"] = 1
            session["interval_hours"] = next_h

        elif action_id == "rss_picker_interval_hour_next":
            ih, _ = _get_interval_hm(session)
            session["interval_hours"] = (ih + 1) % 49

        elif action_id == "rss_picker_interval_dec":
            ih, im = _get_interval_hm(session)
            next_m = (im - 1) % 60
            if ih == 0 and next_m == 0:
                next_m = 59
            session["interval_minutes"] = next_m

        elif action_id == "rss_picker_interval_inc":
            ih, im = _get_interval_hm(session)
            next_m = (im + 1) % 60
            if ih == 0 and next_m == 0:
                next_m = 1
            session["interval_minutes"] = next_m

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