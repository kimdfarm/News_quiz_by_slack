from datetime import datetime
import importlib
import json
import math
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

PAGE_SIZE = 5
MAX_QUERY_FETCH_LIMIT = 100
DB_SCAN_FALLBACK_LIMIT = 1000

ACTIVE_DATA_PICKERS: Dict[str, Dict[str, Any]] = {}
_DATA_PICKER_LOCK = threading.Lock()

# 상단 < > 버튼으로 전환할 체크박스 표시 필드 목록
DISPLAY_FIELDS: List[Tuple[str, str]] = [
    ("title", "제목"),
    ("category", "카테고리"),
    ("source", "언론사"),
    ("time", "시간"),
    ("url", "URL"),
    ("keywords", "키워드"),
]

FILTER_MODAL_CALLBACK_ID = "rss_data_picker_filter_modal_submit"
SLACK_LIMIT_NOTICE = "Slack 한계 때문에 모든 데이터를 조회할 수 없습니다."


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s:
        return None
    m = re.search(r"-?\d+", s)
    if not m:
        return None
    try:
        return int(m.group(0))
    except Exception:
        return None


def _parse_sort_key(item: Dict[str, Any], idx: int) -> Tuple[float, int]:
    """최신순 정렬 키 반환 (타임스탬프 우선, 없으면 ID/역순 인덱스 폴백)."""
    for field in ("published_at", "created_at", "updated_at", "collected_at"):
        raw = item.get(field)
        if raw is None:
            continue
        if isinstance(raw, (int, float)):
            return (float(raw), -idx)
        s = str(raw).strip()
        if not s:
            continue
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return (dt.timestamp(), -idx)
        except Exception:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(s[: len(fmt)], fmt)
                return (dt.timestamp(), -idx)
            except Exception:
                pass

    item_id = _safe_int(item.get("id"))
    if item_id is not None:
        return (float(item_id), -idx)
    return (0.0, -idx)


def _normalize_article_record(raw: Any, idx: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {"title": str(raw)}

    title = str(raw.get("title") or raw.get("headline") or f"기사 #{idx + 1}").strip()
    source = str(raw.get("source") or raw.get("source_name") or raw.get("press") or "출처미상").strip()
    category = str(raw.get("category") or "기타").strip()
    published_at = str(
        raw.get("published_at") or raw.get("created_at") or raw.get("date") or ""
    ).strip()
    url = str(raw.get("url") or raw.get("link") or "").strip()
    author = str(raw.get("author_name") or raw.get("author") or "").strip()

    kw_raw = raw.get("keywords")
    if isinstance(kw_raw, (list, tuple)):
        keywords_text = ", ".join(str(k) for k in kw_raw if k)
    else:
        keywords_text = str(kw_raw or "")

    body_parts = [
        title,
        source,
        category,
        author,
        keywords_text,
        url,
        str(raw.get("facts") or ""),
        str(raw.get("opinion") or ""),
        str(raw.get("summary") or ""),
        str(raw.get("stance_type") or ""),
    ]
    search_blob = " ".join(p for p in body_parts if p).lower()

    rec_id = str(raw.get("id") or raw.get("article_id") or url or f"idx_{idx}")

    return {
        "uid": f"{idx}:{rec_id[:40]}",
        "title": title,
        "source": source,
        "category": category,
        "published_at": published_at,
        "url": url,
        "author_name": author,
        "keywords": keywords_text,
        "facts": str(raw.get("facts") or ""),
        "opinion": str(raw.get("opinion") or ""),
        "summary": str(raw.get("summary") or ""),
        "stance_type": str(raw.get("stance_type") or ""),
        "search_blob": search_blob,
        "_sort_key": _parse_sort_key(raw, idx),
    }


def _format_item_label_by_field(item: Dict[str, Any], field_key: str) -> str:
    """상단 < > 표시 모드(제목, 카테고리, 언론사, 시간, URL, 키워드)에 맞춰 체크박스 라벨을 생성합니다."""
    title = item.get("title") or "제목 없음"
    source = item.get("source") or "출처미상"
    category = item.get("category") or "기타"
    pub = item.get("published_at") or ""
    short_time = pub[:16].replace("T", " ") if len(pub) >= 16 else (pub or "시간미상")
    url = item.get("url") or "URL 없음"
    keywords = item.get("keywords") or "키워드 없음"

    if field_key == "category":
        text = f"[{category}] {title}"
    elif field_key == "source":
        text = f"[{source}] {title}"
    elif field_key == "time":
        text = f"[{short_time}] {title}"
    elif field_key == "url":
        text = f"{title[:26]} · {url}"
    elif field_key == "keywords":
        text = f"[{keywords[:24]}] {title}"
    else:  # "title"
        text = f"{title} ({source})"

    return text[:75]


def _matches_filters(item: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    kw = str(filters.get("keyword") or "").strip().lower()
    cat = str(filters.get("category") or "").strip().lower()
    src = str(filters.get("source") or "").strip().lower()
    days = filters.get("days")

    if kw and kw not in item.get("search_blob", ""):
        return False
    if cat and cat not in str(item.get("category") or "").lower():
        return False
    if src and src not in str(item.get("source") or "").lower():
        return False
    if isinstance(days, int) and days > 0:
        cutoff_ts = datetime.now().timestamp() - (days * 86400)
        ts = item["_sort_key"][0]
        if ts > 0 and ts < cutoff_ts:
            return False
    return True


def fetch_stored_news_items(
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    DB 전체에서 조건(검색어/분야/언론사/기간)으로 먼저 조회한 뒤 최신순으로 정렬하고,
    Slack UI 한계(MAX_QUERY_FETCH_LIMIT = 100건)까지만 잘라 반환합니다.
    (예: DB에 10,000건 중 'ai'가 100건이면 검색 후 그 100건을 모두 볼 수 있음)
    """
    display_cap = MAX_QUERY_FETCH_LIMIT
    if limit is not None and limit > 0:
        display_cap = min(int(limit), MAX_QUERY_FETCH_LIMIT)

    has_any_filter = bool(keyword or category or source or (days and days > 0))
    db_fetch_limit = DB_SCAN_FALLBACK_LIMIT if has_any_filter else display_cap

    raw_items: List[Any] = []
    candidate_modules = [
        "NEWS.core.storage_backend",
        "NEWS.crawler.server_reader",
        "NEWS.mcp.news_mcp_server",
    ]
    candidate_funcs = [
        "query_stored_news_tool",
        "fetch_recent_news",
        "query_stored_news",
    ]

    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue

        for fn_name in candidate_funcs:
            fn = getattr(mod, fn_name, None)
            if not callable(fn):
                continue
            try:
                res = fn(
                    category=category or None,
                    keyword=keyword or None,
                    source=source or None,
                    days=days,
                    limit=db_fetch_limit,
                    storage_backend=storage_backend,
                    sqlite_path=sqlite_path,
                )
            except TypeError:
                try:
                    res = fn(
                        category=category or None,
                        keyword=keyword or None,
                        source=source or None,
                        days=days,
                        limit=db_fetch_limit,
                    )
                except Exception:
                    continue
            except Exception:
                continue

            if isinstance(res, dict):
                for key in ("articles", "items", "records", "rows", "data"):
                    if isinstance(res.get(key), list):
                        raw_items = res[key]
                        break
            elif isinstance(res, list):
                raw_items = res

            if raw_items:
                break
        if raw_items:
            break

    filters = {
        "keyword": keyword,
        "category": category,
        "source": source,
        "days": days,
    }
    normalized = [_normalize_article_record(item, i) for i, item in enumerate(raw_items)]
    filtered = [it for it in normalized if _matches_filters(it, filters)]
    filtered.sort(key=lambda x: x["_sort_key"], reverse=True)
    return filtered[:display_cap]


def _format_active_filters_summary(filters: Dict[str, Any]) -> str:
    parts: List[str] = ["정렬: `최신순`"]
    if filters.get("keyword"):
        parts.append(f"검색어: `{filters['keyword']}`")
    if filters.get("category"):
        parts.append(f"분야: `{filters['category']}`")
    if filters.get("source"):
        parts.append(f"언론사: `{filters['source']}`")
    if filters.get("days"):
        parts.append(f"기간: `최근 {filters['days']}일`")
    return " | ".join(parts)


def build_rss_data_picker_blocks(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    field_idx: int = int(session.get("display_field_idx", 0)) % len(DISPLAY_FIELDS)
    field_key, field_label = DISPLAY_FIELDS[field_idx]

    page: int = int(session.get("page", 0))
    selected: List[str] = list(session.get("selected") or [])
    selected_set = set(selected)
    filters: Dict[str, Any] = session.get("filters") or {}

    items: List[Dict[str, Any]] = list(session.get("items") or [])
    max_shown = len(items)
    total_pages = max(1, math.ceil(max_shown / PAGE_SIZE))
    page = max(0, min(page, total_pages - 1))
    session["page"] = page

    start_idx = page * PAGE_SIZE
    page_items = items[start_idx : start_idx + PAGE_SIZE]
    shown_in_view = len(page_items)

    filter_summary = _format_active_filters_summary(filters)

    blocks: List[Dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    "*저장 뉴스 조회 선택 (최신순)*\n"
                    f"_{SLACK_LIMIT_NOTICE}_\n"
                    f"{filter_summary}"
                ),
            },
        },
        # 상단: < 표시 항목(제목/카테고리/언론사/시간/URL/키워드) > + 검색/조건 설정 + 조건 초기화
        {
            "type": "actions",
            "block_id": "rss_data_display_field_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "<"},
                    "action_id": "rss_data_field_prev",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"표시: {field_label}"},
                    "action_id": "rss_data_field_noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ">"},
                    "action_id": "rss_data_field_next",
                },
                {
                    "type": "button",
                    "style": "primary",
                    "text": {"type": "plain_text", "text": "검색 / 조건 설정"},
                    "action_id": "rss_data_open_search_modal",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "조건 초기화"},
                    "action_id": "rss_data_reset_filters",
                },
            ],
        },
    ]

    if page_items:
        options = []
        initial_options = []
        for item in page_items:
            opt = {
                "text": {
                    "type": "plain_text",
                    "text": _format_item_label_by_field(item, field_key),
                },
                "value": item["uid"],
            }
            options.append(opt)
            if item["uid"] in selected_set:
                initial_options.append(opt)

        checkbox_element: Dict[str, Any] = {
            "type": "checkboxes",
            "action_id": "rss_data_checkboxes",
            "options": options,
        }
        if initial_options:
            checkbox_element["initial_options"] = initial_options

        blocks.append(
            {
                "type": "actions",
                "block_id": f"rss_data_items_p{page}_{field_key}",
                "elements": [checkbox_element],
            }
        )
    else:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "_조건에 맞는 기사가 없습니다. 검색어나 조건을 변경해 보세요._",
                },
            }
        )

    # 하단: < 페이지 > + ( n/최대수 )
    blocks.append(
        {
            "type": "actions",
            "block_id": "rss_data_page_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "<"},
                    "action_id": "rss_data_page_prev",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"{page + 1}/{total_pages}"},
                    "action_id": "rss_data_page_noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ">"},
                    "action_id": "rss_data_page_next",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"( {shown_in_view}/{max_shown} )"},
                    "action_id": "rss_data_count_noop",
                },
            ],
        }
    )

    selected_titles = [it["title"][:28] for it in items if it["uid"] in selected_set]
    selected_preview = (
        ", ".join(f"`{t}`" for t in selected_titles[:5])
        + (f" 외 {len(selected_titles) - 5}건" if len(selected_titles) > 5 else "")
        if selected_titles
        else "`없음`"
    )

    blocks.append(
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*선택된 기사 ({len(selected)}건):* [{selected_preview}]\n"
                    f"_표시 한계: 최대 {MAX_QUERY_FETCH_LIMIT}건 | {SLACK_LIMIT_NOTICE}_"
                ),
            },
        }
    )

    blocks.append(
        {
            "type": "actions",
            "block_id": "rss_data_footer_bar",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "선택 해제"},
                    "action_id": "rss_data_clear_selection",
                },
                {
                    "type": "button",
                    "style": "primary",
                    "text": {"type": "plain_text", "text": "선택 기사 보기"},
                    "action_id": "rss_data_submit",
                },
            ],
        }
    )

    return blocks


def open_rss_data_search_modal(body: Dict[str, Any], client: Any) -> None:
    """DB 전체를 대상으로 검색어와 조건(분야, 언론사, 최근 N일)을 입력하는 모달을 엽니다."""
    trigger_id = body.get("trigger_id")
    channel_id = (body.get("channel") or {}).get("id") or ""
    message_ts = (body.get("message") or {}).get("ts") or ""
    if not trigger_id:
        return

    with _DATA_PICKER_LOCK:
        session = ACTIVE_DATA_PICKERS.get(channel_id)
        if not session or session.get("ts") != message_ts:
            return
        filters = dict(session.get("filters") or {})

    client.views_open(
        trigger_id=trigger_id,
        view={
            "type": "modal",
            "callback_id": FILTER_MODAL_CALLBACK_ID,
            "private_metadata": json.dumps(
                {"channel_id": channel_id, "message_ts": message_ts},
                ensure_ascii=False,
            ),
            "title": {"type": "plain_text", "text": "저장 뉴스 검색 및 조건"},
            "submit": {"type": "plain_text", "text": "검색 적용"},
            "close": {"type": "plain_text", "text": "취소"},
            "blocks": [
                {
                    "type": "input",
                    "block_id": "rss_data_kw_block",
                    "optional": True,
                    "label": {"type": "plain_text", "text": "검색어 (제목/키워드/내용/URL)"},
                    "element": {
                        "type": "plain_text_input",
                        "action_id": "rss_data_kw_input",
                        "initial_value": str(filters.get("keyword") or ""),
                        "placeholder": {"type": "plain_text", "text": "예: AI, 반도체, 금리"},
                    },
                },
                {
                    "type": "input",
                    "block_id": "rss_data_cat_block",
                    "optional": True,
                    "label": {"type": "plain_text", "text": "카테고리 조건 (category)"},
                    "element": {
                        "type": "plain_text_input",
                        "action_id": "rss_data_cat_input",
                        "initial_value": str(filters.get("category") or ""),
                        "placeholder": {"type": "plain_text", "text": "예: AI/테크, 경제, 정치"},
                    },
                },
                {
                    "type": "input",
                    "block_id": "rss_data_src_block",
                    "optional": True,
                    "label": {"type": "plain_text", "text": "언론사 조건 (source)"},
                    "element": {
                        "type": "plain_text_input",
                        "action_id": "rss_data_src_input",
                        "initial_value": str(filters.get("source") or ""),
                        "placeholder": {"type": "plain_text", "text": "예: AITIMES, 연합/경제"},
                    },
                },
                {
                    "type": "input",
                    "block_id": "rss_data_days_block",
                    "optional": True,
                    "label": {"type": "plain_text", "text": "최근 N일 이내 (숫자)"},
                    "element": {
                        "type": "plain_text_input",
                        "action_id": "rss_data_days_input",
                        "initial_value": str(filters.get("days") or ""),
                        "placeholder": {"type": "plain_text", "text": "예: 3 (비우면 전체 기간)"},
                    },
                },
            ],
        },
    )


def handle_rss_data_search_modal_submit(body: Dict[str, Any], client: Any) -> Dict[str, Any]:
    try:
        view = body.get("view") or {}
        meta_raw = view.get("private_metadata") or "{}"
        try:
            meta = json.loads(meta_raw)
        except Exception:
            meta = {}

        channel_id = str(meta.get("channel_id") or "")
        message_ts = str(meta.get("message_ts") or "")
        values = (view.get("state") or {}).get("values") or {}

        def _val(block_id: str, action_id: str) -> str:
            return str(
                ((values.get(block_id) or {}).get(action_id) or {}).get("value") or ""
            ).strip()

        kw = _val("rss_data_kw_block", "rss_data_kw_input")
        cat = _val("rss_data_cat_block", "rss_data_cat_input")
        src = _val("rss_data_src_block", "rss_data_src_input")
        days_raw = _val("rss_data_days_block", "rss_data_days_input")

        days_val: Optional[int] = None
        if days_raw:
            parsed_days = _safe_int(days_raw)
            if parsed_days is None or parsed_days <= 0:
                return {
                    "response_action": "errors",
                    "errors": {
                        "rss_data_days_block": "기간(일)은 1 이상의 정수로 입력해 주세요."
                    },
                }
            days_val = parsed_days

        with _DATA_PICKER_LOCK:
            session = ACTIVE_DATA_PICKERS.get(channel_id)
            if not session or session.get("ts") != message_ts:
                return {}

            session["filters"] = {
                "keyword": kw or None,
                "category": cat or None,
                "source": src or None,
                "days": days_val,
            }
            session["page"] = 0
            session["selected"] = []

            # DB 전체에서 검색어/조건으로 재조회 (최신순 최대 100건)
            session["items"] = fetch_stored_news_items(
                keyword=kw or None,
                category=cat or None,
                source=src or None,
                days=days_val,
                limit=MAX_QUERY_FETCH_LIMIT,
                storage_backend=session.get("storage_backend"),
                sqlite_path=session.get("sqlite_path"),
            )

            blocks = build_rss_data_picker_blocks(session)

        client.chat_update(
            channel=channel_id,
            ts=message_ts,
            text=f"저장 뉴스 조회 선택 ({SLACK_LIMIT_NOTICE})",
            blocks=blocks,
        )
    except Exception:
        pass

    return {}


def open_rss_data_picker(
    channel_id: str,
    client: Any,
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> None:
    items = fetch_stored_news_items(
        keyword=keyword,
        category=category,
        source=source,
        days=days,
        limit=MAX_QUERY_FETCH_LIMIT,
        storage_backend=storage_backend,
        sqlite_path=sqlite_path,
    )

    session: Dict[str, Any] = {
        "channel": channel_id,
        "ts": None,
        "display_field_idx": 0,  # 0: 제목, 1: 카테고리, 2: 언론사, 3: 시간, 4: URL, 5: 키워드
        "page": 0,
        "selected": [],
        "items": items,
        "storage_backend": storage_backend,
        "sqlite_path": sqlite_path,
        "filters": {
            "keyword": keyword,
            "category": category,
            "source": source,
            "days": days,
        },
    }

    blocks = build_rss_data_picker_blocks(session)
    resp = client.chat_postMessage(
        channel=channel_id,
        text=f"저장 뉴스 조회 선택 ({SLACK_LIMIT_NOTICE})",
        blocks=blocks,
    )
    session["ts"] = resp.get("ts")

    with _DATA_PICKER_LOCK:
        ACTIVE_DATA_PICKERS[channel_id] = session


def handle_rss_data_picker_action(
    action_id: str,
    body: Dict[str, Any],
    client: Any,
    on_submit_articles: Optional[Callable[[str, List[Dict[str, Any]]], None]] = None,
) -> None:
    channel_id = (body.get("channel") or {}).get("id") or ""
    message_ts = (body.get("message") or {}).get("ts") or ""

    with _DATA_PICKER_LOCK:
        session = ACTIVE_DATA_PICKERS.get(channel_id)
        if not session or session.get("ts") != message_ts:
            return

        items: List[Dict[str, Any]] = list(session.get("items") or [])
        total_pages = max(1, math.ceil(len(items) / PAGE_SIZE))

        if action_id == "rss_data_field_prev":
            session["display_field_idx"] = (int(session.get("display_field_idx", 0)) - 1) % len(
                DISPLAY_FIELDS
            )

        elif action_id == "rss_data_field_next":
            session["display_field_idx"] = (int(session.get("display_field_idx", 0)) + 1) % len(
                DISPLAY_FIELDS
            )

        elif action_id == "rss_data_reset_filters":
            session["filters"] = {
                "keyword": None,
                "category": None,
                "source": None,
                "days": None,
            }
            session["page"] = 0
            session["selected"] = []
            session["items"] = fetch_stored_news_items(
                limit=MAX_QUERY_FETCH_LIMIT,
                storage_backend=session.get("storage_backend"),
                sqlite_path=session.get("sqlite_path"),
            )

        elif action_id == "rss_data_page_prev":
            session["page"] = (int(session.get("page", 0)) - 1) % total_pages

        elif action_id == "rss_data_page_next":
            session["page"] = (int(session.get("page", 0)) + 1) % total_pages

        elif action_id == "rss_data_checkboxes":
            start_idx = int(session.get("page", 0)) * PAGE_SIZE
            page_uids = {it["uid"] for it in items[start_idx : start_idx + PAGE_SIZE]}
            actions = body.get("actions") or []
            checked_now = {
                opt.get("value")
                for act in actions
                for opt in (act.get("selected_options") or [])
                if opt.get("value")
            }
            kept = [uid for uid in (session.get("selected") or []) if uid not in page_uids]
            for it in items[start_idx : start_idx + PAGE_SIZE]:
                if it["uid"] in checked_now:
                    kept.append(it["uid"])
            session["selected"] = kept

        elif action_id == "rss_data_clear_selection":
            session["selected"] = []

        elif action_id == "rss_data_submit":
            selected_set = set(session.get("selected") or [])
            chosen = [it for it in items if it["uid"] in selected_set]
            if not chosen:
                return

            ACTIVE_DATA_PICKERS.pop(channel_id, None)
            lines = []
            for idx, art in enumerate(chosen[:10], start=1):
                url_part = f"<{art['url']}|원문>" if art.get("url") else ""
                time_part = f" · `{art['published_at'][:16]}`" if art.get("published_at") else ""
                summary_text = (art.get("facts") or art.get("summary") or art.get("opinion") or "").strip()
                summary_short = f"\n  • {summary_text[:160]}" if summary_text else ""
                lines.append(
                    f"{idx}. *[{art['source']}/{art['category']}]* {art['title']}{time_part} {url_part}{summary_short}"
                )

            result_text = (
                f"*선택된 뉴스 ({len(chosen)}건, 최신순)*\n"
                f"_{SLACK_LIMIT_NOTICE}_\n\n"
                + "\n".join(lines)
            )
            client.chat_update(
                channel=channel_id,
                ts=message_ts,
                text=result_text,
                blocks=[
                    {
                        "type": "section",
                        "text": {"type": "mrkdwn", "text": result_text[:2900]},
                    }
                ],
            )
            if callable(on_submit_articles):
                on_submit_articles(channel_id, chosen)
            return

        blocks = build_rss_data_picker_blocks(session)

    client.chat_update(
        channel=channel_id,
        ts=message_ts,
        text=f"저장 뉴스 조회 선택 ({SLACK_LIMIT_NOTICE})",
        blocks=blocks,
    )