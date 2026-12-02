from datetime import datetime
import importlib
import json
import math
import os
import re
import sqlite3
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH

PAGE_SIZE = 5
MAX_QUERY_FETCH_LIMIT = 100
DB_SCAN_FALLBACK_LIMIT = 2000

ACTIVE_DATA_PICKERS: Dict[str, Dict[str, Any]] = {}
_DATA_PICKER_LOCK = threading.Lock()

DISPLAY_FIELDS: List[Tuple[str, str]] = [
    ("title", "제목"),
    ("category", "카테고리"),
    ("source", "언론사"),
    ("time", "시간"),
    ("url", "URL"),
    ("keywords", "키워드"),
]

FILTER_MODAL_CALLBACK_ID = "rss_data_picker_filter_modal_submit"
SLACK_LIMIT_NOTICE = "Slack 한계 때문에 최대 100건까지만 조회·선택할 수 있습니다."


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


def _cleanup_sqlite_wal_files(sqlite_path: Optional[str]) -> None:
    """SQLite 조회 후 -wal / -shm 파일이 남지 않도록 체크포인트 및 DELETE 모드로 전환합니다."""
    target = (sqlite_path or "").strip() or DEFAULT_SQLITE_PATH
    if not target or not os.path.exists(target):
        return
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(target, timeout=5.0)
        conn.execute("PRAGMA busy_timeout=3000;")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.commit()
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _get_available_filter_options(sqlite_path: Optional[str]) -> Tuple[List[str], List[str]]:
    """SQLite DB에서 실제 존재하는 카테고리 및 언론사 목록을 조회합니다."""
    target = (sqlite_path or "").strip() or DEFAULT_SQLITE_PATH
    categories: List[str] = []
    sources: List[str] = []
    if not target or not os.path.exists(target):
        return categories, sources

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(target, timeout=5.0)
        cur = conn.cursor()
        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "categories" in tables:
            rows = cur.execute(
                "SELECT DISTINCT name FROM categories WHERE name IS NOT NULL AND TRIM(name) != '' ORDER BY name ASC"
            ).fetchall()
            categories = [str(r[0]).strip() for r in rows if r[0]]
        if "sources" in tables:
            rows = cur.execute(
                "SELECT DISTINCT name FROM sources WHERE name IS NOT NULL AND TRIM(name) != '' ORDER BY name ASC"
            ).fetchall()
            sources = [str(r[0]).strip() for r in rows if r[0]]
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        _cleanup_sqlite_wal_files(target)

    return categories, sources


def _count_total_sqlite_records(sqlite_path: Optional[str]) -> Optional[int]:
    """필터가 없을 때 DB 전체 기사 건수를 정확히 반환합니다."""
    target = (sqlite_path or "").strip() or DEFAULT_SQLITE_PATH
    if not target or not os.path.exists(target):
        return None
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(target, timeout=5.0)
        cur = conn.cursor()
        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "news_perspectives" in tables:
            row = cur.execute("SELECT COUNT(*) FROM news_perspectives").fetchone()
            return int(row[0]) if row else 0
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        _cleanup_sqlite_wal_files(target)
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
    else:
        text = f"{title} ({source})"

    return text[:75]


def _normalize_str_list(val: Any) -> List[str]:
    if not val:
        return []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _matches_filters(item: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    kw = str(filters.get("keyword") or "").strip().lower()
    cats = [c.lower() for c in _normalize_str_list(filters.get("categories") or filters.get("category"))]
    srcs = [s.lower() for s in _normalize_str_list(filters.get("sources") or filters.get("source"))]
    days = filters.get("days")

    if kw:
        tokens = [t for t in kw.split() if t]
        blob = item.get("search_blob", "")
        if not all(t in blob for t in tokens):
            return False

    if cats:
        item_cat = str(item.get("category") or "").lower()
        if not any(c in item_cat for c in cats):
            return False

    if srcs:
        item_src = str(item.get("source") or "").lower()
        if not any(s in item_src for s in srcs):
            return False

    if isinstance(days, int) and days > 0:
        cutoff_ts = datetime.now().timestamp() - (days * 86400)
        ts = item["_sort_key"][0]
        if ts > 0 and ts < cutoff_ts:
            return False

    return True


def fetch_stored_news_items_with_total(
    keyword: Optional[str] = None,
    category: Optional[Any] = None,
    source: Optional[Any] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    sort_desc: bool = True,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    조건에 맞는 전체 기사 목록을 조회한 뒤 (표시할 최대 100건 리스트, 전체 매칭 건수)를 반환합니다.
    """
    resolved_sqlite = (sqlite_path or "").strip() or DEFAULT_SQLITE_PATH
    resolved_backend = (storage_backend or "").strip() or "sqlite"

    display_cap = MAX_QUERY_FETCH_LIMIT
    if limit is not None and limit > 0:
        display_cap = min(int(limit), MAX_QUERY_FETCH_LIMIT)

    cat_list = _normalize_str_list(category)
    src_list = _normalize_str_list(source)
    single_cat = cat_list[0] if len(cat_list) == 1 else None
    single_src = src_list[0] if len(src_list) == 1 else None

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
                    category=single_cat,
                    keyword=keyword or None,
                    source=single_src,
                    days=days,
                    limit=DB_SCAN_FALLBACK_LIMIT,
                    storage_backend=resolved_backend,
                    sqlite_path=resolved_sqlite,
                )
            except TypeError:
                try:
                    res = fn(
                        category=single_cat,
                        keyword=keyword or None,
                        source=single_src,
                        days=days,
                        limit=DB_SCAN_FALLBACK_LIMIT,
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

    if resolved_backend == "sqlite":
        _cleanup_sqlite_wal_files(resolved_sqlite)

    filters = {
        "keyword": keyword,
        "categories": cat_list,
        "sources": src_list,
        "days": days,
    }
    normalized = [_normalize_article_record(item, i) for i, item in enumerate(raw_items)]
    filtered = [it for it in normalized if _matches_filters(it, filters)]
    filtered.sort(key=lambda x: x["_sort_key"], reverse=sort_desc)

    total_matched = len(filtered)
    has_any_filter = bool(keyword or cat_list or src_list or (days and days > 0))
    if not has_any_filter and resolved_backend == "sqlite":
        exact_db_total = _count_total_sqlite_records(resolved_sqlite)
        if exact_db_total is not None and exact_db_total > total_matched:
            total_matched = exact_db_total

    return filtered[:display_cap], total_matched


def fetch_stored_news_items(
    keyword: Optional[str] = None,
    category: Optional[Any] = None,
    source: Optional[Any] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    items, _ = fetch_stored_news_items_with_total(
        keyword=keyword,
        category=category,
        source=source,
        days=days,
        limit=limit,
        storage_backend=storage_backend,
        sqlite_path=sqlite_path,
    )
    return items


def _format_active_filters_summary(filters: Dict[str, Any], sort_desc: bool = True) -> str:
    sort_label = "최신순" if sort_desc else "오래된순"
    parts: List[str] = [f"정렬: `{sort_label}`"]
    if filters.get("keyword"):
        parts.append(f"검색어: `{filters['keyword']}`")
    cats = _normalize_str_list(filters.get("categories") or filters.get("category"))
    if cats:
        parts.append(f"분야: `{', '.join(cats)}`")
    srcs = _normalize_str_list(filters.get("sources") or filters.get("source"))
    if srcs:
        parts.append(f"언론사: `{', '.join(srcs)}`")
    if filters.get("days"):
        parts.append(f"기간: `최근 {filters['days']}일`")
    return " | ".join(parts)


def build_rss_data_picker_blocks(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    field_idx: int = int(session.get("display_field_idx", 0)) % len(DISPLAY_FIELDS)
    field_key, field_label = DISPLAY_FIELDS[field_idx]
    sort_desc: bool = bool(session.get("sort_desc", True))

    page: int = int(session.get("page", 0))
    selected: List[str] = list(session.get("selected") or [])
    selected_set = set(selected)
    filters: Dict[str, Any] = session.get("filters") or {}

    items: List[Dict[str, Any]] = list(session.get("items") or [])
    shown_total = len(items)
    db_total = int(session.get("total_matched", shown_total))
    if db_total < shown_total:
        db_total = shown_total

    total_pages = max(1, math.ceil(shown_total / PAGE_SIZE))
    page = max(0, min(page, total_pages - 1))
    session["page"] = page

    start_idx = page * PAGE_SIZE
    page_items = items[start_idx : start_idx + PAGE_SIZE]

    filter_summary = _format_active_filters_summary(filters, sort_desc=sort_desc)
    sort_title = "최신순" if sort_desc else "오래된순"

    blocks: List[Dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*저장 뉴스 조회 선택 ({sort_title})*\n"
                    f"_{SLACK_LIMIT_NOTICE}_\n"
                    f"{filter_summary}"
                ),
            },
        },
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
                    "text": {"type": "plain_text", "text": f"정렬: {sort_title}"},
                    "action_id": "rss_data_toggle_sort",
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

    # 하단: < 페이지 > + ( 나오는 전체 data / 총 data ) 예: ( 100/383 )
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
                    "text": {"type": "plain_text", "text": f"( {shown_total}/{db_total} )"},
                    "action_id": "rss_data_count_noop",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "현재 페이지 전체선택"},
                    "action_id": "rss_data_select_page",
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
                    f"_표시 건수: {shown_total}건 / 전체 매칭: {db_total}건 | {SLACK_LIMIT_NOTICE}_"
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
    """DB의 실제 카테고리/언론사 목록을 선택 버튼(다중 선택/체크박스)으로 제공하는 모달을 엽니다."""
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
        sqlite_path = session.get("sqlite_path") or DEFAULT_SQLITE_PATH
        items = list(session.get("items") or [])

    db_cats, db_srcs = _get_available_filter_options(sqlite_path)
    if not db_cats:
        db_cats = sorted({it["category"] for it in items if it.get("category")})
    if not db_srcs:
        db_srcs = sorted({it["source"] for it in items if it.get("source")})

    selected_cats = set(_normalize_str_list(filters.get("categories") or filters.get("category")))
    selected_srcs = set(_normalize_str_list(filters.get("sources") or filters.get("source")))

    modal_blocks: List[Dict[str, Any]] = [
        {
            "type": "input",
            "block_id": "rss_data_kw_block",
            "optional": True,
            "label": {"type": "plain_text", "text": "검색어 (제목/키워드/내용/URL)"},
            "element": {
                "type": "plain_text_input",
                "action_id": "rss_data_kw_input",
                "initial_value": str(filters.get("keyword") or ""),
                "placeholder": {"type": "plain_text", "text": "예: AI 반도체 (공백으로 여러 단어 검색)"},
            },
        },
    ]

    if db_cats:
        cat_options = [
            {"text": {"type": "plain_text", "text": c[:75]}, "value": c}
            for c in db_cats[:100]
        ]
        cat_init = [opt for opt in cat_options if opt["value"] in selected_cats]
        cat_element: Dict[str, Any] = {
            "type": "checkboxes" if len(cat_options) <= 10 else "multi_static_select",
            "action_id": "rss_data_cat_select",
            "options": cat_options,
        }
        if cat_element["type"] == "multi_static_select":
            cat_element["placeholder"] = {"type": "plain_text", "text": "카테고리를 선택하세요 (복수 선택 가능)"}
        if cat_init:
            cat_element["initial_options"] = cat_init

        modal_blocks.append(
            {
                "type": "input",
                "block_id": "rss_data_cat_block",
                "optional": True,
                "label": {"type": "plain_text", "text": "카테고리 선택 (복수 선택 가능)"},
                "element": cat_element,
            }
        )

    if db_srcs:
        src_options = [
            {"text": {"type": "plain_text", "text": s[:75]}, "value": s}
            for s in db_srcs[:100]
        ]
        src_init = [opt for opt in src_options if opt["value"] in selected_srcs]
        src_element: Dict[str, Any] = {
            "type": "checkboxes" if len(src_options) <= 10 else "multi_static_select",
            "action_id": "rss_data_src_select",
            "options": src_options,
        }
        if src_element["type"] == "multi_static_select":
            src_element["placeholder"] = {"type": "plain_text", "text": "언론사를 선택하세요 (복수 선택 가능)"}
        if src_init:
            src_element["initial_options"] = src_init

        modal_blocks.append(
            {
                "type": "input",
                "block_id": "rss_data_src_block",
                "optional": True,
                "label": {"type": "plain_text", "text": "언론사 선택 (복수 선택 가능)"},
                "element": src_element,
            }
        )

    modal_blocks.append(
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
        }
    )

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
            "blocks": modal_blocks,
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

        def _selected_vals(block_id: str, action_id: str) -> List[str]:
            opts = ((values.get(block_id) or {}).get(action_id) or {}).get("selected_options") or []
            return [str(o.get("value")).strip() for o in opts if o.get("value")]

        kw = _val("rss_data_kw_block", "rss_data_kw_input")
        cats = _selected_vals("rss_data_cat_block", "rss_data_cat_select")
        srcs = _selected_vals("rss_data_src_block", "rss_data_src_select")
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
                "categories": cats,
                "sources": srcs,
                "days": days_val,
            }
            session["page"] = 0
            session["selected"] = []

            fetched_items, total_matched = fetch_stored_news_items_with_total(
                keyword=kw or None,
                category=cats,
                source=srcs,
                days=days_val,
                limit=MAX_QUERY_FETCH_LIMIT,
                sort_desc=bool(session.get("sort_desc", True)),
                storage_backend=session.get("storage_backend"),
                sqlite_path=session.get("sqlite_path"),
            )
            session["items"] = fetched_items
            session["total_matched"] = total_matched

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
    category: Optional[Any] = None,
    source: Optional[Any] = None,
    days: Optional[int] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> None:
    resolved_sqlite = (sqlite_path or "").strip() or DEFAULT_SQLITE_PATH
    resolved_backend = (storage_backend or "").strip() or "sqlite"

    cat_list = _normalize_str_list(category)
    src_list = _normalize_str_list(source)

    items, total_matched = fetch_stored_news_items_with_total(
        keyword=keyword,
        category=cat_list,
        source=src_list,
        days=days,
        limit=MAX_QUERY_FETCH_LIMIT,
        sort_desc=True,
        storage_backend=resolved_backend,
        sqlite_path=resolved_sqlite,
    )

    session: Dict[str, Any] = {
        "channel": channel_id,
        "ts": None,
        "display_field_idx": 0,
        "sort_desc": True,
        "page": 0,
        "selected": [],
        "items": items,
        "total_matched": total_matched,
        "storage_backend": resolved_backend,
        "sqlite_path": resolved_sqlite,
        "filters": {
            "keyword": keyword,
            "categories": cat_list,
            "sources": src_list,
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

        elif action_id == "rss_data_toggle_sort":
            new_sort_desc = not bool(session.get("sort_desc", True))
            session["sort_desc"] = new_sort_desc
            session["page"] = 0
            filters = session.get("filters") or {}
            fetched_items, total_matched = fetch_stored_news_items_with_total(
                keyword=filters.get("keyword"),
                category=filters.get("categories"),
                source=filters.get("sources"),
                days=filters.get("days"),
                limit=MAX_QUERY_FETCH_LIMIT,
                sort_desc=new_sort_desc,
                storage_backend=session.get("storage_backend"),
                sqlite_path=session.get("sqlite_path"),
            )
            session["items"] = fetched_items
            session["total_matched"] = total_matched

        elif action_id == "rss_data_reset_filters":
            session["filters"] = {
                "keyword": None,
                "categories": [],
                "sources": [],
                "days": None,
            }
            session["page"] = 0
            session["selected"] = []
            fetched_items, total_matched = fetch_stored_news_items_with_total(
                limit=MAX_QUERY_FETCH_LIMIT,
                sort_desc=bool(session.get("sort_desc", True)),
                storage_backend=session.get("storage_backend"),
                sqlite_path=session.get("sqlite_path"),
            )
            session["items"] = fetched_items
            session["total_matched"] = total_matched

        elif action_id == "rss_data_page_prev":
            session["page"] = (int(session.get("page", 0)) - 1) % total_pages

        elif action_id == "rss_data_page_next":
            session["page"] = (int(session.get("page", 0)) + 1) % total_pages

        elif action_id == "rss_data_select_page":
            start_idx = int(session.get("page", 0)) * PAGE_SIZE
            page_uids = [it["uid"] for it in items[start_idx : start_idx + PAGE_SIZE]]
            existing = list(session.get("selected") or [])
            existing_set = set(existing)
            if all(uid in existing_set for uid in page_uids):
                session["selected"] = [uid for uid in existing if uid not in set(page_uids)]
            else:
                for uid in page_uids:
                    if uid not in existing_set:
                        existing.append(uid)
                session["selected"] = existing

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

            sort_title = "최신순" if session.get("sort_desc", True) else "오래된순"
            result_text = (
                f"*선택된 뉴스 ({len(chosen)}건, {sort_title})*\n"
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