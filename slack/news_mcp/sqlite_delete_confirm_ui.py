import json
import threading
from typing import Any, Callable, Dict, List, Optional

from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH
from NEWS.core.storage_state import get_active_storage_backend, normalize_storage_mode
from slack.news_mcp.rss_data_select_picker_ui import (
    expire_active_data_picker,
    fetch_stored_news_items_with_total,
    get_selected_articles_for_channel,
    open_rss_data_picker,
)

DELETE_CONFIRM_ACTION_PREFIX = "sqlite_delete_"
ACTION_DELETE_YES = "sqlite_delete_confirm_yes"
ACTION_DELETE_NO = "sqlite_delete_confirm_no"
ACTION_DELETE_PICK_MANUAL = "sqlite_delete_pick_manual"
ACTION_DELETE_DONE_PICKING = "sqlite_delete_done_picking"

_PENDING_DELETE_SESSIONS: Dict[str, Dict[str, Any]] = {}
_DELETE_LOCK = threading.Lock()


def _resolve_backend(storage_backend: Optional[str] = None) -> str:
    explicit = normalize_storage_mode(storage_backend)
    if explicit in ("postgres", "sqlite"):
        return explicit
    try:
        persisted = normalize_storage_mode(get_active_storage_backend())
        if persisted in ("postgres", "sqlite"):
            return persisted
    except Exception:
        pass
    return "sqlite"


def _build_request_headline(user_text: str, args: Dict[str, Any]) -> str:
    cleaned = str(user_text or "").strip()
    if cleaned:
        return f"{cleaned} 삭제" if not cleaned.endswith("삭제") else cleaned

    parts: List[str] = []
    if args.get("keyword"):
        parts.append(f"검색어 '{args['keyword']}'")
    if args.get("category"):
        parts.append(f"분야 '{args['category']}'")
    if args.get("source"):
        parts.append(f"언론사 '{args['source']}'")
    if args.get("days"):
        parts.append(f"최근 {args['days']}일")
    if parts:
        return f"{', '.join(parts)} 조건 뉴스 삭제"
    return "저장 뉴스 전체 삭제"


def _summarize_delete_targets(
    articles: List[Dict[str, Any]],
    total_count: Optional[int] = None,
    is_all_scope: bool = False,
    selection_mode: str = "AI 요청 조건",
) -> Dict[str, Any]:
    cats = sorted(
        {
            str(a.get("category") or "").strip()
            for a in articles
            if str(a.get("category") or "").strip()
        }
    )
    srcs = sorted(
        {
            str(a.get("source") or a.get("source_name") or "").strip()
            for a in articles
            if str(a.get("source") or a.get("source_name") or "").strip()
        }
    )
    count = total_count if isinstance(total_count, int) else len(articles)
    count_label = f"전부 ({count}건)" if is_all_scope else f"{count}건"
    return {
        "count": count,
        "count_label": count_label,
        "categories": cats,
        "sources": srcs,
        "selection_mode": selection_mode,
    }


def _build_delete_confirm_blocks(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    backend = session.get("storage_backend") or "sqlite"
    backend_label = "Neon DB (`postgres`)" if backend == "postgres" else "로컬 SQLite (`sqlite`)"
    headline = session.get("request_headline") or "저장 뉴스 삭제"
    summary = session.get("summary") or {}

    count_label = summary.get("count_label") or f"{summary.get('count', 0)}건"
    mode = summary.get("selection_mode") or "AI 요청 조건"
    cats = summary.get("categories") or []
    srcs = summary.get("sources") or []

    cat_text = (
        ", ".join(f"`{c}`" for c in cats[:8])
        + (f" 외 {len(cats) - 8}개" if len(cats) > 8 else "")
    )
    src_text = (
        ", ".join(f"`{s}`" for s in srcs[:8])
        + (f" 외 {len(srcs) - 8}개" if len(srcs) > 8 else "")
    )

    lines = [
        f"*[사용자가 요청한 {headline}]*",
        f"• *총 삭제 개수: {count_label}*",
        f"• 저장소: *{backend_label}* | 범위 기준: `{mode}`",
        f"• 대상 카테고리: {cat_text if cat_text else '`전체 / 없음`'}",
        f"• 대상 언론사: {src_text if src_text else '`전체 / 없음`'}",
        "⚠️ _실제 DB/파일에서 데이터가 삭제됩니다. 대상을 확인해 주세요._",
    ]

    return [
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": "\n".join(lines)},
        },
        {
            "type": "actions",
            "block_id": "sqlite_delete_confirm_actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "직접 고르기"},
                    "action_id": ACTION_DELETE_PICK_MANUAL,
                },
                {
                    "type": "button",
                    "style": "danger",
                    "text": {"type": "plain_text", "text": "삭제하기"},
                    "action_id": ACTION_DELETE_YES,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "취소하기"},
                    "action_id": ACTION_DELETE_NO,
                },
            ],
        },
    ]


def _build_delete_picking_return_blocks(picked_count: int) -> List[Dict[str, Any]]:
    return [
        {
            "type": "actions",
            "block_id": "sqlite_delete_picking_return_bar",
            "elements": [
                {
                    "type": "button",
                    "style": "danger",
                    "text": {
                        "type": "plain_text",
                        "text": f"선택 완료 ({picked_count}건) → 삭제 확인으로",
                    },
                    "action_id": ACTION_DELETE_DONE_PICKING,
                }
            ],
        }
    ]


def start_sqlite_delete_confirmation(
    *,
    channel_id: str,
    client: Any,
    user_text: str = "",
    tool_args: Optional[Dict[str, Any]] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> None:
    """AI가 delete_news_records를 요청했을 때 실제 삭제 전에 확인 UI를 띄웁니다."""
    args = dict(tool_args or {})
    backend = _resolve_backend(storage_backend or args.get("storage_backend"))
    resolved_sqlite = (sqlite_path or args.get("sqlite_path") or DEFAULT_SQLITE_PATH).strip()

    has_filter = any(
        args.get(k) not in (None, "", [], {})
        for k in ("keyword", "category", "source", "days", "ids", "article_ids")
    )
    is_all_scope = bool(args.get("all")) or not has_filter

    items, total_matched = fetch_stored_news_items_with_total(
        keyword=args.get("keyword"),
        category=args.get("category"),
        source=args.get("source"),
        days=args.get("days"),
        limit=100,
        sort_mode="newest",
        storage_backend=backend,
        sqlite_path=resolved_sqlite,
    )

    headline = _build_request_headline(user_text, args)
    summary = _summarize_delete_targets(
        articles=items,
        total_count=total_matched,
        is_all_scope=is_all_scope,
        selection_mode="전체 대상" if is_all_scope else "AI 요청 조건",
    )

    session: Dict[str, Any] = {
        "channel_id": channel_id,
        "ts": None,
        "user_text": user_text,
        "request_headline": headline,
        "storage_backend": backend,
        "sqlite_path": resolved_sqlite,
        "tool_args": args,
        "default_items": items,
        "selected_articles": None,
        "is_all_scope": is_all_scope,
        "summary": summary,
    }

    blocks = _build_delete_confirm_blocks(session)
    resp = client.chat_postMessage(
        channel=channel_id,
        text=f"[{headline}] 총 삭제 개수: {summary['count_label']}",
        blocks=blocks,
    )
    session["ts"] = resp.get("ts")

    with _DELETE_LOCK:
        _PENDING_DELETE_SESSIONS[channel_id] = session


def handle_sqlite_delete_action(
    *,
    action_id: str,
    body: Dict[str, Any],
    client: Any,
    execute_delete_fn: Callable[[Dict[str, Any]], Any],
) -> None:
    """[직접 고르기] / [선택 완료] / [삭제하기] / [취소하기] 액션을 처리합니다."""
    channel_id = (body.get("channel") or {}).get("id") or ""
    if not channel_id:
        return

    with _DELETE_LOCK:
        session = _PENDING_DELETE_SESSIONS.get(channel_id)
        if not session:
            return
        snapshot = dict(session)

    msg_ts = (body.get("message") or {}).get("ts") or snapshot.get("ts")

    if action_id == ACTION_DELETE_PICK_MANUAL:
        open_rss_data_picker(
            channel_id=channel_id,
            client=client,
            keyword=None,
            category=None,
            source=None,
            days=None,
            storage_backend=snapshot.get("storage_backend"),
            sqlite_path=snapshot.get("sqlite_path"),
        )
        picked_now = get_selected_articles_for_channel(channel_id)
        client.chat_postMessage(
            channel=channel_id,
            text="DB 전체 목록에서 삭제할 기사를 선택한 뒤 아래 버튼을 눌러 주세요.",
            blocks=_build_delete_picking_return_blocks(len(picked_now)),
        )
        return

    if action_id == ACTION_DELETE_DONE_PICKING:
        picked = get_selected_articles_for_channel(channel_id)
        expire_active_data_picker(
            channel_id=channel_id,
            client=client,
            reason="직접 선택이 완료되어 목록 창을 닫았습니다.",
        )
        new_summary = _summarize_delete_targets(
            articles=picked,
            total_count=len(picked),
            is_all_scope=False,
            selection_mode="직접 선택",
        )
        with _DELETE_LOCK:
            sess = _PENDING_DELETE_SESSIONS.get(channel_id)
            if not sess:
                return
            sess["selected_articles"] = picked
            sess["is_all_scope"] = False
            sess["summary"] = new_summary
            updated_blocks = _build_delete_confirm_blocks(sess)
            target_ts = sess.get("ts") or msg_ts

        if target_ts:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=target_ts,
                    text=f"[{sess.get('request_headline')}] 총 삭제 개수: {new_summary['count_label']}",
                    blocks=updated_blocks,
                )
                return
            except Exception:
                pass

        resp = client.chat_postMessage(
            channel=channel_id,
            text=f"[{sess.get('request_headline')}] 총 삭제 개수: {new_summary['count_label']}",
            blocks=updated_blocks,
        )
        with _DELETE_LOCK:
            if channel_id in _PENDING_DELETE_SESSIONS:
                _PENDING_DELETE_SESSIONS[channel_id]["ts"] = resp.get("ts")
        return

    if action_id == ACTION_DELETE_NO:
        with _DELETE_LOCK:
            _PENDING_DELETE_SESSIONS.pop(channel_id, None)
        if msg_ts:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=msg_ts,
                    text="삭제가 취소되었습니다.",
                    blocks=[
                        {
                            "type": "section",
                            "text": {"type": "mrkdwn", "text": "🚫 _삭제 요청이 취소되었습니다._"},
                        }
                    ],
                )
                return
            except Exception:
                pass
        client.chat_postMessage(channel=channel_id, text="삭제 요청이 취소되었습니다.")
        return

    if action_id == ACTION_DELETE_YES:
        with _DELETE_LOCK:
            sess = _PENDING_DELETE_SESSIONS.pop(channel_id, None) or snapshot

        articles = (
            sess["selected_articles"]
            if sess.get("selected_articles") is not None
            else sess.get("default_items") or []
        )

        payload = {
            "channel_id": channel_id,
            "user_text": sess.get("user_text") or "",
            "request_headline": sess.get("request_headline") or "",
            "storage_backend": sess.get("storage_backend") or "sqlite",
            "sqlite_path": sess.get("sqlite_path") or DEFAULT_SQLITE_PATH,
            "tool_args": sess.get("tool_args") or {},
            "articles": articles,
            "is_all_scope": bool(sess.get("is_all_scope")),
            "summary": sess.get("summary") or {},
        }

        if msg_ts:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=msg_ts,
                    text="데이터 삭제를 진행합니다...",
                    blocks=[
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": f"🗑️ *데이터 삭제를 진행합니다...* (`{payload['summary'].get('count_label', '0건')}`)",
                            },
                        }
                    ],
                )
            except Exception:
                pass

        result = execute_delete_fn(payload)
        result_text = (
            result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, indent=2)
        )
        client.chat_postMessage(
            channel=channel_id,
            text=result_text[:3000] or "삭제 처리가 완료되었습니다.",
        )