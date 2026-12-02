import json
import os
import re
import sqlite3
import tempfile
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH
from NEWS.core.storage_state import get_active_storage_backend, normalize_storage_mode
from slack.news_mcp.rss_data_select_picker_ui import (
    expire_active_data_picker,
    fetch_stored_news_items_with_total,
    get_selected_articles_for_channel,
    open_rss_data_picker,
)

EXPORT_CONFIRM_ACTION_PREFIX = "sqlite_export_"
ACTION_EXPORT_YES = "sqlite_export_confirm_yes"
ACTION_EXPORT_NO = "sqlite_export_confirm_no"
ACTION_EXPORT_PICK_MANUAL = "sqlite_export_pick_manual"
ACTION_EXPORT_DONE_PICKING = "sqlite_export_done_picking"
ACTION_EXPORT_SET_FILENAME = "sqlite_export_set_filename"

FILENAME_MODAL_CALLBACK_ID = "sqlite_export_filename_modal_submit"
FILENAME_BLOCK_ID = "sqlite_export_filename_block"
FILENAME_ACTION_ID = "sqlite_export_filename_input"

_PENDING_EXPORT_SESSIONS: Dict[str, Dict[str, Any]] = {}
_EXPORT_LOCK = threading.Lock()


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


def _sanitize_sqlite_filename(raw_name: Optional[str], backend: str) -> str:
    default_stem = f"exported_{backend}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cleaned = str(raw_name or "").strip()
    if not cleaned:
        return f"{default_stem}.sqlite"

    cleaned = os.path.basename(cleaned)
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", cleaned).strip(" .")
    if not cleaned:
        return f"{default_stem}.sqlite"

    if not cleaned.lower().endswith(".sqlite"):
        cleaned = f"{cleaned}.sqlite"
    return cleaned


def _summarize_target_articles(
    articles: List[Dict[str, Any]],
    total_count: Optional[int] = None,
    selection_mode: str = "전체(기본)",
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
    return {
        "count": count,
        "categories": cats,
        "sources": srcs,
        "selection_mode": selection_mode,
    }


def _build_export_confirm_blocks(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    backend = session.get("storage_backend") or "sqlite"
    backend_label = "Neon DB (`postgres`)" if backend == "postgres" else "로컬 SQLite (`sqlite`)"
    summary = session.get("summary") or {}
    export_filename = _sanitize_sqlite_filename(session.get("export_filename"), backend)

    count = summary.get("count", 0)
    cats = summary.get("categories") or []
    srcs = summary.get("sources") or []
    mode = summary.get("selection_mode") or "전체(기본)"

    cat_text = ", ".join(f"`{c}`" for c in cats[:8]) + (f" 외 {len(cats) - 8}개" if len(cats) > 8 else "")
    src_text = ", ".join(f"`{s}`" for s in srcs[:8]) + (f" 외 {len(srcs) - 8}개" if len(srcs) > 8 else "")

    detail_lines = [
        "*데이터 추출하시겠습니까?*",
        f"• 저장 상태: *{backend_label}* | 선택 범위: `{mode}`",
        f"• 추출 대상 건수: *{count}건*",
        f"• 카테고리: {cat_text if cat_text else '`전체 / 없음`'}",
        f"• 언론사: {src_text if src_text else '`전체 / 없음`'}",
        f"• 저장 파일명: `{export_filename}`",
    ]
    if backend == "sqlite":
        detail_lines.append(f"• 원본 SQLite 파일: `{session.get('sqlite_path') or DEFAULT_SQLITE_PATH}`")

    return [
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": "\n".join(detail_lines)},
        },
        {
            "type": "actions",
            "block_id": "sqlite_export_confirm_actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "직접 선택하기"},
                    "action_id": ACTION_EXPORT_PICK_MANUAL,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "파일명 설정"},
                    "action_id": ACTION_EXPORT_SET_FILENAME,
                },
                {
                    "type": "button",
                    "style": "primary",
                    "text": {"type": "plain_text", "text": "예"},
                    "action_id": ACTION_EXPORT_YES,
                },
                {
                    "type": "button",
                    "style": "danger",
                    "text": {"type": "plain_text", "text": "아니요"},
                    "action_id": ACTION_EXPORT_NO,
                },
            ],
        },
    ]


def _build_picking_return_bar_blocks(picked_count: int) -> List[Dict[str, Any]]:
    return [
        {
            "type": "actions",
            "block_id": "sqlite_export_picking_return_bar",
            "elements": [
                {
                    "type": "button",
                    "style": "primary",
                    "text": {"type": "plain_text", "text": f"선택 완료 ({picked_count}건) → 추출 확인으로"},
                    "action_id": ACTION_EXPORT_DONE_PICKING,
                }
            ],
        }
    ]


def write_articles_to_sqlite_file(articles: List[Dict[str, Any]], output_path: str) -> str:
    """추출 대상 기사들을 새 .sqlite 파일에 기록합니다."""
    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    if os.path.exists(output_path):
        os.remove(output_path)

    conn = sqlite3.connect(output_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS exported_news (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uid TEXT,
                title TEXT,
                category TEXT,
                source TEXT,
                published_at TEXT,
                url TEXT,
                keywords TEXT,
                summary TEXT,
                facts TEXT,
                opinion TEXT,
                raw_json TEXT
            )
            """
        )
        rows = []
        for idx, item in enumerate(articles or []):
            rec = item if isinstance(item, dict) else {"title": str(item)}
            kw_val = rec.get("keywords")
            if isinstance(kw_val, (list, tuple)):
                kw_str = ", ".join(str(k) for k in kw_val if k)
            else:
                kw_str = str(kw_val or "")

            rows.append(
                (
                    str(rec.get("uid") or f"{idx}"),
                    str(rec.get("title") or ""),
                    str(rec.get("category") or ""),
                    str(rec.get("source") or rec.get("source_name") or ""),
                    str(rec.get("published_at") or rec.get("created_at") or ""),
                    str(rec.get("url") or rec.get("link") or ""),
                    kw_str,
                    str(rec.get("summary") or ""),
                    str(rec.get("facts") or ""),
                    str(rec.get("opinion") or ""),
                    json.dumps(rec, ensure_ascii=False, default=str),
                )
            )

        if rows:
            cur.executemany(
                """
                INSERT INTO exported_news (
                    uid, title, category, source, published_at, url,
                    keywords, summary, facts, opinion, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        conn.commit()
    finally:
        conn.close()

    return output_path


def upload_sqlite_without_preview(
    *,
    client: Any,
    channel_id: str,
    file_path: str,
    filename: str,
) -> None:
    """Slack에 .sqlite 파일을 업로드합니다(미리보기/스니펫 텍스트 없이 파일만 첨부)."""
    upload_kwargs: Dict[str, Any] = {
        "channel": channel_id,
        "file": file_path,
        "filename": filename,
        "title": filename,
    }
    try:
        client.files_upload_v2(**upload_kwargs)
    except TypeError:
        client.files_upload(
            channels=channel_id,
            file=file_path,
            filename=filename,
            title=filename,
        )


def start_sqlite_export_confirmation(
    *,
    channel_id: str,
    client: Any,
    tool_args: Optional[Dict[str, Any]] = None,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> None:
    """get_sqlite_file_info 실행 시 현재 저장소 상태에 맞춰 추출 확인 UI를 띄웁니다."""
    args = dict(tool_args or {})
    backend = _resolve_backend(storage_backend or args.get("storage_backend"))
    resolved_sqlite = (sqlite_path or args.get("sqlite_path") or DEFAULT_SQLITE_PATH).strip()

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
    summary = _summarize_target_articles(
        articles=items,
        total_count=total_matched,
        selection_mode="전체(기본)",
    )
    default_filename = _sanitize_sqlite_filename(
        args.get("filename") or args.get("output_filename"),
        backend,
    )

    session: Dict[str, Any] = {
        "channel_id": channel_id,
        "ts": None,
        "storage_backend": backend,
        "sqlite_path": resolved_sqlite,
        "tool_args": args,
        "default_items": items,
        "selected_articles": None,
        "export_filename": default_filename,
        "summary": summary,
    }

    blocks = _build_export_confirm_blocks(session)
    resp = client.chat_postMessage(
        channel=channel_id,
        text="데이터 추출하시겠습니까?",
        blocks=blocks,
    )
    session["ts"] = resp.get("ts")

    with _EXPORT_LOCK:
        _PENDING_EXPORT_SESSIONS[channel_id] = session


def open_sqlite_export_filename_modal(body: Dict[str, Any], client: Any) -> None:
    trigger_id = body.get("trigger_id")
    channel_id = (body.get("channel") or {}).get("id") or ""
    if not trigger_id or not channel_id:
        return

    with _EXPORT_LOCK:
        session = _PENDING_EXPORT_SESSIONS.get(channel_id)
        if not session:
            return
        current_name = str(session.get("export_filename") or "")

    client.views_open(
        trigger_id=trigger_id,
        view={
            "type": "modal",
            "callback_id": FILENAME_MODAL_CALLBACK_ID,
            "private_metadata": json.dumps({"channel_id": channel_id}, ensure_ascii=False),
            "title": {"type": "plain_text", "text": "추출 파일명 설정"},
            "submit": {"type": "plain_text", "text": "적용"},
            "close": {"type": "plain_text", "text": "취소"},
            "blocks": [
                {
                    "type": "input",
                    "block_id": FILENAME_BLOCK_ID,
                    "label": {"type": "plain_text", "text": "저장할 .sqlite 파일명"},
                    "element": {
                        "type": "plain_text_input",
                        "action_id": FILENAME_ACTION_ID,
                        "initial_value": current_name,
                        "placeholder": {"type": "plain_text", "text": "예: news_backup (자동으로 .sqlite 붙음)"},
                    },
                }
            ],
        },
    )


def handle_sqlite_export_filename_modal_submit(body: Dict[str, Any], client: Any) -> Dict[str, Any]:
    try:
        view = body.get("view") or {}
        meta = json.loads(view.get("private_metadata") or "{}")
        channel_id = str(meta.get("channel_id") or "")
        values = (view.get("state") or {}).get("values") or {}
        raw_input = str(
            ((values.get(FILENAME_BLOCK_ID) or {}).get(FILENAME_ACTION_ID) or {}).get("value") or ""
        ).strip()

        if not channel_id:
            return {}

        with _EXPORT_LOCK:
            sess = _PENDING_EXPORT_SESSIONS.get(channel_id)
            if not sess:
                return {}
            backend = sess.get("storage_backend") or "sqlite"
            sess["export_filename"] = _sanitize_sqlite_filename(raw_input, backend)
            updated_blocks = _build_export_confirm_blocks(sess)
            target_ts = sess.get("ts")

        if target_ts:
            client.chat_update(
                channel=channel_id,
                ts=target_ts,
                text="데이터 추출하시겠습니까?",
                blocks=updated_blocks,
            )
    except Exception as e:
        print(f"[EXPORT_FILENAME_MODAL_ERR] {e}")
    return {}


def handle_sqlite_export_action(
    *,
    action_id: str,
    body: Dict[str, Any],
    client: Any,
    execute_export_fn: Optional[Callable[[Dict[str, Any]], Any]] = None,
) -> None:
    """[직접 선택하기] / [파일명 설정] / [선택 완료] / [예] / [아니요] 액션을 처리합니다."""
    channel_id = (body.get("channel") or {}).get("id") or ""
    if not channel_id:
        return

    with _EXPORT_LOCK:
        session = _PENDING_EXPORT_SESSIONS.get(channel_id)
        if not session:
            return
        session_snapshot = dict(session)

    msg_ts = (body.get("message") or {}).get("ts") or session_snapshot.get("ts")

    if action_id == ACTION_EXPORT_SET_FILENAME:
        open_sqlite_export_filename_modal(body=body, client=client)
        return

    if action_id == ACTION_EXPORT_PICK_MANUAL:
        args = session_snapshot.get("tool_args") or {}
        open_rss_data_picker(
            channel_id=channel_id,
            client=client,
            keyword=args.get("keyword"),
            category=args.get("category"),
            source=args.get("source"),
            days=args.get("days"),
            storage_backend=session_snapshot.get("storage_backend"),
            sqlite_path=session_snapshot.get("sqlite_path"),
        )
        current_selected = get_selected_articles_for_channel(channel_id)
        client.chat_postMessage(
            channel=channel_id,
            text="위 목록에서 추출할 기사를 선택한 뒤 아래 버튼을 눌러 주세요.",
            blocks=_build_picking_return_bar_blocks(len(current_selected)),
        )
        return

    if action_id == ACTION_EXPORT_DONE_PICKING:
        picked = get_selected_articles_for_channel(channel_id)
        expire_active_data_picker(
            channel_id=channel_id,
            client=client,
            reason="직접 선택이 완료되어 선택 목록 창을 닫았습니다.",
        )
        new_summary = _summarize_target_articles(
            articles=picked,
            total_count=len(picked),
            selection_mode="직접 선택",
        )
        with _EXPORT_LOCK:
            sess = _PENDING_EXPORT_SESSIONS.get(channel_id)
            if not sess:
                return
            sess["selected_articles"] = picked
            sess["summary"] = new_summary
            updated_blocks = _build_export_confirm_blocks(sess)
            target_ts = sess.get("ts") or msg_ts

        if target_ts:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=target_ts,
                    text="데이터 추출하시겠습니까?",
                    blocks=updated_blocks,
                )
                return
            except Exception:
                pass

        resp = client.chat_postMessage(
            channel=channel_id,
            text="데이터 추출하시겠습니까?",
            blocks=updated_blocks,
        )
        with _EXPORT_LOCK:
            if channel_id in _PENDING_EXPORT_SESSIONS:
                _PENDING_EXPORT_SESSIONS[channel_id]["ts"] = resp.get("ts")
        return

    if action_id == ACTION_EXPORT_NO:
        with _EXPORT_LOCK:
            _PENDING_EXPORT_SESSIONS.pop(channel_id, None)
        if msg_ts:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=msg_ts,
                    text="데이터 추출이 취소되었습니다.",
                    blocks=[
                        {
                            "type": "section",
                            "text": {"type": "mrkdwn", "text": "🚫 _데이터 추출이 취소되었습니다._"},
                        }
                    ],
                )
                return
            except Exception:
                pass
        client.chat_postMessage(channel=channel_id, text="데이터 추출이 취소되었습니다.")
        return

    if action_id == ACTION_EXPORT_YES:
        with _EXPORT_LOCK:
            sess = _PENDING_EXPORT_SESSIONS.pop(channel_id, None) or session_snapshot

        backend = sess.get("storage_backend") or "sqlite"
        filename = _sanitize_sqlite_filename(sess.get("export_filename"), backend)
        articles = (
            sess["selected_articles"]
            if sess.get("selected_articles") is not None
            else sess.get("default_items") or []
        )

        payload = {
            "channel_id": channel_id,
            "storage_backend": backend,
            "sqlite_path": sess.get("sqlite_path"),
            "tool_args": sess.get("tool_args") or {},
            "articles": articles,
            "filename": filename,
            "summary": sess.get("summary") or {},
        }

        if msg_ts:
            try:
                client.chat_update(
                    channel=channel_id,
                    ts=msg_ts,
                    text="데이터 추출을 진행합니다...",
                    blocks=[
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": f"⏳ *데이터 추출을 진행합니다...* (`{filename}`, `{len(articles)}건`)",
                            },
                        }
                    ],
                )
            except Exception:
                pass

        tmp_dir = tempfile.mkdtemp(prefix="slack_sqlite_export_")
        tmp_sqlite_path = os.path.join(tmp_dir, filename)
        try:
            write_articles_to_sqlite_file(articles=articles, output_path=tmp_sqlite_path)
            payload["exported_file_path"] = tmp_sqlite_path
            if callable(execute_export_fn):
                execute_export_fn(payload)

            upload_sqlite_without_preview(
                client=client,
                channel_id=channel_id,
                file_path=tmp_sqlite_path,
                filename=filename,
            )
            client.chat_postMessage(
                channel=channel_id,
                text=f"✅ `{filename}` 추출 완료 (`{len(articles)}건`, 백엔드: `{backend}`)",
            )
        finally:
            for p in (
                tmp_sqlite_path,
                f"{tmp_sqlite_path}-wal",
                f"{tmp_sqlite_path}-shm",
            ):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
            try:
                if os.path.isdir(tmp_dir):
                    os.rmdir(tmp_dir)
            except Exception:
                pass