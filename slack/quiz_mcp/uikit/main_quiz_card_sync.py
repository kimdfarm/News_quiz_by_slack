from __future__ import annotations

import json
import re
import threading
from typing import Any, Callable, Dict, List, Optional

from quiz_mcp.uikit.slack_quiz_ui_kit import build_quiz_slack_blocks, extract_quiz_record


def _replace_creation_badge_with_loaded(text: str) -> str:
    """저장된 퀴즈 조회 시 '[퀴즈 생성 완료]' 문구를 '[저장된 퀴즈 불러옴]'으로 치환합니다."""
    if not text:
        return "[저장된 퀴즈 불러옴]"
    replaced = re.sub(r"\[?\s*퀴즈\s*생성\s*완료\s*\]?", "[저장된 퀴즈 불러옴]", text)
    if "[저장된 퀴즈 불러옴]" not in replaced:
        return f"[저장된 퀴즈 불러옴] {replaced}"
    return replaced


def _normalize_loaded_blocks(
    blocks: Optional[List[Dict[str, Any]]],
) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(blocks, list):
        return blocks
    new_blocks: List[Dict[str, Any]] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            new_blocks.append(blk)
            continue
        copied = json.loads(json.dumps(blk, ensure_ascii=False))
        txt_obj = copied.get("text")
        if isinstance(txt_obj, dict) and isinstance(txt_obj.get("text"), str):
            txt_obj["text"] = _replace_creation_badge_with_loaded(txt_obj["text"])
        new_blocks.append(copied)
    return new_blocks


def render_quiz_card_for_slack(
    quiz_or_payload: Dict[str, Any],
    *,
    tool_name: str = "generate_quiz",
    saved_path: Optional[str] = None,
    ls_project: Optional[str] = None,
    is_loaded_from_saved: bool = False,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """퀴즈 레코드를 추출하고 Slack 렌더링용 (rendered_dict, quiz_record)을 반환합니다."""
    rec = extract_quiz_record(quiz_or_payload)
    eff_saved_path = saved_path or rec.get("saved_path")
    eff_ls_project = (
        ls_project
        or rec.get("ls_project")
        or ((rec.get("langsmith") or {}).get("project_name"))
    )

    rendered = build_quiz_slack_blocks(
        rec,
        tool_name=tool_name,
        saved_path=eff_saved_path,
        ls_project=eff_ls_project,
    )
    out: Dict[str, Any] = {
        "text": rendered.get("text") or "",
        "blocks": rendered.get("blocks") or [],
    }
    if is_loaded_from_saved:
        out["text"] = _replace_creation_badge_with_loaded(out["text"])
        out["blocks"] = _normalize_loaded_blocks(out.get("blocks")) or []
    return out, rec


class MainQuizCardSyncStore:
    """메인 퀴즈 카드의 message ts와 스레드/퀴즈 ID 매핑을 스레드 안전하게 관리합니다."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_quiz: Dict[str, Dict[str, Any]] = {}
        self._by_thread: Dict[str, str] = {}
        self._by_channel: Dict[str, str] = {}

    def bind_main_card(
        self,
        *,
        channel_id: str,
        quiz_id: str,
        main_ts: str,
        thread_ts: Optional[str] = None,
        record: Optional[Dict[str, Any]] = None,
    ) -> None:
        cid = str(channel_id or "").strip()
        qid = str(quiz_id or "").strip()
        ts = str(main_ts or "").strip()
        if not cid or not qid or not ts:
            return

        entry = {
            "main_ts": ts,
            "thread_ts": str(thread_ts).strip() if thread_ts else None,
            "record": dict(record) if isinstance(record, dict) else {},
        }
        with self._lock:
            self._by_quiz[f"{cid}:{qid}"] = entry
            self._by_channel[cid] = qid
            if thread_ts:
                self._by_thread[f"{cid}:{str(thread_ts).strip()}"] = qid

    def resolve_target(
        self,
        *,
        channel_id: str,
        quiz_id: Optional[str] = None,
        thread_ts: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
        """재작성 대상의 기존 quiz_id와 매핑 정보를 찾습니다."""
        cid = str(channel_id or "").strip()
        if not cid:
            return None, None

        with self._lock:
            candidate_qid = str(quiz_id or "").strip()
            if not candidate_qid and thread_ts:
                candidate_qid = self._by_thread.get(f"{cid}:{str(thread_ts).strip()}", "")
            if not candidate_qid:
                candidate_qid = self._by_channel.get(cid, "")

            if candidate_qid:
                info = self._by_quiz.get(f"{cid}:{candidate_qid}")
                if info:
                    return candidate_qid, dict(info)

            if thread_ts:
                tts = str(thread_ts).strip()
                prefix = f"{cid}:"
                for k, v in self._by_quiz.items():
                    if k.startswith(prefix) and v.get("thread_ts") == tts:
                        return k.split(":", 1)[1], dict(v)

            return (candidate_qid or None), None

    def replace_quiz_binding(
        *,
        channel_id: str,
        old_quiz_id: Optional[str],
        new_quiz_id: str,
        main_ts: str,
        thread_ts: Optional[str] = None,
        record: Optional[Dict[str, Any]] = None,
    ) -> None:
        cid = str(channel_id or "").strip()
        new_qid = str(new_quiz_id or "").strip()
        ts = str(main_ts or "").strip()
        if not cid or not new_qid or not ts:
            return

        with self._lock:
            if old_quiz_id and str(old_quiz_id).strip() != new_qid:
                self._by_quiz.pop(f"{cid}:{str(old_quiz_id).strip()}", None)

            effective_thread_ts = str(thread_ts).strip() if thread_ts else None
            self._by_quiz[f"{cid}:{new_qid}"] = {
                "main_ts": ts,
                "thread_ts": effective_thread_ts,
                "record": dict(record) if isinstance(record, dict) else {},
            }
            self._by_channel[cid] = new_qid
            if effective_thread_ts:
                self._by_thread[f"{cid}:{effective_thread_ts}"] = new_qid

    def get_active_quiz_id(
        self,
        *,
        channel_id: str,
        thread_ts: Optional[str] = None,
    ) -> Optional[str]:
        cid = str(channel_id or "").strip()
        if not cid:
            return None
        with self._lock:
            if thread_ts:
                qid = self._by_thread.get(f"{cid}:{str(thread_ts).strip()}")
                if qid:
                    return qid
            return self._by_channel.get(cid)


MAIN_QUIZ_CARD_STORE = MainQuizCardSyncStore()


def post_main_quiz_card(
    *,
    client: Any,
    channel_id: str,
    quiz_or_payload: Dict[str, Any],
    thread_ts: Optional[str] = None,
    tool_name: str = "generate_quiz",
    saved_path: Optional[str] = None,
    ls_project: Optional[str] = None,
    is_loaded_from_saved: bool = False,
    store: MainQuizCardSyncStore = MAIN_QUIZ_CARD_STORE,
) -> Dict[str, Any]:
    """메인 채널에 퀴즈 카드를 게시하고 main_ts를 저장합니다."""
    rendered, rec = render_quiz_card_for_slack(
        quiz_or_payload,
        tool_name=tool_name,
        saved_path=saved_path,
        ls_project=ls_project,
        is_loaded_from_saved=is_loaded_from_saved,
    )

    kwargs: Dict[str, Any] = {
        "channel": channel_id,
        "text": rendered["text"] or "[퀴즈 카드]",
    }
    if rendered.get("blocks"):
        kwargs["blocks"] = rendered["blocks"]
    if thread_ts:
        kwargs["thread_ts"] = thread_ts

    resp = client.chat_postMessage(**kwargs)
    main_ts = str((resp or {}).get("ts") or "").strip()
    qid = str(rec.get("quiz_id") or "").strip()

    if main_ts and qid:
        store.bind_main_card(
            channel_id=channel_id,
            quiz_id=qid,
            main_ts=main_ts,
            thread_ts=thread_ts,
            record=rec,
        )

    return {
        "ok": bool(main_ts),
        "main_ts": main_ts,
        "quiz_id": qid,
        "quiz_record": rec,
        "slack_response": resp,
    }


def sync_rewritten_main_quiz_card(
    *,
    client: Any,
    channel_id: str,
    regen_result: Dict[str, Any],
    old_quiz_id: Optional[str] = None,
    thread_ts: Optional[str] = None,
    fallback_main_ts: Optional[str] = None,
    post_thread_notice: bool = False,
    store: MainQuizCardSyncStore = MAIN_QUIZ_CARD_STORE,
) -> Dict[str, Any]:
    """재작성 결과를 바탕으로 메인 퀴즈 카드를 chat_update하고 스레드 quiz_id를 갱신합니다."""
    rendered, new_rec = render_quiz_card_for_slack(
        regen_result,
        tool_name="regenerate_quiz",
        saved_path=(regen_result or {}).get("saved_path"),
        ls_project=(regen_result or {}).get("ls_project"),
        is_loaded_from_saved=False,
    )
    new_qid = str(
        new_rec.get("quiz_id") or (regen_result or {}).get("quiz_id") or ""
    ).strip()

    resolved_old_qid, info = store.resolve_target(
        channel_id=channel_id,
        quiz_id=old_quiz_id,
        thread_ts=thread_ts,
    )
    target_old_qid = str(old_quiz_id or resolved_old_qid or "").strip() or None
    main_ts = str((info or {}).get("main_ts") or fallback_main_ts or "").strip()
    effective_thread_ts = (
        str(thread_ts or (info or {}).get("thread_ts") or "").strip() or None
    )

    if not new_qid or not main_ts:
        return {
            "ok": False,
            "reason": "missing_new_quiz_id_or_main_ts",
            "old_quiz_id": target_old_qid,
            "new_quiz_id": new_qid,
            "main_ts": main_ts,
        }

    update_kwargs: Dict[str, Any] = {
        "channel": channel_id,
        "ts": main_ts,
        "text": rendered["text"] or "[퀴즈 재작성 완료]",
    }
    if rendered.get("blocks"):
        update_kwargs["blocks"] = rendered["blocks"]

    client.chat_update(**update_kwargs)

    store.replace_quiz_binding(
        channel_id=channel_id,
        old_quiz_id=target_old_qid,
        new_quiz_id=new_qid,
        main_ts=main_ts,
        thread_ts=effective_thread_ts,
        record=new_rec,
    )

    if post_thread_notice and effective_thread_ts:
        notice_lines = ["🔄 퀴즈가 재작성되어 메인 카드와 동기화되었습니다."]
        if target_old_qid and target_old_qid != new_qid:
            notice_lines.append(
                f"• 이전 ID: `{target_old_qid}` → *현재 활성 ID: `{new_qid}`*"
            )
        else:
            notice_lines.append(f"• *현재 활성 ID: `{new_qid}`*")
        if new_rec.get("title"):
            notice_lines.append(f"• 새 제목: *{new_rec['title']}*")

        client.chat_postMessage(
            channel=channel_id,
            thread_ts=effective_thread_ts,
            text="\n".join(notice_lines),
        )

    return {
        "ok": True,
        "old_quiz_id": target_old_qid,
        "new_quiz_id": new_qid,
        "main_ts": main_ts,
        "thread_ts": effective_thread_ts,
    }


def run_thread_rewrite_and_sync(
    *,
    client: Any,
    channel_id: str,
    thread_ts: Optional[str],
    regenerate_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    base_record: Optional[Dict[str, Any]] = None,
    old_quiz_id: Optional[str] = None,
    rewrite_instruction: str = "",
    store: MainQuizCardSyncStore = MAIN_QUIZ_CARD_STORE,
) -> Dict[str, Any]:
    """기존 레코드 기반으로 재작성 함수를 호출한 뒤 메인 카드와 스레드 ID를 즉시 동기화합니다."""
    active_qid, info = store.resolve_target(
        channel_id=channel_id,
        quiz_id=old_quiz_id,
        thread_ts=thread_ts,
    )
    source_rec = dict(base_record or (info or {}).get("record") or {})
    if active_qid and not source_rec.get("quiz_id"):
        source_rec["quiz_id"] = active_qid

    regen_result = regenerate_fn(
        {
            "quiz_id": active_qid,
            "quiz_record": source_rec,
            "instruction": rewrite_instruction,
            "channel_id": channel_id,
            "thread_ts": thread_ts,
        }
    )

    sync_res = sync_rewritten_main_quiz_card(
        client=client,
        channel_id=channel_id,
        regen_result=regen_result,
        old_quiz_id=active_qid,
        thread_ts=thread_ts,
        store=store,
    )
    return {
        "regen_result": regen_result,
        "sync_result": sync_res,
    }