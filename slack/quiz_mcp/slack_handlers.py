from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Optional

from slack_bolt import App
from slack.quiz_mcp.index_submissions import (
    RECENT_SUBMISSIONS,
    get_channel_quiz_id,
    grade_thread_single_answer,
    read_thread_submissions_doc,
    record_quiz_submission,
    synthesize_llm_grading_explanation,
    write_thread_submissions_doc,
)
from slack.quiz_mcp.quiz_tools import format_quiz_mcp_response_for_slack
from slack.quiz_mcp.registry import invoke_mcp_quiz_tool
from slack.quiz_mcp.runtime import find_quiz_record, get_core_dbms, log_stderr
from slack.quiz_mcp.thread_quiz_tools import post_thread_quiz_id_reply, thread_submit_answer_message
from slack.quiz_mcp.uikit.delete_ui import register_delete_quiz_handlers
from slack.quiz_mcp.uikit.Quiz_list import register_quiz_list_handlers


def _submission_scope_key(body: Dict[str, Any]) -> str:
    msg = body.get("message") or {}
    thread_ts = str(msg.get("thread_ts") or msg.get("ts") or "").strip()
    channel_id = str(((body.get("channel") or {}).get("id")) or "").strip()
    return f"{channel_id}:{thread_ts}" if thread_ts else channel_id


def _load_quiz_from_action_value(raw_value: Optional[str]) -> Dict[str, Any]:
    if not raw_value:
        return {}
    try:
        meta = json.loads(raw_value)
    except Exception:
        return {}
    if not isinstance(meta, dict):
        return {}

    saved_path = str(meta.get("saved_path") or "").strip()
    quiz_id = str(meta.get("quiz_id") or "").strip()
    topic = str(meta.get("topic") or "").strip()

    if saved_path:
        p = Path(saved_path)
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for rec in reversed(data.get("records") or []):
                    if isinstance(rec, dict) and str(rec.get("quiz_id")) == quiz_id:
                        return rec
            except Exception:
                pass

    dbms = get_core_dbms()
    return find_quiz_record(dbms, quiz_id=quiz_id, topic=topic or None) or {}


def register_slack_quiz_handlers(bolt_app: App) -> None:
    register_quiz_list_handlers(
        bolt_app,
        get_dbms_fn=get_core_dbms,
        invoke_tool_fn=invoke_mcp_quiz_tool,
        format_response_fn=format_quiz_mcp_response_for_slack,
    )
    register_delete_quiz_handlers(
        bolt_app,
        get_dbms_fn=get_core_dbms,
        invoke_tool_fn=lambda t_name, t_args: invoke_mcp_quiz_tool(
            t_name,
            {**dict(t_args or {}), "confirmed": True},
        ),
    )

    @bolt_app.action("quiz_choice_select")
    def _on_choice_select(ack, body):
        ack()
        user_id = ((body.get("user") or {}).get("id")) or ""
        scope_key = _submission_scope_key(body)
        action = (body.get("actions") or [{}])[0]
        selected_val = (
            ((action.get("selected_option") or {}).get("value"))
            or ((action.get("selected_option") or {}).get("text") or {}).get("text")
            or action.get("value")
            or ""
        )
        rec = _load_quiz_from_action_value(action.get("value"))
        prev = RECENT_SUBMISSIONS.get((user_id, scope_key)) or {}
        choices_list = list(prev.get("selected_choices") or [])
        if selected_val and selected_val not in choices_list:
            choices_list.append(str(selected_val))
        record_quiz_submission(
            user_id=user_id,
            scope_key=scope_key,
            quiz_record=rec or prev.get("quiz_record") or {},
            submission_type="choice",
            selected_choices=choices_list,
        )

    @bolt_app.action("quiz_choice_submit")
    def _on_choice_submit(ack, body, client):
        ack()
        user_id = ((body.get("user") or {}).get("id")) or ""
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_obj = body.get("message") or {}
        thread_ts = str(msg_obj.get("thread_ts") or msg_obj.get("ts") or "").strip()
        scope_key = _submission_scope_key(body)
        action = (body.get("actions") or [{}])[0]
        rec = _load_quiz_from_action_value(action.get("value"))
        prev = RECENT_SUBMISSIONS.get((user_id, scope_key)) or RECENT_SUBMISSIONS.get((user_id, "*")) or {}
        effective_rec = rec or prev.get("quiz_record") or {}

        selected_choices = list(prev.get("selected_choices") or [])
        if not selected_choices and action.get("value"):
            try:
                meta = json.loads(action["value"])
                if isinstance(meta, dict) and meta.get("selected_choice"):
                    selected_choices = [str(meta["selected_choice"])]
            except Exception:
                pass

        record_quiz_submission(
            user_id=user_id,
            scope_key=scope_key,
            quiz_record=effective_rec,
            submission_type="choice",
            selected_choices=selected_choices,
        )

        dbms = get_core_dbms()
        qid = str(effective_rec.get("quiz_id") or "").strip() or get_channel_quiz_id(dbms, channel_id)
        if qid and thread_ts:
            picked_nums = [
                int(m.group(1))
                for c in selected_choices
                for m in [re.search(r"([1-9]|10)", str(c))]
                if m
            ]
            ans_summary = ", ".join(selected_choices)
            submit_fn = getattr(thread_submit_answer_message, "fn", thread_submit_answer_message)
            submit_res = submit_fn(
                thread_ts=thread_ts,
                user_id=user_id or "learner",
                user_answer=ans_summary,
                selected_indices=picked_nums or None,
                message_text=f"[UI 객관식 제출] {ans_summary}",
                channel_id=channel_id,
                quiz_id=qid,
            )
            if isinstance(submit_res, dict) and submit_res.get("ok"):
                sub_doc = read_thread_submissions_doc(dbms, qid)
                target_mid = (submit_res.get("message_entry") or {}).get("message_id")
                for item in sub_doc.get("messages") or []:
                    if isinstance(item, dict) and item.get("message_id") == target_mid:
                        item["kind"] = "ui_submission"
                        item["source"] = "quiz_ui"
                        break
                write_thread_submissions_doc(dbms, qid, sub_doc)

        if channel_id:
            client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts or None,
                text="✅ 객관식 답안이 제출되었습니다. `@봇 제출한거 평가해줘`로 채점을 요청해 보세요!",
            )

    @bolt_app.action(re.compile(r"^quiz_ox_select_(o|x)$"))
    def _on_ox_select(ack, body, client):
        ack()
        user_id = ((body.get("user") or {}).get("id")) or ""
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_obj = body.get("message") or {}
        thread_ts = str(msg_obj.get("thread_ts") or msg_obj.get("ts") or "").strip()
        scope_key = _submission_scope_key(body)

        action = (body.get("actions") or [{}])[0]
        try:
            payload = json.loads(action.get("value") or "{}")
        except Exception:
            payload = {}

        meta_json = json.dumps(payload.get("meta") or {}, ensure_ascii=False)
        rec = _load_quiz_from_action_value(meta_json)
        ox_mark = str(payload.get("ox") or "").upper()
        choice_idx = int(payload.get("choice_index") if payload.get("choice_index") is not None else (0 if ox_mark == "O" else 1))
        selected_label = f"{ox_mark} ({'참' if ox_mark == 'O' else '거짓'})" if ox_mark in ("O", "X") else str(choice_idx + 1)

        record_quiz_submission(
            user_id=user_id, scope_key=scope_key, quiz_record=rec,
            submission_type="choice", selected_choices=[selected_label],
        )

        dbms = get_core_dbms()
        qid = str(rec.get("quiz_id") or "").strip() or get_channel_quiz_id(dbms, channel_id)
        if qid and thread_ts:
            submit_fn = getattr(thread_submit_answer_message, "fn", thread_submit_answer_message)
            submit_fn(
                thread_ts=thread_ts, user_id=user_id or "learner", user_answer=selected_label,
                selected_indices=[choice_idx + 1], message_text=f"[UI OX 제출] {selected_label}",
                channel_id=channel_id, quiz_id=qid,
            )

        if channel_id:
            client.chat_postMessage(
                channel=channel_id, thread_ts=thread_ts or None,
                text=f"⭕/❌ *{selected_label}* 답안이 제출되었습니다.",
            )

    @bolt_app.action("quiz_multi_choice_select")
    def _on_multi_choice_select(ack, body):
        ack()
        user_id = ((body.get("user") or {}).get("id")) or ""
        scope_key = _submission_scope_key(body)
        action = (body.get("actions") or [{}])[0]
        selected_opts = action.get("selected_options") or []
        selected_vals = [
            str((opt.get("value") if isinstance(opt.get("value"), str) else ((opt.get("text") or {}).get("text") or "")))
            for opt in selected_opts
            if isinstance(opt, dict)
        ]
        prev = RECENT_SUBMISSIONS.get((user_id, scope_key)) or {}
        record_quiz_submission(
            user_id=user_id, scope_key=scope_key, quiz_record=prev.get("quiz_record") or {},
            submission_type="choice", selected_choices=selected_vals,
        )

    def _open_subjective_submit_modal(*, body: Dict[str, Any], client: Any, title_text: str, label_text: str, placeholder_text: str) -> None:
        trigger_id = body.get("trigger_id")
        if not trigger_id:
            return
        action = (body.get("actions") or [{}])[0]
        channel_id = ((body.get("channel") or {}).get("id")) or ""
        msg_obj = body.get("message") or {}
        thread_ts = str(msg_obj.get("thread_ts") or msg_obj.get("ts") or "").strip()

        private_meta = json.dumps(
            {"action_value": action.get("value") or "", "channel_id": channel_id, "thread_ts": thread_ts},
            ensure_ascii=False,
        )[:2900]

        client.views_open(
            trigger_id=trigger_id,
            view={
                "type": "modal",
                "callback_id": "quiz_essay_modal_submit",
                "private_metadata": private_meta,
                "title": {"type": "plain_text", "text": title_text[:24]},
                "submit": {"type": "plain_text", "text": "제출"},
                "close": {"type": "plain_text", "text": "취소"},
                "blocks": [
                    {
                        "type": "input",
                        "block_id": "essay_answer_block",
                        "label": {"type": "plain_text", "text": label_text[:200]},
                        "element": {
                            "type": "plain_text_input",
                            "action_id": "essay_answer_input",
                            "multiline": True,
                            "placeholder": {"type": "plain_text", "text": placeholder_text[:150]},
                        },
                    }
                ],
            },
        )

    @bolt_app.action("quiz_essay_modal_open")
    def _on_essay_modal_open(ack, body, client):
        ack()
        _open_subjective_submit_modal(
            body=body, client=client, title_text="서술형 답안 제출",
            label_text="답안을 작성해 주세요", placeholder_text="핵심 근거와 논리를 서술해 주세요.",
        )

    @bolt_app.action("quiz_blank_modal_open")
    def _on_blank_modal_open(ack, body, client):
        ack()
        _open_subjective_submit_modal(
            body=body, client=client, title_text="빈칸 추론 답안 제출",
            label_text="빈칸에 들어갈 내용을 입력하세요", placeholder_text="문맥에 맞는 핵심 개념이나 표현을 적어주세요.",
        )

    @bolt_app.action("quiz_short_modal_open")
    def _on_short_modal_open(ack, body, client):
        ack()
        _open_subjective_submit_modal(
            body=body, client=client, title_text="단답형 답안 제출",
            label_text="핵심 용어·개념·수치를 입력하세요", placeholder_text="핵심 키워드 위주로 간결하게 입력해 주세요.",
        )

    @bolt_app.view("quiz_essay_modal_submit")
    def _on_essay_modal_submit(ack, body, client):
        ack()
        values = ((body.get("view") or {}).get("state") or {}).get("values") or {}
        answer = (((values.get("essay_answer_block") or {}).get("essay_answer_input") or {}).get("value") or "").strip()
        user_id = ((body.get("user") or {}).get("id")) or ""

        meta_raw = ((body.get("view") or {}).get("private_metadata")) or ""
        channel_id = ""
        thread_ts = ""
        rec: Dict[str, Any] = {}
        try:
            p_meta = json.loads(meta_raw) if meta_raw else {}
            if isinstance(p_meta, dict):
                channel_id = str(p_meta.get("channel_id") or "").strip()
                thread_ts = str(p_meta.get("thread_ts") or "").strip()
                rec = _load_quiz_from_action_value(p_meta.get("action_value"))
        except Exception:
            pass

        scope_key = f"{channel_id}:{thread_ts}" if (channel_id and thread_ts) else (channel_id or "*")
        if not rec:
            prev = RECENT_SUBMISSIONS.get((user_id, scope_key)) or RECENT_SUBMISSIONS.get((user_id, "*")) or {}
            rec = prev.get("quiz_record") or {}

        record_quiz_submission(user_id=user_id, scope_key=scope_key, quiz_record=rec, submission_type="essay", essay_answer=answer)

        dbms = get_core_dbms()
        qid = str(rec.get("quiz_id") or "").strip() or get_channel_quiz_id(dbms, channel_id)
        sub_doc = read_thread_submissions_doc(dbms, qid) if qid else {}
        effective_mode = str(sub_doc.get("grading_mode") or rec.get("submission_grading_mode") or "auto").strip().lower()

        if qid and thread_ts:
            submit_fn = getattr(thread_submit_answer_message, "fn", thread_submit_answer_message)
            submit_fn(
                thread_ts=thread_ts, user_id=user_id or "learner", user_answer=answer,
                message_text=f"[UI 주관식/서술형 제출] {answer}", channel_id=channel_id, quiz_id=qid,
            )

        graded_msg = ""
        if qid and answer and effective_mode != "batch":
            try:
                ev = grade_thread_single_answer(dbms=dbms, rec=rec, user_id=user_id or "learner", user_answer=answer)
                reasoned = synthesize_llm_grading_explanation(
                    quiz_id=qid, rec=rec, user_id=user_id or "learner", user_answer=answer, raw_eval=ev,
                )
                graded_msg = f"\n\n📊 *채점 결과 (`{qid}`)*\n{reasoned}"
            except Exception as exc:
                log_stderr(f"[QUIZ_ESSAY_AUTO_GRADE_ERR]: {exc}")

        if channel_id and thread_ts:
            post_thread_quiz_id_reply(
                client=client, channel_id=channel_id, thread_ts=thread_ts,
                text=(
                    f"📝 <@{user_id}> 님의 서술형 답안이 제출되었습니다."
                    f"{graded_msg or ' (`batch` 모드라 누적되었습니다. 채점을 요청해 주세요.)'}"
                ),
            )
        elif user_id:
            try:
                client.chat_postMessage(
                    channel=user_id,
                    text=f"📝 답안이 접수되었습니다.\n> {answer[:500] or '(빈 답안)'}{graded_msg}",
                )
            except Exception as exc:
                log_stderr(f"[QUIZ_ESSAY_SUBMIT_ERR]: {exc}")