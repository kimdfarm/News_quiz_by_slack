from __future__ import annotations

from datetime import datetime, timezone
import inspect
import json
import os
import re
from typing import Any, Dict, List, Optional
import uuid
from slack.quiz_mcp.langsmith_feedback import (
    append_feedback_example_to_langsmith_dataset,
    record_quiz_feedback_to_langsmith,
)
from QUIZ.engine.quiz_engine_main import regenerate_quiz_from_record
from QUIZ.rag.hybrid_rag_store import normalize_storage_mode
from QUIZ.router.thread_quiz_router import route_thread_quiz_tool
from QUIZ.storage.quiz_grader import _extract_json, review_quiz_rebuttal
from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from QUIZ.storage.quiz_postprocess import extract_urls_from_record
from slack.quiz_mcp.index_submissions import (
    RECENT_SUBMISSIONS,
    evaluate_recent_submission,
    extract_quiz_id_from_text,
    get_channel_quiz_id,
    grade_thread_single_answer,
    read_thread_submissions_doc,
    resolve_thread_quiz_context,
    synthesize_llm_grading_explanation,
    thread_submission_file_path,
    write_thread_submissions_doc,
)
from slack.quiz_mcp.runtime import default_llm_call
from slack.quiz_mcp.quiz_tools import core_mcp, evaluate_submitted_quiz
from slack.quiz_mcp.runtime import default_llm_call, find_quiz_record, get_core_dbms, log_stderr
from slack.quiz_mcp.uikit.main_quiz_card_sync import MAIN_QUIZ_CARD_STORE, sync_rewritten_main_quiz_card


def post_thread_quiz_id_reply(
    *,
    client: Any,
    channel_id: str,
    thread_ts: str,
    text: str,
    blocks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if not channel_id or not thread_ts:
        return {"ok": False, "error": "thread_ts가 없어 스레드 답변을 전송할 수 없습니다."}
    kwargs: Dict[str, Any] = {"channel": channel_id, "thread_ts": thread_ts, "text": text}
    if blocks:
        kwargs["blocks"] = blocks
    resp = client.chat_postMessage(**kwargs)
    if isinstance(resp, dict):
        slack_payload: Any = resp
    elif hasattr(resp, "data"):
        slack_payload = resp.data
    else:
        slack_payload = str(resp)
    return {"ok": True, "slack_response": slack_payload}


@core_mcp.tool()
def thread_rewrite_quiz(
    thread_ts: str,
    instruction: Optional[str] = None,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    target_format: Optional[str] = None,
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    topic: Optional[str] = None,
    user_text: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = resolve_thread_quiz_context(
        thread_ts=thread_ts, channel_id=channel_id, quiz_id=quiz_id,
        parent_message_text=parent_message_text, topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    effective_instruction = str(
        instruction or user_text or parent_message_text or ""
    ).strip()
    if not effective_instruction:
        return {
            "ok": False,
            "thread_only": True,
            "error": "재작성 지시사항(instruction)이 비어 있습니다.",
        }

    dbms: QuizProjectDBMS = ctx["dbms"]
    source_quiz: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]
    mode = normalize_storage_mode(source_quiz.get("storage_mode") or "sqlite")

    regen = regenerate_quiz_from_record(
        source_quiz=source_quiz,
        user_text=effective_instruction,
        llm_call_fn=default_llm_call,
        dbms=dbms,
        target_format=target_format or question_type,
        num_choices=num_choices,
        num_correct=num_correct,
        storage_mode=mode,
    )
    new_qid = str(
        (regen or {}).get("quiz_id")
        or (((regen or {}).get("quiz_record") or {}).get("quiz_id"))
        or qid
    ).strip()
    return {
        "ok": True,
        "thread_only": True,
        "quiz_id": qid,
        "old_quiz_id": qid,
        "new_quiz_id": new_qid,
        "thread_ts": thread_ts,
        "result": regen,
    }


@core_mcp.tool()
def thread_feedback_quiz(
    thread_ts: str,
    rebuttal_text: Optional[str] = None,
    focus: Optional[str] = None,
    user_id: str = "learner",
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = resolve_thread_quiz_context(
        thread_ts=thread_ts, channel_id=channel_id, quiz_id=quiz_id,
        parent_message_text=parent_message_text, topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]
    argument = str(rebuttal_text or focus or "").strip()

    rebuttal_res = (
        review_quiz_rebuttal(
            quiz_record=rec, user_message=argument, user_id=user_id,
            llm_call_fn=default_llm_call, dbms=dbms,
        )
        if argument else None
    )

    evidence = {
        "quiz_id": qid,
        "title": rec.get("title"),
        "passage": rec.get("passage") or "",
        "questions": rec.get("questions") or [],
        "rubric": rec.get("rubric") or [],
        "source_urls": extract_urls_from_record(rec),
    }
    prompt = (
        "당신은 논증 검증관이자 출제 피드백 전문가입니다. 반드시 한국어 JSON만 출력하세요.\n"
        "사용자 반박/의견이 있으면 문제 근거와 대조하여 근거 대조 → 논리적 반박 → 결론 순으로 논리적으로 반박하세요.\n\n"
        f"[반박/요청]\n{argument or '문항 피드백'}\n\n"
        f"[문제 근거]\n{json.dumps(evidence, ensure_ascii=False, default=str)[:3400]}\n\n"
        '출력 형식: {"rebuttal_verdict": "...", "logical_rebuttal": "...", "summary": "...", "feedback_points": []}'
    )
    raw = default_llm_call(prompt, 1600) or ""
    parsed = _extract_json(raw)
    if not parsed:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {"logical_rebuttal": (rebuttal_res or {}).get("raw_reply") or raw.strip()}

    fb_list = list(rec.get("item_feedbacks") or [])
    fb_list.append({
        "feedback_id": f"fb_{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thread_ts": thread_ts,
        "user_id": user_id,
        "rebuttal_text": argument,
        "feedback": parsed,
    })
    rec["item_feedbacks"] = fb_list[-30:]
    dbms.save_quiz(topic=str(rec.get("topic") or "general"), quiz_record=rec, thread_ts=thread_ts, channel_id=channel_id)
    feedback_key = "rebuttal" if argument else "user_feedback"
    comment_txt = (
        str(parsed.get("logical_rebuttal") or parsed.get("summary") or "").strip()
        or argument
        or "문항 피드백"
    )
    record_quiz_feedback_to_langsmith(
        key=feedback_key,
        comment=comment_txt,
        quiz_id=qid,
        user_id=user_id,
        channel_id=str(channel_id or ""),
        thread_ts=thread_ts,
        quiz_record=rec,
        extra_metadata={
            "topic": rec.get("topic") or "",
            "quiz_title": rec.get("title") or "",
            "rebuttal_text": argument,
            "rebuttal_verdict": parsed.get("rebuttal_verdict"),
        },
    )
    append_feedback_example_to_langsmith_dataset(
        feedback_type=feedback_key,
        quiz_id=qid,
        user_id=user_id,
        user_input=argument or "문항 피드백",
        model_output=parsed,
        quiz_record=rec,
    )
    return {
        "ok": True, "thread_only": True, "quiz_id": qid, "thread_ts": thread_ts,
        "rebuttal_review": rebuttal_res, "feedback": parsed,
    }


@core_mcp.tool()
def thread_critique_quiz(
    thread_ts: str,
    critique_angle: Optional[str] = None,
    user_id: str = "learner",
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = resolve_thread_quiz_context(
        thread_ts=thread_ts, channel_id=channel_id, quiz_id=quiz_id,
        parent_message_text=parent_message_text, topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]
    msg = critique_angle or "이 문제의 논리 구조, 지문 정합성, 선택지/정답, 해설의 허점을 비평해 주세요."
    crit = review_quiz_rebuttal(
        quiz_record=rec, user_message=msg, user_id=user_id, llm_call_fn=default_llm_call, dbms=dbms,
    )
    critique_comment = str(crit.get("raw_reply") or crit.get("critique") or msg)
    record_quiz_feedback_to_langsmith(
        key="critique",
        comment=critique_comment,
        quiz_id=qid,
        user_id=user_id,
        channel_id=str(channel_id or ""),
        thread_ts=thread_ts,
        quiz_record=rec,
        extra_metadata={
            "topic": rec.get("topic") or "",
            "quiz_title": rec.get("title") or "",
            "critique_angle": msg,
        },
    )
    append_feedback_example_to_langsmith_dataset(
        feedback_type="critique",
        quiz_id=qid,
        user_id=user_id,
        user_input=msg,
        model_output=crit if isinstance(crit, dict) else {"critique": critique_comment},
        quiz_record=rec,
    )
    return {"ok": True, "thread_only": True, "quiz_id": qid, "thread_ts": thread_ts, "critique": crit}


@core_mcp.tool()
def thread_set_grading_mode(
    thread_ts: str,
    grading_mode: str = "auto",
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    mode = str(grading_mode or "auto").strip().lower()
    if mode not in ("auto", "batch"):
        return {"ok": False, "thread_only": True, "error": "grading_mode는 'auto' 또는 'batch'여야 합니다."}

    ctx = resolve_thread_quiz_context(
        thread_ts=thread_ts, channel_id=channel_id, quiz_id=quiz_id,
        parent_message_text=parent_message_text, topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    sub_doc = read_thread_submissions_doc(dbms, qid)
    sub_doc["grading_mode"] = mode
    sub_file = write_thread_submissions_doc(dbms, qid, sub_doc)

    rec["submission_grading_mode"] = mode
    dbms.save_quiz(topic=str(rec.get("topic") or "general"), quiz_record=rec, thread_ts=thread_ts, channel_id=channel_id)

    pending_cnt = sum(1 for m in (sub_doc.get("messages") or []) if not m.get("graded"))
    return {
        "ok": True, "thread_only": True, "quiz_id": qid, "thread_ts": thread_ts,
        "grading_mode": mode, "pending_ungraded_count": pending_cnt, "submissions_file": sub_file,
    }


@core_mcp.tool()
def thread_submit_answer_message(
    thread_ts: str,
    user_id: str,
    user_answer: str = "",
    selected_indices: Optional[List[int]] = None,
    message_text: Optional[str] = None,
    grading_mode: Optional[str] = None,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = resolve_thread_quiz_context(
        thread_ts=thread_ts, channel_id=channel_id, quiz_id=quiz_id,
        parent_message_text=parent_message_text, topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    sub_doc = read_thread_submissions_doc(dbms, qid)
    effective_mode = str(grading_mode or sub_doc.get("grading_mode") or rec.get("submission_grading_mode") or "auto").strip().lower()
    if effective_mode not in ("auto", "batch"):
        effective_mode = "auto"
    sub_doc["grading_mode"] = effective_mode

    ans_clean = str(user_answer or "").strip()
    msg_clean = str(message_text if message_text is not None else ans_clean).strip()
    sel_clean = [int(x) for x in (selected_indices or []) if str(x).isdigit()]

    msg_entry: Dict[str, Any] = {
        "message_id": f"msg_{uuid.uuid4().hex[:8]}",
        "quiz_id": qid,
        "thread_ts": thread_ts,
        "channel_id": str(channel_id or "").strip(),
        "user_id": str(user_id or "anonymous").strip(),
        "user_answer": ans_clean,
        "selected_indices": sel_clean,
        "message_text": msg_clean,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "graded": False,
        "evaluation": None,
    }

    immediate_eval = None
    if effective_mode == "auto" and (ans_clean or sel_clean):
        immediate_eval = grade_thread_single_answer(
            dbms=dbms, rec=rec, user_id=msg_entry["user_id"],
            user_answer=ans_clean or msg_clean, selected_indices=sel_clean or None,
        )
        msg_entry["graded"] = True
        msg_entry["graded_at"] = datetime.now(timezone.utc).isoformat()
        msg_entry["evaluation"] = immediate_eval

    messages = list(sub_doc.get("messages") or [])
    messages.append(msg_entry)
    sub_doc["messages"] = messages
    sub_file = write_thread_submissions_doc(dbms, qid, sub_doc)

    pending_cnt = sum(1 for m in messages if not m.get("graded"))
    return {
        "ok": True, "thread_only": True, "quiz_id": qid, "thread_ts": thread_ts,
        "grading_mode": effective_mode, "graded_immediately": bool(immediate_eval),
        "pending_ungraded_count": pending_cnt, "message_entry": msg_entry,
        "evaluation": immediate_eval, "submissions_file": sub_file,
    }


@core_mcp.tool()
def thread_grade_pending_submissions(
    thread_ts: str,
    include_already_graded: bool = False,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = resolve_thread_quiz_context(
        thread_ts=thread_ts, channel_id=channel_id, quiz_id=quiz_id,
        parent_message_text=parent_message_text, topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    sub_doc = read_thread_submissions_doc(dbms, qid)
    messages = list(sub_doc.get("messages") or [])
    targets = [m for m in messages if isinstance(m, dict) and (include_already_graded or not bool(m.get("graded")))]
    if not targets:
        return {
            "ok": True, "thread_only": True, "quiz_id": qid, "thread_ts": thread_ts,
            "graded_count": 0, "results": [], "message": "채점할 미채점 스레드 답안이 없습니다.",
            "submissions_file": thread_submission_file_path(dbms, qid),
        }

    now_iso = datetime.now(timezone.utc).isoformat()
    graded_results: List[Dict[str, Any]] = []
    for m in targets:
        ans_text = str(m.get("user_answer") or m.get("message_text") or "").strip()
        sel_idx = list(m.get("selected_indices") or [])
        uid = str(m.get("user_id") or "learner")
        ev = grade_thread_single_answer(
            dbms=dbms, rec=rec, user_id=uid, user_answer=ans_text, selected_indices=sel_idx or None,
        )
        m["graded"] = True
        m["graded_at"] = now_iso
        m["evaluation"] = ev
        graded_results.append({"message_id": m.get("message_id"), "user_id": uid, "user_answer": ans_text, "evaluation": ev})

    sub_doc["messages"] = messages
    sub_file = write_thread_submissions_doc(dbms, qid, sub_doc)
    return {
        "ok": True, "thread_only": True, "quiz_id": qid, "thread_ts": thread_ts,
        "graded_count": len(graded_results), "results": graded_results, "submissions_file": sub_file,
    }


@core_mcp.tool()
def thread_update_essay_grading_mode(
    thread_ts: str,
    grading_mode: str,
    rubric: Optional[List[str]] = None,
    grading_instruction: Optional[str] = None,
    max_score: int = 100,
    strictness: Optional[str] = None,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = resolve_thread_quiz_context(
        thread_ts=thread_ts, channel_id=channel_id, quiz_id=quiz_id,
        parent_message_text=parent_message_text, topic=topic,
    )
    if not ctx.get("allowed"):
        return {"ok": False, "thread_only": True, **ctx}

    dbms: QuizProjectDBMS = ctx["dbms"]
    rec: Dict[str, Any] = ctx["quiz_record"]
    qid: str = ctx["quiz_id"]

    policy = {
        "grading_mode": str(grading_mode or "rubric").strip(),
        "grading_instruction": str(grading_instruction or "").strip(),
        "max_score": int(max_score),
        "strictness": str(strictness or "standard").strip(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    rec["is_essay"] = True
    rec["grading_policy"] = policy
    if rubric is not None:
        rec["rubric"] = list(rubric)
    if grading_instruction:
        rec["llm_rule"] = grading_instruction

    saved_path = dbms.save_quiz(topic=str(rec.get("topic") or "general"), quiz_record=rec, thread_ts=thread_ts, channel_id=channel_id)
    return {
        "ok": True, "thread_only": True, "quiz_id": qid, "thread_ts": thread_ts,
        "grading_policy": policy, "rubric": rec.get("rubric") or [], "saved_path": saved_path,
    }


@core_mcp.tool()
def grade_pending_submissions_by_id(
    quiz_id: Optional[str] = None,
    user_id: Optional[str] = None,
    channel_id: Optional[str] = None,
    thread_ts: Optional[str] = None,
    include_already_graded: bool = False,
    user_text: Optional[str] = None,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    qid = str(quiz_id or extract_quiz_id_from_text(user_text) or "").strip()

    if not qid and thread_ts:
        thread_rec = dbms.get_by_thread(str(thread_ts).strip())
        if isinstance(thread_rec, dict):
            qid = str(thread_rec.get("quiz_id") or "").strip()

    if qid:
        rec = find_quiz_record(dbms, quiz_id=qid)
        if not rec:
            return {"ok": False, "error": f"quiz_id='{qid}'에 해당하는 퀴즈를 찾을 수 없습니다."}

        sub_doc = read_thread_submissions_doc(dbms, qid)
        messages = list(sub_doc.get("messages") or [])
        targets = [m for m in messages if isinstance(m, dict) and (include_already_graded or not bool(m.get("graded")))]

        if not targets:
            recent = RECENT_SUBMISSIONS.get((user_id or "", "*"))
            if recent and str(recent.get("quiz_id") or "") == qid:
                ans_text = str(recent.get("essay_answer") or ", ".join(recent.get("selected_choices") or [])).strip()
                if ans_text:
                    ev = grade_thread_single_answer(dbms=dbms, rec=rec, user_id=str(user_id or recent.get("user_id") or "learner"), user_answer=ans_text)
                    msg_entry = {
                        "message_id": f"msg_{uuid.uuid4().hex[:8]}",
                        "quiz_id": qid,
                        "thread_ts": str(thread_ts or ""),
                        "channel_id": str(channel_id or ""),
                        "user_id": str(user_id or recent.get("user_id") or "learner"),
                        "user_answer": ans_text,
                        "submitted_at": datetime.now(timezone.utc).isoformat(),
                        "graded": True,
                        "graded_at": datetime.now(timezone.utc).isoformat(),
                        "evaluation": ev,
                    }
                    messages.append(msg_entry)
                    sub_doc["messages"] = messages
                    write_thread_submissions_doc(dbms, qid, sub_doc)
                    return {"ok": True, "quiz_id": qid, "graded_count": 1, "results": [{"user_id": msg_entry["user_id"], "user_answer": ans_text, "evaluation": ev}]}

            return {"ok": True, "quiz_id": qid, "graded_count": 0, "results": [], "message": f"`{qid}`에 채점할 미제출/미채점 답안이 없습니다."}

        now_iso = datetime.now(timezone.utc).isoformat()
        graded_results: List[Dict[str, Any]] = []
        for m in targets:
            ans_text = str(m.get("user_answer") or m.get("message_text") or "").strip()
            sel_idx = list(m.get("selected_indices") or [])
            uid = str(m.get("user_id") or "learner")
            ev = grade_thread_single_answer(dbms=dbms, rec=rec, user_id=uid, user_answer=ans_text, selected_indices=sel_idx or None)
            m["graded"] = True
            m["graded_at"] = now_iso
            m["evaluation"] = ev
            graded_results.append({"message_id": m.get("message_id"), "user_id": uid, "user_answer": ans_text, "evaluation": ev})

        sub_doc["messages"] = messages
        write_thread_submissions_doc(dbms, qid, sub_doc)
        return {"ok": True, "quiz_id": qid, "graded_count": len(graded_results), "results": graded_results}

    feedback_text = evaluate_recent_submission(user_id=user_id or "", channel_id=channel_id or "", thread_ts=thread_ts)
    return {"ok": True, "graded_count": 1, "feedback_text": feedback_text}


@core_mcp.tool()
def grade_all_channels_thread_submissions(
    include_already_graded: bool = False,
    source_filter: Optional[str] = None,
) -> Dict[str, Any]:
    dbms = get_core_dbms()
    idx_data: Dict[str, Any] = {}
    if os.path.exists(dbms.index_path):
        try:
            loaded = dbms._read_json(dbms.index_path)
            if isinstance(loaded, dict):
                idx_data = loaded
        except Exception:
            idx_data = {}

    channels_map = idx_data.get("channels") if isinstance(idx_data.get("channels"), dict) else {}
    threads_map = idx_data.get("threads") if isinstance(idx_data.get("threads"), dict) else {}

    targets_meta: List[tuple[str, str, str]] = []
    seen_pairs = set()
    for cid, c_info in channels_map.items():
        if isinstance(c_info, dict):
            qid = str(c_info.get("quiz_id") or "").strip()
            tts = str(c_info.get("latest_thread_ts") or "").strip()
            if qid and (str(cid), qid, tts) not in seen_pairs:
                seen_pairs.add((str(cid), qid, tts))
                targets_meta.append((str(cid), qid, tts))
    for tts, t_info in threads_map.items():
        if isinstance(t_info, dict):
            qid = str(t_info.get("quiz_id") or "").strip()
            cid = str(t_info.get("channel_id") or "").strip()
            if qid and (cid, qid, str(tts)) not in seen_pairs:
                seen_pairs.add((cid, qid, str(tts)))
                targets_meta.append((cid, qid, str(tts)))

    channel_reports: List[Dict[str, Any]] = []
    total_graded = 0

    for cid, qid, tts in targets_meta:
        rec = find_quiz_record(dbms, quiz_id=qid)
        if not rec:
            continue
        sub_doc = read_thread_submissions_doc(dbms, qid)
        messages = list(sub_doc.get("messages") or [])
        now_iso = datetime.now(timezone.utc).isoformat()
        graded_items: List[Dict[str, Any]] = []

        for m in messages:
            if not isinstance(m, dict):
                continue
            if source_filter and str(m.get("source") or "") != source_filter:
                continue
            if not include_already_graded and bool(m.get("graded")):
                continue

            ans_text = str(m.get("user_answer") or m.get("message_text") or "").strip()
            sel_idx = list(m.get("selected_indices") or [])
            uid = str(m.get("user_id") or "learner")
            ev = grade_thread_single_answer(dbms=dbms, rec=rec, user_id=uid, user_answer=ans_text, selected_indices=sel_idx or None)
            m["graded"] = True
            m["graded_at"] = now_iso
            m["evaluation"] = ev
            graded_items.append({
                "message_id": m.get("message_id"),
                "kind": m.get("kind") or "thread_comment",
                "source": m.get("source") or "thread_chat",
                "user_id": uid,
                "user_answer": ans_text,
                "evaluation": ev,
            })

        if graded_items:
            sub_doc["messages"] = messages
            write_thread_submissions_doc(dbms, qid, sub_doc)
            total_graded += len(graded_items)

        channel_reports.append({"channel_id": cid, "quiz_id": qid, "thread_ts": tts, "graded_count": len(graded_items), "results": graded_items})

    return {"ok": True, "channels_checked": len(channel_reports), "total_graded": total_graded, "channels": channel_reports}


def _extract_verdict_badge(ev: Dict[str, Any]) -> str:
    if not isinstance(ev, dict):
        return "❓ 판정 정보 없음"
    verdict = str(ev.get("verdict") or "").strip()
    msg = str(ev.get("message") or "").strip()
    combined = f"{verdict} {msg}"
    if "정답" in combined and "오답" not in combined:
        return "✅ 맞음"
    if "오답" in combined or "틀렸" in combined or "틀림" in combined:
        return "❌ 틀림"
    if ev.get("score") is not None:
        return f"📊 {ev.get('score')}점"
    return f"📌 {verdict or '채점 완료'}"


@core_mcp.tool()
def set_quiz_grading_mode_by_id(
    quiz_id: Optional[str] = None,
    grading_mode: str = "auto",
    thread_ts: Optional[str] = None,
    channel_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
    include_already_graded: bool = True,
    user_text: Optional[str] = None,
) -> Dict[str, Any]:
    mode = str(grading_mode or "auto").strip().lower()
    if mode not in ("auto", "batch"):
        return {"ok": False, "error": "grading_mode는 'auto' 또는 'batch'여야 합니다."}

    dbms = get_core_dbms()
    qid = str(
        quiz_id
        or extract_quiz_id_from_text(user_text)
        or extract_quiz_id_from_text(parent_message_text)
        or (channel_id and get_channel_quiz_id(dbms, channel_id))
        or ""
    ).strip()
    if not qid:
        return {"ok": False, "error": "대상 quiz_id를 확인할 수 없습니다."}

    rec = find_quiz_record(dbms, quiz_id=qid, topic=topic)
    if not rec:
        return {"ok": False, "error": f"quiz_id='{qid}'에 해당하는 퀴즈 레코드를 찾을 수 없습니다."}

    sub_doc = read_thread_submissions_doc(dbms, qid)
    sub_doc["grading_mode"] = mode
    messages = list(sub_doc.get("messages") or [])
    now_iso = datetime.now(timezone.utc).isoformat()

    per_item_results: List[Dict[str, Any]] = []
    for idx, m in enumerate(messages, start=1):
        if not isinstance(m, dict):
            continue
        already = bool(m.get("graded")) and isinstance(m.get("evaluation"), dict)
        if not already:
            ans_text = str(m.get("user_answer") or m.get("message_text") or "").strip()
            sel_idx = list(m.get("selected_indices") or [])
            uid = str(m.get("user_id") or "learner")
            ev = grade_thread_single_answer(dbms=dbms, rec=rec, user_id=uid, user_answer=ans_text, selected_indices=sel_idx or None)
            m["graded"] = True
            m["graded_at"] = now_iso
            m["evaluation"] = ev
        else:
            ev = m.get("evaluation") or {}

        if already and not include_already_graded:
            continue

        ans_display = str(m.get("user_answer") or m.get("message_text") or "(답안 없음)").strip()
        per_item_results.append({
            "index": idx,
            "message_id": m.get("message_id"),
            "user_id": m.get("user_id") or "learner",
            "user_answer": ans_display,
            "verdict": _extract_verdict_badge(ev),
        })

    sub_file = write_thread_submissions_doc(dbms, qid, sub_doc)
    rec["submission_grading_mode"] = mode
    dbms.save_quiz(topic=str(rec.get("topic") or topic or "general"), quiz_record=rec, thread_ts=thread_ts, channel_id=channel_id)

    lines = [f"⚙️ **[`{qid}`] 채점 모드 `{mode}` 설정 및 개별 정오 확인**"]
    if not per_item_results:
        lines.append("• 확인된 제출 답안이 없습니다.")
    else:
        for item in per_item_results:
            lines.append(f"{item['index']}. <@{item['user_id']}> — 답안 `{item['user_answer']}`: *{item['verdict']}*")

    return {"ok": True, "quiz_id": qid, "grading_mode": mode, "results": per_item_results, "feedback_text": "\n".join(lines), "submissions_file": sub_file}


THREAD_QUIZ_ID_TOOL_FUNCS: Dict[str, Any] = {
    "thread_rewrite_quiz": thread_rewrite_quiz,
    "thread_feedback_quiz": thread_feedback_quiz,
    "thread_critique_quiz": thread_critique_quiz,
    "thread_set_grading_mode": thread_set_grading_mode,
    "thread_submit_answer_message": thread_submit_answer_message,
    "thread_grade_pending_submissions": thread_grade_pending_submissions,
    "thread_update_essay_grading_mode": thread_update_essay_grading_mode,
    "evaluate_submitted_quiz": evaluate_submitted_quiz,
    "grade_pending_submissions_by_id": grade_pending_submissions_by_id,
    "set_quiz_grading_mode_by_id": set_quiz_grading_mode_by_id,
    "rewrite_quiz_by_id": thread_rewrite_quiz,
    "feedback_quiz_by_id": thread_feedback_quiz,
    "critique_quiz_by_id": thread_critique_quiz,
    "update_essay_grading_mode_by_id": thread_update_essay_grading_mode,
}


def invoke_thread_quiz_id_tool(
    tool_name: str,
    args: Dict[str, Any],
    *,
    thread_ts: Optional[str] = None,
    channel_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
) -> Dict[str, Any]:
    if not str(thread_ts or "").strip():
        return {"ok": False, "thread_only": True, "error": "thread_ts가 없어 메인 답변에서는 실행되지 않습니다."}
    wrapped = THREAD_QUIZ_ID_TOOL_FUNCS.get(tool_name)
    if wrapped is None:
        return {"ok": False, "thread_only": True, "error": f"스레드 전용 도구가 아닙니다: {tool_name}"}

    fn = getattr(wrapped, "fn", wrapped)
    call_args = dict(args or {})
    call_args.setdefault("thread_ts", thread_ts)
    if channel_id:
        call_args.setdefault("channel_id", channel_id)
    if parent_message_text:
        call_args.setdefault("parent_message_text", parent_message_text)

    if tool_name in ("thread_rewrite_quiz", "rewrite_quiz_by_id") and not str(
        call_args.get("instruction") or ""
    ).strip():
        fallback_inst = str(
            call_args.get("user_text") or parent_message_text or ""
        ).strip()
        if fallback_inst:
            call_args["instruction"] = fallback_inst

    sig = inspect.signature(fn)
    allowed = set(sig.parameters.keys())
    filtered = {k: v for k, v in call_args.items() if k in allowed}
    try:
        res = fn(**filtered)
        return {"ok": True, "tool": tool_name, "result": res} if isinstance(res, dict) else {"ok": True, "tool": tool_name, "result": {"data": res}}
    except Exception as exc:
        log_stderr(f"[THREAD_QUIZ_MCP_ERR] tool={tool_name}: {exc}")
        return {"ok": False, "tool": tool_name, "error": str(exc)}


def format_thread_quiz_id_reply(quiz_id: str, tool_name: str, exec_res: Dict[str, Any]) -> str:
    if not exec_res.get("ok"):
        return f"⚠️ [`{quiz_id}` / `{tool_name}`] 처리 실패: {exec_res.get('error')}"
    res = exec_res.get("result") or {}

    if tool_name == "thread_set_grading_mode":
        return f"⚙️ **[`{quiz_id}`] 채점 모드 변경 완료**\n• 모드: `{res.get('grading_mode')}` (미채점 대기: {res.get('pending_ungraded_count', 0)}건)"
    if tool_name == "thread_update_essay_grading_mode":
        policy = res.get("grading_policy") or {}
        return (
            f"📝 **[`{quiz_id}`] 서술형 채점 기준 변경 완료**\n"
            f"• 방식: `{policy.get('grading_mode')}` / 만점: `{policy.get('max_score', 100)}점`\n"
            f"• 기준: {policy.get('grading_instruction') or '(루브릭 반영)'}"
        )
    if tool_name == "thread_submit_answer_message":
        entry = res.get("message_entry") or {}
        if res.get("graded_immediately") and res.get("evaluation"):
            ev = res["evaluation"]
            verdict = ev.get("verdict") or ev.get("status") or "채점 완료"
            score = ev.get("score")
            score_txt = f" ({score}점)" if score is not None else ""
            fb = ev.get("feedback") or ev.get("summary_feedback") or ev.get("explanation") or ""
            return f"✅ **[`{quiz_id}`] 답안 저장 및 즉시 채점 완료**\n• 답안: `{entry.get('user_answer', '')}`\n• 결과: *{verdict}*{score_txt}" + (f"\n• 피드백: {fb}" if fb else "")
        return f"📥 **[`{quiz_id}`] 스레드 답안 저장 완료 (`{res.get('grading_mode', 'batch')}` 모드)**\n• 답안: `{entry.get('user_answer', '')}`\n• 채점 대기: *{res.get('pending_ungraded_count', 0)}건*"
    if tool_name in ("thread_grade_pending_submissions", "grade_pending_submissions_by_id"):
        if tool_name == "grade_pending_submissions_by_id" and res.get("feedback_text"):
            return str(res["feedback_text"])
        results = res.get("results") or []
        if not results:
            return f"ℹ️ **[`{quiz_id}`]** {res.get('message') or '채점할 미채점 답안이 없습니다.'}"
        rec = find_quiz_record(get_core_dbms(), quiz_id=quiz_id) or {}
        lines = [f"📊 **[`{quiz_id}`] 제출 답안 LLM 채점 추론 결과 ({len(results)}건)**"]
        for item in results:
            uid = item.get("user_id", "learner")
            ans = item.get("user_answer", "")
            ev = item.get("evaluation") or {}
            reasoned = synthesize_llm_grading_explanation(quiz_id=quiz_id, rec=rec, user_id=uid, user_answer=ans, raw_eval=ev)
            lines.append(f"• <@{uid}> (제출: `{ans}`)\n{reasoned}")
        return "\n".join(lines)
    if tool_name == "thread_feedback_quiz":
        fb = res.get("feedback") or {}
        body_txt = fb.get("logical_rebuttal") or fb.get("summary") or json.dumps(fb, ensure_ascii=False)
        return f"💬 **[`{quiz_id}`] 스레드 피드백**\n{body_txt}"
    if tool_name == "thread_critique_quiz":
        crit = res.get("critique") or {}
        body_txt = crit.get("raw_reply") or crit.get("critique") or json.dumps(crit, ensure_ascii=False)
        return f"🧐 **[`{quiz_id}`] 스레드 비평**\n{body_txt}"
    if tool_name in ("thread_rewrite_quiz", "rewrite_quiz_by_id"):
        regen = res.get("result") or {}
        new_qid = (
            res.get("new_quiz_id")
            or regen.get("quiz_id")
            or ((regen.get("quiz_record") or {}).get("quiz_id"))
            or quiz_id
        )
        return f"♻️ **[`{quiz_id}` → `{new_qid}`] 스레드 문항 재작성 완료**"

    return f"✅ **[`{quiz_id}` / `{tool_name}`]** 완료"


def handle_thread_quiz_id_only_request(
    *,
    client: Any,
    user_id: str,
    channel_id: str,
    thread_ts: Optional[str],
    user_text: str,
    parent_message_text: Optional[str] = None,
    quiz_id: Optional[str] = None,
) -> bool:
    ts = str(thread_ts or "").strip()
    if not ts:
        return False

    ctx = resolve_thread_quiz_context(
        thread_ts=ts, channel_id=channel_id, quiz_id=quiz_id, parent_message_text=parent_message_text,
    )
    if not ctx.get("allowed"):
        post_thread_quiz_id_reply(
            client=client, channel_id=channel_id, thread_ts=ts,
            text=f"⚠️ {ctx.get('error') or '이 스레드에는 quiz_id가 연결되어 있지 않아 스레드 전용 퀴즈 도구를 실행하지 않습니다.'}",
        )
        return True

    qid = (
        MAIN_QUIZ_CARD_STORE.get_active_quiz_id(channel_id=channel_id, thread_ts=ts)
        or str(quiz_id or "").strip()
        or ctx["quiz_id"]
    )
    clean_text = re.sub(r"<@[A-Z0-9_]+>", "", str(user_text or "")).strip()
    routed = route_thread_quiz_tool(
        user_text=clean_text,
        context={
            "thread_ts": ts,
            "channel_id": channel_id,
            "quiz_id": qid,
            "user_id": user_id or "learner",
            "parent_message_text": parent_message_text or "",
        },
    )

    log_stderr(
        f"[THREAD_QUIZ][START] channel={channel_id} thread_ts={ts} qid={qid} text={clean_text!r}"
    )
    tool_name = str((routed or {}).get("tool") or "").strip()
    if not tool_name or tool_name == "none":
        if any(k in clean_text for k in ("채점", "체점", "결과", "점수", "정답", "오답", "평가")):
            routed = {
                "tool": "grade_pending_submissions_by_id",
                "include_already_graded": True,
                "user_text": clean_text,
            }
            tool_name = "grade_pending_submissions_by_id"
            log_stderr(f"[THREAD_QUIZ][FALLBACK] -> {tool_name}")
        else:
            log_stderr(f"[THREAD_QUIZ][MISS] qid={qid} text={clean_text!r}")
            post_thread_quiz_id_reply(
                client=client, channel_id=channel_id, thread_ts=ts,
                text=f"ℹ️ [`{qid}`] 요청에 맞는 스레드 퀴즈 도구를 선택하지 못했습니다.",
            )
            return True

    call_args = dict(routed or {})
    call_args.pop("tool", None)
    call_args.pop("_rag_top_k_tools", None)
    call_args.setdefault("thread_ts", ts)
    call_args.setdefault("channel_id", channel_id)
    call_args.setdefault("quiz_id", qid)
    call_args.setdefault("user_id", user_id or "learner")
    call_args.setdefault("parent_message_text", parent_message_text or "")
    call_args.setdefault("user_text", clean_text)

    log_stderr(f"[THREAD_QUIZ][EXEC] tool={tool_name} args={list(call_args.keys())}")
    exec_res = invoke_thread_quiz_id_tool(
        tool_name, call_args, thread_ts=ts, channel_id=channel_id, parent_message_text=parent_message_text,
    )
    log_stderr(f"[THREAD_QUIZ][DONE] tool={tool_name} ok={exec_res.get('ok')}")

    effective_qid = qid
    if tool_name in ("thread_rewrite_quiz", "rewrite_quiz_by_id") and exec_res.get("ok"):
        tool_payload = exec_res.get("result") or {}
        regen_payload = tool_payload.get("result") if isinstance(tool_payload.get("result"), dict) else tool_payload
        sync_res = sync_rewritten_main_quiz_card(
            client=client,
            channel_id=channel_id,
            regen_result=regen_payload,
            old_quiz_id=qid,
            thread_ts=ts,
            post_thread_notice=False,
        )
        log_stderr(f"[THREAD_QUIZ][SYNC] sync_res={json.dumps(sync_res, ensure_ascii=False, default=str)}")
        if sync_res.get("new_quiz_id"):
            effective_qid = str(sync_res["new_quiz_id"])

    reply_text = format_thread_quiz_id_reply(effective_qid, tool_name, exec_res)
    post_thread_quiz_id_reply(client=client, channel_id=channel_id, thread_ts=ts, text=reply_text)
    return True